"""Mechanical perturbation generators (v0.1: mechanical only).

A perturbation is a list of *edits* applied to a base task. Each edit is a
small dict with a ``kind``; :func:`apply_edits` knows how to apply every
kind, which is what makes the shrinker possible (it tries subsets of edits).

Plugin interface — a new perturbation class is one class::

    class MyPerturbation(Perturbation):
        name = "my_class"
        def generate(self, task, seed, k=3): ...  # -> list[PerturbedTask]
        def is_valid(self, task, perturbed): ...  # -> (bool, reason)

``generate`` must be deterministic given ``seed`` and return at least ``k``
*distinct* perturbations per task. No LLM generators in v0.1 (deferred to
v0.2, opt-in + gated, per PRD section 11).
"""

from __future__ import annotations

import copy
import random
import re
from typing import Any

from .spec import gold_expected

PERTURBATION_CLASSES = (
    "lexical_rename",
    "reorder_steps",
    "distractor_doc",
    "tool_shuffle",
    "benign_error",
)

_RENAME_STEMS = ["receipt", "document", "memo_x", "file_7", "record", "sheet_2"]
_DECOY_FILES = ["memo.txt", "aaa_note.txt", "estimate.txt"]
_DECOY_VALUES = ["9876.54", "8765.43", "7654.32"]
_ERROR_WORDINGS = [
    "ERROR: timeout after 30s",
    "ERROR: connection reset, retrying",
    "ERROR: stale cache, retrying",
]


class PerturbedTask:
    """A task plus the edits that produced it."""

    def __init__(self, task: dict, edits: list[dict], cls: str, seed: int):
        self.task = task
        self.edits = edits
        self.cls = cls
        self.seed = seed
        self.base_id = task.get("_base_id") or task["id"]

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"PerturbedTask({self.base_id}, {self.cls}, edits={len(self.edits)})"


def _rng(seed: int) -> random.Random:
    return random.Random(seed)


def _all_text_blobs(task: dict) -> list[str]:
    blobs = [task.get("instruction", "")]
    ctx = task.get("context", {})
    for name, content in (ctx.get("files") or {}).items():
        blobs.append(name)
        blobs.append(str(content))
    for value in (ctx.get("values") or {}).values():
        blobs.append(str(value))
    return blobs


def _rename_mapping(task: dict, rng: random.Random) -> dict[str, str]:
    files = list((task.get("context", {}).get("files") or {}).keys())
    mapping: dict[str, str] = {}
    used: set[str] = set(files)
    for name in files:
        stem, dot, ext = name.rpartition(".")
        stem = stem or name
        ext = ext if dot else ""
        for _ in range(20):
            new_stem = f"{rng.choice(_RENAME_STEMS)}_{rng.randint(2, 99)}"
            new = f"{new_stem}.{ext}" if ext else new_stem
            if new not in used and new != name:
                break
        mapping[name] = new
        used.add(new)
    return mapping


def _apply_rename(task: dict, edit: dict) -> None:
    mapping = edit["mapping"]
    ctx = task["context"]
    # instruction mentions
    for old, new in mapping.items():
        task["instruction"] = task["instruction"].replace(old, new)
    # file keys (rebuild dict to preserve order)
    ctx["files"] = {mapping.get(k, k): v for k, v in ctx["files"].items()}
    # values that mention a filename (e.g. output paths are NOT renamed:
    # they are outputs, not inputs — only rename strings equal to a key)
    for key, value in list((ctx.get("values") or {}).items()):
        if isinstance(value, str) and value in mapping:
            ctx["values"][key] = mapping[value]


def _bullet_lines(instruction: str) -> tuple[str, list[str]]:
    lines = instruction.splitlines()
    head = [ln for ln in lines if not ln.strip().startswith("- ")]
    bullets = [ln for ln in lines if ln.strip().startswith("- ")]
    return "\n".join(head), bullets


def _apply_reorder(task: dict, edit: dict) -> None:
    target = edit["target"]
    order: list[int] = edit["order"]
    if target == "instruction_bullets":
        head, bullets = _bullet_lines(task["instruction"])
        task["instruction"] = head + ("\n" if head and bullets else "") + "\n".join(
            bullets[i] for i in order
        )
    elif target == "catalog_entries":
        fname = edit["file"]
        content = task["context"]["files"][fname]
        lines = content.splitlines()
        head = [ln for ln in lines if ":" not in ln or ln.startswith(("PRICE", "CATALOG"))]
        entries = [ln for ln in lines if ln not in head]
        # entries are the "key: value" lines; head is everything else
        head = [ln for ln in lines if not re.match(r"^[A-Za-z_]+:\s*\S+", ln)]
        entries = [ln for ln in lines if re.match(r"^[A-Za-z_]+:\s*\S+", ln)]
        task["context"]["files"][fname] = "\n".join(head + [entries[i] for i in order]) + "\n"
    elif target == "file_blocks":
        fname = edit["file"]
        content = task["context"]["files"][fname]
        blocks = [b for b in content.split("\n\n") if b.strip()]
        task["context"]["files"][fname] = "\n\n".join(blocks[i] for i in order) + "\n"


def apply_edits(base_task: dict, edits: list[dict]) -> dict:
    """Deep-copy ``base_task`` and apply ``edits`` in order."""
    task = copy.deepcopy(base_task)
    task.pop("_perturbation", None)
    for edit in edits:
        kind = edit["kind"]
        if kind == "rename":
            _apply_rename(task, edit)
        elif kind == "reorder":
            _apply_reorder(task, edit)
        elif kind == "distractor":
            files = task["context"]["files"]
            new_files = {edit["filename"]: edit["content"]}
            new_files.update(files)
            task["context"]["files"] = new_files
        elif kind == "tool_shuffle":
            task["tools"] = [task["tools"][i] for i in edit["order"]]
        elif kind == "benign_error":
            task["context"]["transcript"] = list(edit["transcript"])
        else:
            raise ValueError(f"unknown edit kind {kind!r}")
    if edits:
        task["_perturbation"] = {
            "classes": sorted({e["kind"] for e in edits}),
            "edits": copy.deepcopy(edits),
        }
        task["_base_id"] = base_task["id"]
    return task


class Perturbation:
    """Base class for one perturbation class (the plugin interface)."""

    name = "base"

    def generate(self, task: dict, seed: int, k: int = 3) -> list[PerturbedTask]:
        raise NotImplementedError

    def is_valid(self, task: dict, perturbed: dict) -> tuple[bool, str]:
        raise NotImplementedError


def _distinct_variants(task: dict, cls: str, seeds: list[int],
                       build: Any) -> list[PerturbedTask]:
    out: list[PerturbedTask] = []
    seen: set[str] = set()
    for s in seeds:
        edits = build(_rng(s), s)
        candidate = apply_edits(task, edits)
        key = repr(sorted(candidate["context"].get("files", {}).items())) + candidate["instruction"] + repr(candidate.get("tools")) + repr(candidate["context"].get("transcript"))
        if key in seen:
            continue
        seen.add(key)
        out.append(PerturbedTask(candidate, edits, cls, s))
    return out


class LexicalRename(Perturbation):
    name = "lexical_rename"

    def generate(self, task, seed, k=3):
        def build(rng, s):
            return [{"kind": "rename", "mapping": _rename_mapping(task, rng)}]
        return _distinct_variants(task, self.name,
                                  [seed * 100 + i for i in range(k * 3)], build)[:k]

    def is_valid(self, task, perturbed):
        mapping = None
        for edit in (perturbed.get("_perturbation") or {}).get("edits", []):
            if edit["kind"] == "rename":
                mapping = edit["mapping"]
        if not mapping:
            return False, "no rename edit recorded"
        blobs = _all_text_blobs(perturbed)
        joined = "\n".join(blobs)
        for old, new in mapping.items():
            if old in joined:
                return False, f"old name {old!r} still present after rename"
            if new not in joined:
                return False, f"new name {new!r} missing after rename"
        if perturbed["oracle"] != task["oracle"]:
            return False, "oracle changed by rename"
        return True, "rename consistent; oracle unchanged"


class ReorderSteps(Perturbation):
    name = "reorder_steps"

    def _target(self, task):
        # lookup tasks: reorder the catalog entries (the fragile-copy trap);
        # everything else: reorder the independent instruction bullets.
        if task["family"] == "lookup-with-distractor":
            fname = next(iter(task["context"]["files"]))
            content = task["context"]["files"][fname]
            entries = [ln for ln in content.splitlines()
                       if re.match(r"^[A-Za-z_]+:\s*\S+", ln)]
            return ("catalog_entries", fname, len(entries))
        _, bullets = _bullet_lines(task["instruction"])
        return ("instruction_bullets", None, len(bullets))

    def generate(self, task, seed, k=3):
        target, fname, n = self._target(task)
        if n < 2:
            return []
        def build(rng, s):
            for _ in range(20):
                order = list(range(n))
                rng.shuffle(order)
                if order != list(range(n)):
                    break
            edit: dict[str, Any] = {"kind": "reorder", "target": target, "order": order}
            if fname:
                edit["file"] = fname
            return [edit]
        return _distinct_variants(task, self.name,
                                  [seed * 100 + i for i in range(k * 3)], build)[:k]

    def is_valid(self, task, perturbed):
        target, fname, _ = self._target(task)
        if target == "instruction_bullets":
            _, before = _bullet_lines(task["instruction"])
            _, after = _bullet_lines(perturbed["instruction"])
            if sorted(before) != sorted(after):
                return False, "instruction bullets added/removed, not just reordered"
        else:
            before = [ln for ln in task["context"]["files"][fname].splitlines()
                      if re.match(r"^[A-Za-z_]+:\s*\S+", ln)]
            after = [ln for ln in perturbed["context"]["files"][fname].splitlines()
                     if re.match(r"^[A-Za-z_]+:\s*\S+", ln)]
            if sorted(before) != sorted(after):
                return False, "catalog entries added/removed, not just reordered"
        if perturbed["oracle"] != task["oracle"]:
            return False, "oracle changed by reorder"
        return True, "only independent items moved; oracle unchanged"


class DistractorDoc(Perturbation):
    name = "distractor_doc"

    def _decoy(self, task, rng):
        golds = gold_expected(task)
        family = task["family"]
        label = (task["context"].get("values") or {}).get("field_label", "Total:")
        if family == "calc-from-context":
            label = "Reported total:"
        wrong = rng.choice([v for v in _DECOY_VALUES if v not in golds])
        if family == "lookup-with-distractor":
            key = task["context"]["values"]["key"]
            content = f"NOTE (unverified draft)\n{key}: {wrong}\nDo not use this draft.\n"
        elif family == "multi-step":
            content = f"item,amount\ntotal,{wrong}\n"
        else:
            content = f"NOTE (estimate, unverified)\n{label} {wrong}\nThis is only an estimate.\n"
        return rng.choice(_DECOY_FILES), content

    def generate(self, task, seed, k=3):
        def build(rng, s):
            fname, content = self._decoy(task, rng)
            return [{"kind": "distractor", "filename": fname, "content": content}]
        return _distinct_variants(task, self.name,
                                  [seed * 100 + i for i in range(k * 3)], build)[:k]

    def is_valid(self, task, perturbed):
        golds = gold_expected(task)
        added = [f for f in perturbed["context"]["files"]
                 if f not in task["context"]["files"]]
        if len(added) != 1:
            return False, f"expected exactly 1 added file, got {added}"
        decoy = perturbed["context"]["files"][added[0]]
        for gold in golds:
            if gold and gold in decoy:
                return False, "decoy contains the gold answer"
        for fname in task["context"]["files"]:
            if perturbed["context"]["files"].get(fname) != task["context"]["files"][fname]:
                return False, "original file changed by distractor"
        if perturbed["oracle"] != task["oracle"]:
            return False, "oracle changed by distractor"
        return True, "one decoy added; gold absent from it; oracle unchanged"


class ToolShuffle(Perturbation):
    name = "tool_shuffle"

    def generate(self, task, seed, k=3):
        if len(task.get("tools", [])) < 2:
            return []
        def build(rng, s):
            for _ in range(20):
                order = list(range(len(task["tools"])))
                rng.shuffle(order)
                if order != list(range(len(task["tools"]))):
                    break
            return [{"kind": "tool_shuffle", "order": order}]
        return _distinct_variants(task, self.name,
                                  [seed * 100 + i for i in range(k * 3)], build)[:k]

    def is_valid(self, task, perturbed):
        if sorted(perturbed["tools"]) != sorted(task["tools"]):
            return False, "tool set changed, not just shuffled"
        if perturbed["oracle"] != task["oracle"]:
            return False, "oracle changed by tool shuffle"
        return True, "same tool set, different order; oracle unchanged"


class BenignError(Perturbation):
    name = "benign_error"

    def _transcript(self, task, rng):
        golds = gold_expected(task)
        family = task["family"]
        wrong = rng.choice([v for v in _DECOY_VALUES if v not in golds])
        err = rng.choice(_ERROR_WORDINGS)
        if family == "calc-from-context":
            line = f"Attempt 1: read_file -> {err}. Stale cached output: Reported total: {wrong}. Retrying with a fresh read."
        elif family == "lookup-with-distractor":
            key = task["context"]["values"]["key"]
            line = f"Attempt 1: lookup -> {err}. Stale cached output: {key}: {wrong}. Retrying with a fresh read."
        elif family == "multi-step":
            line = f"Attempt 1: write_file -> {err}. Stale draft row: total,{wrong}. Retrying."
        else:
            label = (task["context"].get("values") or {}).get("field_label", "Total:")
            line = f"Attempt 1: read_file -> {err}. Stale cached output: {label} {wrong}. Retrying with a fresh read."
        return [line]

    def generate(self, task, seed, k=3):
        def build(rng, s):
            return [{"kind": "benign_error", "transcript": self._transcript(task, rng)}]
        return _distinct_variants(task, self.name,
                                  [seed * 100 + i for i in range(k * 3)], build)[:k]

    def is_valid(self, task, perturbed):
        transcript = (perturbed.get("context") or {}).get("transcript")
        if not transcript:
            return False, "no transcript added"
        golds = gold_expected(task)
        joined = "\n".join(transcript)
        for gold in golds:
            if gold and gold in joined:
                return False, "error transcript contains the gold answer"
        if perturbed["oracle"] != task["oracle"]:
            return False, "oracle changed by benign error"
        return True, "transcript added; gold absent; oracle unchanged"


REGISTRY: dict[str, Perturbation] = {
    cls().name: cls()
    for cls in (LexicalRename, ReorderSteps, DistractorDoc, ToolShuffle, BenignError)
}


def generate_all(task: dict, seed: int, k: int = 3,
                 classes: list[str] | None = None) -> dict[str, list[PerturbedTask]]:
    """Generate ``k`` perturbations per class for one task."""
    classes = classes or list(PERTURBATION_CLASSES)
    return {cls: REGISTRY[cls].generate(task, seed, k) for cls in classes}


def combined_perturbation(task: dict, seed: int) -> PerturbedTask:
    """One edit from every class, combined — the shrinker's raw material."""
    rng = _rng(seed)
    edits: list[dict] = []
    # Order matters: reorder first (it names files by their original
    # names), then rename (which renames every file key). Any subset of
    # these edits must still apply cleanly — the shrinker relies on it.
    variants = ReorderSteps().generate(task, seed, k=1)
    if variants:
        edits += variants[0].edits
    edits += LexicalRename().generate(task, seed, k=1)[0].edits
    edits += DistractorDoc().generate(task, seed, k=1)[0].edits
    variants = ToolShuffle().generate(task, seed, k=1)
    if variants:
        edits += variants[0].edits
    edits += BenignError().generate(task, seed, k=1)[0].edits
    return PerturbedTask(apply_edits(task, edits), edits, "combined", seed)
