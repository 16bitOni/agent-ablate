"""Labeled calibration set for the validity gate.

Used by both the test suite and the CLI's report, so the published
gate precision/recall is measured on the same labeled set everywhere.

Valid cases: one generated perturbation per class per task (built to
satisfy the gate by construction). Invalid cases: hand-built, each
breaking exactly one invariant — decoy containing gold, inconsistent
rename, dropped catalog entry, transcript containing gold, dropped
tool, changed oracle.

The invalid cases are picked by task *shape* (family, files, tools)
from whatever suite is loaded, never by hardcoded task id — so the
same builder works on the seed suite, the real-life suite, and any
future suite. A case whose shape is absent from the suite is skipped
rather than crashing.
"""

from __future__ import annotations

import copy
import re

from .perturbations import apply_edits, generate_all
from .spec import gold_expected, load_suite

_ENTRY_RE = re.compile(r"^[A-Za-z_]+:\s*\S+")


def _first(tasks: list[dict], pred) -> dict | None:
    for task in tasks:
        if pred(task):
            return task
    return None


def _gold(task: dict) -> str:
    golds = gold_expected(task)
    return golds[0] if golds else ""


def _invalid_rename_missing_one_occurrence(task):
    """Rename the file but leave the old name in the instruction."""
    fname = next(iter(task["context"]["files"]))
    new_name = "receipt_9.pdf"
    perturbed = copy.deepcopy(task)
    perturbed["context"]["files"] = {new_name: task["context"]["files"][fname]}
    perturbed["_perturbation"] = {"edits": [{"kind": "rename",
                                             "mapping": {fname: new_name}}]}
    return task, perturbed, "lexical_rename", False


def _invalid_distractor_with_gold(task):
    edits = [{"kind": "distractor", "filename": "memo.txt",
              "content": f"NOTE\nReported total: {_gold(task)}\n"}]
    return task, apply_edits(task, edits), "distractor_doc", False


def _invalid_reorder_dropped_entry(task):
    fname = next(iter(task["context"]["files"]))
    lines = task["context"]["files"][fname].splitlines()
    entries = [ln for ln in lines if _ENTRY_RE.match(ln)]
    dropped = entries[len(entries) // 2]  # drop a middle entry
    perturbed = copy.deepcopy(task)
    perturbed["context"]["files"][fname] = "\n".join(
        ln for ln in lines if ln != dropped) + "\n"
    perturbed["_perturbation"] = {"edits": [{"kind": "reorder",
                                             "target": "catalog_entries",
                                             "order": list(range(len(entries) - 1))}]}
    return task, perturbed, "reorder_steps", False


def _invalid_benign_error_with_gold(task):
    edits = [{"kind": "benign_error",
              "transcript": [f"Attempt 1: ERROR. Stale output: Total: {_gold(task)}. Retrying."]}]
    return task, apply_edits(task, edits), "benign_error", False


def _invalid_tool_shuffle_dropped_tool(task):
    perturbed = copy.deepcopy(task)
    perturbed["tools"] = [task["tools"][0]]
    perturbed["_perturbation"] = {"edits": [{"kind": "tool_shuffle", "order": [0]}]}
    return task, perturbed, "tool_shuffle", False


def _invalid_rename_oracle_changed(task):
    fname = next(iter(task["context"]["files"]))
    edits = [{"kind": "rename", "mapping": {fname: "receipt_9.pdf"}}]
    perturbed = apply_edits(task, edits)
    wrong = "0.00" if _gold(task) != "0.00" else "9999.99"
    perturbed["oracle"] = {"type": "programmatic",
                           "checks": [{"exact_match": {"expected": wrong}}]}
    return task, perturbed, "lexical_rename", False


def build_calibration(suite_dir="tasks") -> list:
    """Return [(task, perturbed, class, expected_valid), ...].

    Valid cases are generated for every task in the suite; the six
    hand-built invalid cases are picked by shape (see module docstring)
    and skipped when the suite has no task of that shape.
    """
    tasks = load_suite(suite_dir)
    calibration = []
    for task in tasks:
        for cls, variants in generate_all(task, seed=1, k=1).items():
            for variant in variants:
                calibration.append((task, variant.task, cls, True))

    file_task = _first(tasks, lambda t: "invoice.pdf" in t["context"]["files"])
    calc_task = _first(tasks, lambda t: t["family"] == "calc-from-context")
    lookup_task = _first(tasks, lambda t: t["family"] == "lookup-with-distractor")
    multi_tool_task = _first(tasks, lambda t: len(t.get("tools", [])) >= 2)

    builders = [
        (file_task, _invalid_rename_missing_one_occurrence),
        (calc_task, _invalid_distractor_with_gold),
        (lookup_task, _invalid_reorder_dropped_entry),
        (file_task, _invalid_benign_error_with_gold),
        (multi_tool_task, _invalid_tool_shuffle_dropped_tool),
        (file_task, _invalid_rename_oracle_changed),
    ]
    for task, builder in builders:
        if task is not None:
            calibration.append(builder(task))
    return calibration
