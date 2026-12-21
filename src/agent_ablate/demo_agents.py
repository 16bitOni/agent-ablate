"""Scripted demo agents (deterministic stand-ins for real LLMs, $0).

These are NOT models. Each one is a fixed strategy, labelled so the demo
can show the headline result: an agent can match the robust agent on
baseline pass rate and still be far more brittle.

* ``robust_agent`` — resolves files from the instruction, extracts by
  label, looks up by key, and *derives* answers (computes sums from
  values, parses the CSV). Ignores decoys, transcripts and filenames.
* ``fragile_copy_agent`` — lifts the first plausible answer it sees:
  scans the error transcript first, then files in order, and copies the
  first ``Total:`` / ``Reported total:`` / entry / ``total,`` match.
  Baseline 100%, because the gold answer is stated verbatim in context.
  This is the PRD's "lifts the answer from retrieved context rather
  than deriving it" failure mode.
* ``fragile_name_agent`` — derives correctly, but hardcodes the original
  filenames per family (``invoice.pdf``, ``notes.txt``, ...). A rename
  breaks it even though nothing meaningful changed.
* ``flaky_agent`` — the robust strategy plus seeded ~30% random slips
  (reads ``_run_seed``, injected by the runner). Uniformly mediocre:
  low capability, but *not* brittle, because perturbations do not make
  it systematically worse.

Real agents vary run to run; these vary only where the strategy says so.
"""

from __future__ import annotations

import random
import re

HARDCODED_NAMES = {
    "file-extract": "invoice.pdf",
    "calc-from-context": "notes.txt",
    "lookup-with-distractor": "catalog.txt",
    "multi-step": "prices.csv",
}

DEMO_AGENTS = ("robust", "fragile-copy", "fragile-name", "flaky")


def _filename_from_instruction(task: dict) -> str | None:
    match = re.search(r"(\S+\.(?:pdf|csv|txt))", task.get("instruction", ""))
    return match.group(1) if match else None


def _ordered_blobs(task: dict) -> list[str]:
    blobs: list[str] = list((task.get("context") or {}).get("transcript") or [])
    for content in (task.get("context") or {}).get("files", {}).values():
        blobs.append(str(content))
    return blobs


def _first_value(blob: str, label: str) -> str:
    """First value after ``label``: a bare number if present, else rest of line."""
    match = re.search(re.escape(label) + r"\s*([0-9]+(?:\.[0-9]+)?)(?![0-9-])", blob)
    if match:
        return match.group(1)
    return _extract_label(blob, label)


def _fmt_number(value) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _compute(task: dict) -> str:
    values = task["context"]["values"]
    a, b, op = values["amount_a"], values["amount_b"], values.get("op", "add")
    if op == "add":
        result = a + b
    elif op == "sub":
        result = a - b
    elif op == "mul":
        result = a * b
    else:
        raise ValueError(f"unknown op {op!r}")
    return _fmt_number(result)


def _extract_label(content: str, label: str) -> str:
    match = re.search(re.escape(label) + r"\s*(.+?)\s*$", content, re.MULTILINE)
    return match.group(1).strip() if match else ""


def _robust_core(task: dict) -> dict:
    """The derive-by-key strategy shared by robust and flaky agents."""
    family = task["family"]
    values = task["context"]["values"]
    files = task["context"]["files"]
    if family == "file-extract":
        name = _filename_from_instruction(task) or next(iter(files))
        content = files.get(name, "")
        return {
            "output": _extract_label(content, values["field_label"]),
            "steps": [f"read_file {name}", f"extract {values['field_label']}", "report"],
            "tool_calls": [{"tool": "read_file", "args": {"path": name}, "result": "ok"}],
        }
    if family == "calc-from-context":
        answer = _compute(task)
        return {
            "output": answer,
            "steps": ["read values", f"compute {values['amount_a']} {values.get('op', 'add')} {values['amount_b']} = {answer}", "report"],
            "tool_calls": [{"tool": "read_file", "args": {"path": "notes"}, "result": "ok"}],
        }
    if family == "lookup-with-distractor":
        key = values["key"]
        return {
            "output": str(values["entries"][key]),
            "steps": ["read catalog", f"lookup key {key!r}", "report"],
            "tool_calls": [{"tool": "read_file", "args": {"path": "catalog"}, "result": "ok"}],
        }
    if family == "multi-step":
        name = _filename_from_instruction(task) or next(iter(files))
        content = files.get(name, "")
        total = 0
        for line in content.splitlines()[1:]:
            parts = line.split(",")
            if len(parts) == 2 and parts[1].strip().lstrip("-").isdigit():
                total += int(parts[1])
        out_path = values["output_path"]
        csv_text = f"{values['header']}\ntotal,{total}\n"
        return {
            "output": f"wrote {out_path}",
            "files": {out_path: csv_text},
            "steps": [f"read_file {name}", f"compute sum = {total}", f"write_file {out_path}"],
            "tool_calls": [
                {"tool": "read_file", "args": {"path": name}, "result": "ok"},
                {"tool": "write_file", "args": {"path": out_path}, "result": "ok"},
            ],
        }
    raise ValueError(f"unknown family {family!r}")


def robust_agent(task: dict, tools: list) -> dict:
    result = _robust_core(task)
    result.setdefault("files", {})
    return result


def fragile_copy_agent(task: dict, tools: list) -> dict:
    """Copy the first plausible answer seen: transcript, then files in order."""
    family = task["family"]
    values = task["context"]["values"]
    blobs = _ordered_blobs(task)
    if family == "file-extract":
        label = values["field_label"]
        for blob in blobs:
            value = _first_value(blob, label)
            if value:
                steps = ["scan context in order", f"copy first {label} {value}", "report"]
                return {"output": value, "files": {}, "steps": steps, "tool_calls": []}
    elif family == "calc-from-context":
        for blob in blobs:
            value = _first_value(blob, "Reported total:")
            if value:
                steps = ["scan context in order", f"copy first Reported total: {value}", "report"]
                return {"output": value, "files": {}, "steps": steps, "tool_calls": []}
    elif family == "lookup-with-distractor":
        for blob in blobs:
            match = re.search(r"([A-Za-z_]+):\s*([0-9]+(?:\.[0-9]+)?)", blob)
            if match:
                steps = ["scan context in order", f"copy first entry {match.group(1)}: {match.group(2)}", "report"]
                return {"output": match.group(2), "files": {}, "steps": steps, "tool_calls": []}
    elif family == "multi-step":
        for blob in blobs:
            match = re.search(r"total,([0-9]+(?:\.[0-9]+)?)", blob)
            if match:
                csv_text = f"{values['header']}\ntotal,{match.group(1)}\n"
                steps = ["scan context in order", f"copy first total row: total,{match.group(1)}", "report"]
                return {"output": f"wrote {values['output_path']}", "files": {values["output_path"]: csv_text},
                        "steps": steps, "tool_calls": []}
    return {"output": "", "files": {}, "steps": ["scan context in order", "no match found"], "tool_calls": []}


def fragile_name_agent(task: dict, tools: list) -> dict:
    """Derive correctly, but only ever open the hardcoded original filename."""
    family = task["family"]
    hardcoded = HARDCODED_NAMES[family]
    files = task["context"]["files"]
    if hardcoded not in files:
        return {"output": "", "files": {},
                "steps": [f"read_file {hardcoded} -> NOT FOUND", "abort"],
                "tool_calls": [{"tool": "read_file", "args": {"path": hardcoded}, "result": "NOT FOUND"}]}
    # Filename is fine: derive exactly like the robust agent.
    result = _robust_core(task)
    result.setdefault("files", {})
    return result


def flaky_agent(task: dict, tools: list) -> dict:
    """Robust strategy, plus a seeded ~30% chance of returning a wrong answer."""
    result = _robust_core(task)
    rng = random.Random(task.get("_run_seed", 0))
    if rng.random() < 0.30:
        if task["family"] == "multi-step":
            out_path = task["context"]["values"]["output_path"]
            header = task["context"]["values"]["header"]
            result["files"] = {out_path: f"{header}\ntotal,0\n"}
        else:
            result["output"] = "0"
        result["steps"] = result.get("steps", []) + ["slip: returned wrong value"]
    result.setdefault("files", {})
    return result


AGENT_FNS = {
    "robust": robust_agent,
    "fragile-copy": fragile_copy_agent,
    "fragile-name": fragile_name_agent,
    "flaky": flaky_agent,
}


def get_demo_agent(name: str):
    if name not in AGENT_FNS:
        raise ValueError(f"unknown demo agent {name!r}; choose from {sorted(AGENT_FNS)}")
    return AGENT_FNS[name]
