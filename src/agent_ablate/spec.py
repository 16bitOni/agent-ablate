"""Task spec: load/validate YAML tasks and evaluate programmatic oracles.

A task is a plain dict (YAML-loaded), e.g.::

    id: fe-01
    family: file-extract
    instruction: "Read invoice.pdf and report the total amount.\\n- ..."
    context:
      files: {invoice.pdf: "INVOICE ...\\nTotal: 482.50\\n"}
      values: {field_label: "Total:"}
    tools: [read_file]
    oracle:
      type: programmatic
      checks:
        - exact_match: {expected: "482.50"}
    requires_derivation: false
    budget: {max_steps: 40, max_seconds: 300}

An agent returns ``{"output": str, "files": {path: content},
"steps": [...], "tool_calls": [...]}``. The oracle only looks at
``output`` and ``files`` — never at what the agent *said* it did.
v0.1 has programmatic oracles only; no LLM judge.
"""

from __future__ import annotations

import csv
import io
from pathlib import Path
from typing import Any

import yaml

REQUIRED_FIELDS = ("id", "family", "instruction", "context", "tools", "oracle")


class TaskError(ValueError):
    pass


def load_task(path: str | Path) -> dict:
    """Load and validate one task YAML file."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise TaskError(f"{path}: invalid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise TaskError(f"{path}: task must be a YAML mapping")
    validate_task(data, source=str(path))
    return data


def load_suite(directory: str | Path) -> list[dict]:
    """Load every ``*.yaml`` task in a directory, sorted by filename.

    Files under a ``regressions/`` subdirectory are skipped here; they are
    loaded by the regression runner instead.
    """
    directory = Path(directory)
    if not directory.is_dir():
        raise TaskError(f"suite directory not found: {directory}")
    tasks = []
    for path in sorted(directory.glob("*.yaml")) + sorted(directory.glob("*.yml")):
        tasks.append(load_task(path))
    if not tasks:
        raise TaskError(f"{directory}: no *.yaml tasks found")
    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        raise TaskError(f"{directory}: duplicate task ids: {ids}")
    return tasks


def validate_task(task: dict, source: str = "<task>") -> None:
    for field in REQUIRED_FIELDS:
        if field not in task:
            raise TaskError(f"{source}: missing required field {field!r}")
    if not isinstance(task["context"], dict):
        raise TaskError(f"{source}: context must be a mapping")
    oracle = task["oracle"]
    if not isinstance(oracle, dict) or oracle.get("type") != "programmatic":
        raise TaskError(f"{source}: oracle.type must be 'programmatic' in v0.1")
    checks = oracle.get("checks")
    if not isinstance(checks, list) or not checks:
        raise TaskError(f"{source}: oracle.checks must be a non-empty list")
    for check in checks:
        if not isinstance(check, dict) or len(check) != 1:
            raise TaskError(f"{source}: each oracle check must be a single-key mapping")
        kind = next(iter(check))
        if kind not in ("exact_match", "numeric_tol", "contains", "file_equals", "csv_equals"):
            raise TaskError(f"{source}: unknown oracle check {kind!r}")


def gold_expected(task: dict) -> list[str]:
    """All expected gold strings in the oracle (used by the validity gate)."""
    out: list[str] = []
    for check in task["oracle"]["checks"]:
        kind, spec = next(iter(check.items()))
        if kind in ("exact_match", "contains"):
            out.append(str(spec["expected"]))
        elif kind == "numeric_tol":
            out.append(str(spec["expected"]))
        elif kind in ("file_equals", "csv_equals"):
            out.append(str(spec["expected"]))
    return out


# ---------------------------------------------------------------- oracle

def _norm(text: Any) -> str:
    return str(text).strip()


def evaluate_oracle(task: dict, result: dict) -> tuple[bool, list[str]]:
    """Return (passed, failed_check_names). All checks must pass."""
    output = _norm(result.get("output", ""))
    files = result.get("files") or {}
    failed: list[str] = []
    for check in task["oracle"]["checks"]:
        kind, spec = next(iter(check.items()))
        ok = True
        if kind == "exact_match":
            ok = output == _norm(spec["expected"])
        elif kind == "numeric_tol":
            try:
                ok = abs(float(output) - float(spec["expected"])) <= float(spec.get("tol", 0.01))
            except (TypeError, ValueError):
                ok = False
        elif kind == "contains":
            ok = _norm(spec["expected"]) in output
        elif kind == "file_equals":
            ok = _norm(files.get(spec["path"], "")) == _norm(spec["expected"])
        elif kind == "csv_equals":
            got_rows = list(csv.reader(io.StringIO(_norm(files.get(spec["path"], "")))))
            exp_rows = list(csv.reader(io.StringIO(_norm(spec["expected"]))))
            ok = got_rows == exp_rows
        if not ok:
            failed.append(kind)
    return (not failed, failed)
