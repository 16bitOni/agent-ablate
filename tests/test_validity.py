"""Validity gate: accepts valid perturbations, rejects invalid ones.

The calibration set lives in ``agent_ablate.calibration`` (shared with
the CLI report, so the published precision is measured on this set):
generated valid perturbations plus hand-built invalid ones, each
breaking exactly one invariant.
"""

import pytest

from agent_ablate.calibration import build_calibration
from agent_ablate.perturbations import generate_all
from agent_ablate.spec import load_suite
from agent_ablate.validity import check, gate_precision

TASKS = {t["id"]: t for t in load_suite("tasks")}


def test_gate_rejects_invalid():
    invalid = [c for c in build_calibration("tasks") if not c[3]]
    assert len(invalid) == 6
    for task, perturbed, cls, _ in invalid:
        valid, reason = check(task, perturbed, cls)
        assert not valid, f"gate accepted invalid {cls}: {reason}"


def test_gate_accepts_valid_variants():
    for task in list(TASKS.values())[:6]:
        for cls, variants in generate_all(task, seed=1, k=1).items():
            for variant in variants:
                assert check(task, variant.task, cls)[0]


def test_gate_precision_on_calibration_set():
    result = gate_precision(build_calibration("tasks"))
    assert result["precision"] >= 0.90, result
    assert result["recall"] >= 0.90, result
    assert result["n"] == len(build_calibration("tasks"))
    assert result["tn"] == 6  # all six hand-built invalid cases rejected


def test_gate_rejects_unknown_class():
    task = TASKS["fe-01"]
    valid, _ = check(task, task, "no_such_class")
    assert not valid
