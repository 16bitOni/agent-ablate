"""Validity gate: is a perturbation meaning-preserving?

Three layers in the PRD; v0.1 implements layer 1 (mechanical checks, where
the invariant is provable) for every class. Layers 2 (LLM judge) and 3
(human spot-check) are deferred: there are no LLM perturbations in v0.1,
so there is nothing for a judge to gate.

:func:`check` dispatches to the class's own ``is_valid`` and returns
``(valid, reason)``. :func:`gate_precision` scores the gate against a
labeled calibration set of (task, perturbed, expected_valid) triples.
"""

from __future__ import annotations

from .perturbations import REGISTRY


def check(task: dict, perturbed: dict, cls: str) -> tuple[bool, str]:
    """Gate one perturbed task. Returns (valid, reason)."""
    if cls not in REGISTRY:
        return False, f"unknown perturbation class {cls!r}"
    try:
        return REGISTRY[cls].is_valid(task, perturbed)
    except Exception as exc:  # a gate crash is a rejection, not a pass
        return False, f"gate error: {exc}"


def gate_precision(calibration: list[tuple[dict, dict, str, bool]]) -> dict:
    """Score the gate on labeled (task, perturbed, class, expected_valid).

    Returns precision/recall/accuracy plus the raw counts, so the report
    can publish them instead of asserting them.
    """
    tp = fp = tn = fn = 0
    failures: list[str] = []
    for task, perturbed, cls, expected in calibration:
        valid, reason = check(task, perturbed, cls)
        if valid and expected:
            tp += 1
        elif valid and not expected:
            fp += 1
            failures.append(f"{task['id']}/{cls}: gate accepted an invalid perturbation ({reason})")
        elif not valid and not expected:
            tn += 1
        else:
            fn += 1
            failures.append(f"{task['id']}/{cls}: gate rejected a valid perturbation ({reason})")
    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    accuracy = (tp + tn) / max(1, tp + fp + tn + fn)
    return {
        "precision": precision, "recall": recall, "accuracy": accuracy,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn, "n": tp + fp + tn + fn,
        "failures": failures,
    }
