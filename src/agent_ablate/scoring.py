"""Brittleness Score — PRD section 9, v0 formula, frozen in v0.1.

For task *t* and class *c*: baseline pass rate ``b(t)`` over N seeded
runs; perturbed pass rate ``p_c(t)`` averaged over K perturbations x N
runs. ``sigma(t)`` is the run-to-run pass-rate std-dev (std-dev of the
N per-run 0/1 outcomes at baseline).

``B = mean_t [ max(0, mean_c( b(t) - p_c(t) ) - lambda * sigma(t) )]``,
clamped to [0, 1], equal class weights, ``lambda = 0.5`` by default.
The ``lambda * sigma`` term is the variance penalty: a flaky agent
whose pass rate wobbles run to run is not *brittle*, it is noisy, and
the penalty stops noise from inflating the score.

``B`` is a *drop*, not an error rate: a uniformly bad agent scores ~0.
That is deliberate — brittleness is orthogonal to accuracy. Report the
capability pass rate next to B, always, never alone.

Confidence intervals: seeded percentile bootstrap over tasks
(resample task ids with replacement, recompute B, 95% interval).
"""

from __future__ import annotations

import math
import random
import statistics

DEFAULT_LAMBDA = 0.5


def _pass_rate(flags: list[bool]) -> float:
    return sum(1 for f in flags if f) / len(flags) if flags else 0.0


def _stddev(flags: list[bool]) -> float:
    if len(flags) < 2:
        return 0.0
    return statistics.pstdev([1.0 if f else 0.0 for f in flags])


def score_task(block: dict, lambda_: float = DEFAULT_LAMBDA) -> dict:
    """Score one task block from the runner."""
    baseline = block["baseline"]
    b = _pass_rate(baseline)
    sigma = _stddev(baseline)
    per_class: dict[str, float] = {}
    for cls, outcomes in block["classes"].items():
        flat = [flag for variant in outcomes for flag in variant]
        if not flat:
            # No variants were generated for this class on this task
            # (e.g. tool_shuffle on a single-tool task): the class is
            # not applicable here, so it must not count as a drop.
            continue
        per_class[cls] = _pass_rate(flat)
    drops = {cls: b - p for cls, p in per_class.items()}
    mean_drop = sum(drops.values()) / len(drops) if drops else 0.0
    raw = max(0.0, mean_drop - lambda_ * sigma)
    return {
        "baseline": b, "sigma": sigma, "per_class": per_class,
        "drops": drops, "mean_drop": mean_drop,
        "brittleness": min(1.0, raw),
    }


def score_run(run_doc: dict, lambda_: float = DEFAULT_LAMBDA,
              bootstrap: int = 1000, bootstrap_seed: int = 0) -> dict:
    """Score a whole run document. Returns score + breakdowns + CI."""
    tasks = run_doc["tasks"]
    per_task = {tid: score_task(block, lambda_) for tid, block in tasks.items()}
    if not per_task:
        return {"brittleness": 0.0, "capability": 0.0, "per_task": {},
                "per_class": {}, "ci95": [0.0, 0.0], "n_tasks": 0}
    score = sum(t["brittleness"] for t in per_task.values()) / len(per_task)
    capability = sum(t["baseline"] for t in per_task.values()) / len(per_task)
    per_class: dict[str, float] = {}
    classes = set()
    for t in per_task.values():
        classes.update(t["drops"].keys())
    for cls in classes:
        present = [t["drops"][cls] for t in per_task.values() if cls in t["drops"]]
        per_class[cls] = sum(present) / len(present) if present else 0.0
    ci = _bootstrap_ci(list(per_task.values()), lambda_, bootstrap, bootstrap_seed)
    return {
        "brittleness": min(1.0, max(0.0, score)),
        "capability": capability,
        "per_task": per_task, "per_class": per_class,
        "ci95": ci, "n_tasks": len(per_task),
        "lambda": lambda_,
    }


def _bootstrap_ci(per_task_scores: list[dict], lambda_: float,
                  reps: int, seed: int) -> list[float]:
    if reps <= 0 or not per_task_scores:
        return [0.0, 0.0]
    rng = random.Random(seed)
    n = len(per_task_scores)
    values = [t["brittleness"] for t in per_task_scores]
    boots = []
    for _ in range(reps):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(sample) / n)
    boots.sort()
    lo = boots[max(0, int(0.025 * reps) - 1)]
    hi = boots[min(reps - 1, int(0.975 * reps) - 1)]
    return [round(lo, 4), round(hi, 4)]
