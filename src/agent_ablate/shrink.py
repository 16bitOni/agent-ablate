"""Shrinker: ddmin-style greedy minimization of a flip.

A *flip* is: baseline passes k-of-n (``pass_threshold``, default 2/3)
but the perturbed variant fails k-of-n (``fail_threshold``, default
2/3). The thresholds exist because real agents are nondeterministic —
a 1/3 wobble is noise, not a flip.

Given a perturbed task built from several edits, the shrinker removes
one edit at a time while the flip persists, looping to a fixpoint. The
result is the minimal edit set that still flips the agent, plus a
trajectory step diff: the first step index where the agent's steps on
the base task and on the minimal perturbed task diverge.
"""

from __future__ import annotations

from .perturbations import apply_edits
from .runner import run_once
from .spec import evaluate_oracle


def is_flip(baseline_flags: list[bool], perturbed_flags: list[bool],
            pass_threshold: float = 2 / 3, fail_threshold: float = 2 / 3) -> bool:
    """Baseline passes often enough AND perturbed fails often enough."""
    if not baseline_flags or not perturbed_flags:
        return False
    b = sum(baseline_flags) / len(baseline_flags)
    p = sum(perturbed_flags) / len(perturbed_flags)
    return b >= pass_threshold and (1 - p) >= fail_threshold


def _run_flags(agent_fn, task: dict, runs: int, seed: int) -> list[bool]:
    import random
    from .runner import task_hash
    thash = task_hash(task)
    return [
        run_once(agent_fn, task,
                 random.Random(f"{seed}:{thash}:{i}").randrange(2**31))[0]
        for i in range(runs)
    ]


def shrink(agent_fn, base_task: dict, edits: list[dict], runs: int = 3,
           seed: int = 42) -> dict:
    """Greedy single-removal minimization. Returns the minimal counterexample."""
    baseline_flags = _run_flags(agent_fn, base_task, runs, seed)
    full_task = apply_edits(base_task, edits)
    full_flags = _run_flags(agent_fn, full_task, runs, seed)
    if not is_flip(baseline_flags, full_flags):
        return {
            "is_flip": False, "edits": edits, "minimal_edits": None,
            "shrink_pct": 0.0, "baseline_pass": baseline_flags,
            "perturbed_pass": full_flags,
        }
    current = list(edits)
    changed = True
    while changed and len(current) > 1:
        changed = False
        for edit in list(current):
            candidate = [e for e in current if e is not edit]
            flags = _run_flags(agent_fn, apply_edits(base_task, candidate), runs, seed)
            if is_flip(baseline_flags, flags):
                current = candidate
                changed = True
                break
    minimal_task = apply_edits(base_task, current)
    minimal_flags = _run_flags(agent_fn, minimal_task, runs, seed)
    shrink_pct = (len(edits) - len(current)) / len(edits) if edits else 0.0
    step_diff = trajectory_step_diff(agent_fn, base_task, minimal_task, seed)
    return {
        "is_flip": True, "edits": edits, "minimal_edits": current,
        "minimal_task": minimal_task, "shrink_pct": shrink_pct,
        "baseline_pass": baseline_flags, "perturbed_pass": minimal_flags,
        "step_diff": step_diff,
    }


def trajectory_step_diff(agent_fn, base_task: dict, perturbed_task: dict,
                         seed: int = 42) -> dict:
    """First step index where the two trajectories diverge."""
    import random
    from .runner import task_hash
    _, base_result = run_once(agent_fn, base_task,
                              random.Random(f"{seed}:{task_hash(base_task)}:0").randrange(2**31))
    _, pert_result = run_once(agent_fn, perturbed_task,
                              random.Random(f"{seed}:{task_hash(perturbed_task)}:0").randrange(2**31))
    base_steps = base_result.get("steps", [])
    pert_steps = pert_result.get("steps", [])
    for i, (a, b) in enumerate(zip(base_steps, pert_steps)):
        if a != b:
            return {"index": i, "base": a, "perturbed": b,
                    "base_steps": base_steps, "perturbed_steps": pert_steps}
    if len(base_steps) != len(pert_steps):
        i = min(len(base_steps), len(pert_steps))
        return {"index": i,
                "base": base_steps[i] if i < len(base_steps) else "<end>",
                "perturbed": pert_steps[i] if i < len(pert_steps) else "<end>",
                "base_steps": base_steps, "perturbed_steps": pert_steps}
    return {"index": None, "base": None, "perturbed": None,
            "base_steps": base_steps, "perturbed_steps": pert_steps}
