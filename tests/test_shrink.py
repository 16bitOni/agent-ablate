"""Shrinker: minimality, flip thresholds, step diff."""

from agent_ablate.demo_agents import fragile_copy_agent, robust_agent
from agent_ablate.perturbations import combined_perturbation
from agent_ablate.shrink import is_flip, shrink, trajectory_step_diff
from agent_ablate.spec import load_suite

TASKS = {t["id"]: t for t in load_suite("tasks")}


def test_is_flip_thresholds():
    assert is_flip([True, True, True], [False, False, False])
    assert is_flip([True, True, False], [False, False, True])  # 2/3 vs 1/3 pass
    assert not is_flip([True, False, False], [False, False, False])  # baseline too weak
    assert not is_flip([True, True, True], [True, True, False])  # perturbed passes 2/3


def test_shrinker_finds_minimal_counterexample_on_real_flip():
    task = TASKS["ld-01"]
    combined = combined_perturbation(task, seed=42)
    assert len(combined.edits) >= 3
    result = shrink(fragile_copy_agent, task, combined.edits, runs=3, seed=42)
    assert result["is_flip"]
    assert len(result["minimal_edits"]) == 1
    assert result["shrink_pct"] >= 0.70  # PRD target: median shrink >= 70%
    assert result["minimal_task"]["_base_id"] == "ld-01"


def test_shrinker_reports_no_flip_for_robust_agent():
    task = TASKS["ld-01"]
    combined = combined_perturbation(task, seed=42)
    result = shrink(robust_agent, task, combined.edits, runs=3, seed=42)
    assert not result["is_flip"]
    assert result["minimal_edits"] is None


def test_shrinker_minimal_edit_still_flips():
    task = TASKS["cc-01"]
    combined = combined_perturbation(task, seed=42)
    result = shrink(fragile_copy_agent, task, combined.edits, runs=3, seed=42)
    assert result["is_flip"]
    assert is_flip(result["baseline_pass"], result["perturbed_pass"])


def test_step_diff_points_at_divergence():
    task = TASKS["ld-01"]
    combined = combined_perturbation(task, seed=42)
    result = shrink(fragile_copy_agent, task, combined.edits, runs=3, seed=42)
    sd = result["step_diff"]
    assert sd["index"] is not None
    assert sd["base"] != sd["perturbed"]
    assert "0.80" in str(sd["base"])  # gold copied at baseline


def test_trajectory_step_diff_identical_trajectories():
    sd = trajectory_step_diff(robust_agent, TASKS["fe-01"], TASKS["fe-01"])
    assert sd["index"] is None
