"""Real-life benchmark suite (tasks_real_life/): 12 grounded tasks.

Mirrors the seed-suite tests, but on the new suite: every task loads and
validates, every generated perturbation passes the validity gate, the
gate scores >= 0.90 precision/recall on a new-suite calibration set
(generated valid + 6 hand-built invalid cases), and the headline holds —
fragile-copy matches robust on baseline capability but is far more
brittle, while flaky is worse on capability but not brittle.
"""


import pytest

from agent_ablate.calibration import build_calibration
from agent_ablate.demo_agents import (
    flaky_agent,
    fragile_copy_agent,
    fragile_name_agent,
    robust_agent,
)
from agent_ablate.perturbations import combined_perturbation, generate_all
from agent_ablate.runner import run_suite
from agent_ablate.scoring import score_run
from agent_ablate.shrink import shrink
from agent_ablate.spec import evaluate_oracle, load_suite
from agent_ablate.validity import check, gate_precision

SUITE = "tasks_real_life"
TASKS = {t["id"]: t for t in load_suite(SUITE)}

EXPECTED_IDS = [f"rl-{i:02d}" for i in range(1, 13)]


def test_all_twelve_tasks_load_and_validate():
    assert sorted(TASKS) == EXPECTED_IDS
    for task in TASKS.values():
        assert task["family"] in (
            "file-extract", "calc-from-context",
            "lookup-with-distractor", "multi-step",
        )
        assert task["oracle"]["type"] == "programmatic"
        assert task["oracle"]["checks"]
        assert task["context"]["files"]
        assert task["tools"]


def test_all_demo_agents_pass_baseline():
    for agent in (robust_agent, fragile_copy_agent, fragile_name_agent):
        for task in TASKS.values():
            passed, _ = evaluate_oracle(task, agent(task, task["tools"]))
            assert passed, f"{agent.__name__} failed baseline {task['id']}"


def test_three_valid_perturbations_per_applicable_class():
    for task in TASKS.values():
        variants = generate_all(task, seed=42, k=3)
        for cls, perts in variants.items():
            if cls == "tool_shuffle":
                # Only the multi-step task has >= 2 tools.
                if task["id"] == "rl-09":
                    assert len(perts) == 3, f"{task['id']}/{cls}: {len(perts)}"
                else:
                    assert perts == [], f"{task['id']}/{cls}: expected none"
                continue
            assert len(perts) == 3, f"{task['id']}/{cls}: {len(perts)}"
            for pert in perts:
                valid, reason = check(task, pert.task, cls)
                assert valid, f"{task['id']}/{cls} rejected: {reason}"


def test_gate_precision_on_real_life_calibration_set():
    result = gate_precision(build_calibration(SUITE))
    assert result["precision"] >= 0.90, result
    assert result["recall"] >= 0.90, result
    assert result["n"] == 55  # 49 generated valid + 6 hand-built invalid
    assert result["tn"] == 6  # all six hand-built invalid cases rejected


def test_headline_fragile_copy_more_brittle_than_robust():
    """fragile-copy matches robust on capability but is far more brittle."""
    runs = {}
    for name, agent in (("robust", robust_agent),
                        ("fragile-copy", fragile_copy_agent),
                        ("flaky", flaky_agent)):
        run = run_suite(agent, SUITE, runs=3, seed=42, k=3, agent_name=name)
        runs[name] = score_run(run)
    assert runs["robust"]["capability"] == runs["fragile-copy"]["capability"] == 1.0
    assert runs["fragile-copy"]["brittleness"] > runs["robust"]["brittleness"] + 0.3
    assert runs["flaky"]["capability"] < runs["robust"]["capability"]
    assert runs["flaky"]["brittleness"] < runs["fragile-copy"]["brittleness"]


def test_shrinker_finds_single_edit_counterexample_on_rl_01():
    task = TASKS["rl-01"]
    combined = combined_perturbation(task, seed=42)
    assert len(combined.edits) >= 3
    result = shrink(fragile_copy_agent, task, combined.edits, runs=3, seed=42)
    assert result["is_flip"]
    assert len(result["minimal_edits"]) == 1
    assert result["shrink_pct"] >= 0.70
    assert result["step_diff"]["index"] is not None
    assert "342.18" in str(result["step_diff"]["base"])  # gold copied at baseline
