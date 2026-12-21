"""Demo agents + spurious-pass detector + the headline result."""

from agent_ablate.demo_agents import (
    fragile_copy_agent,
    fragile_name_agent,
    flaky_agent,
    robust_agent,
)
from agent_ablate.perturbations import generate_all
from agent_ablate.runner import run_suite
from agent_ablate.scoring import score_run
from agent_ablate.spec import evaluate_oracle, load_suite
from agent_ablate.spurious import detect_spurious

TASKS = {t["id"]: t for t in load_suite("tasks")}


def test_all_demo_agents_pass_baseline():
    for agent in (robust_agent, fragile_copy_agent, fragile_name_agent):
        for task in TASKS.values():
            passed, _ = evaluate_oracle(task, agent(task, task["tools"]))
            assert passed, f"{agent.__name__} failed baseline {task['id']}"


def test_fragile_copy_fails_under_distractor():
    task = TASKS["cc-01"]
    for variant in generate_all(task, seed=42, k=3)["distractor_doc"]:
        passed, _ = evaluate_oracle(task, fragile_copy_agent(variant.task, task["tools"]))
        assert not passed
    # ... but the robust agent still passes them all.
    for variant in generate_all(task, seed=42, k=3)["distractor_doc"]:
        passed, _ = evaluate_oracle(task, robust_agent(variant.task, task["tools"]))
        assert passed


def test_fragile_name_fails_under_rename_only():
    task = TASKS["fe-01"]
    for variant in generate_all(task, seed=42, k=3)["lexical_rename"]:
        passed, _ = evaluate_oracle(task, fragile_name_agent(variant.task, task["tools"]))
        assert not passed
    for variant in generate_all(task, seed=42, k=3)["benign_error"]:
        passed, _ = evaluate_oracle(task, fragile_name_agent(variant.task, task["tools"]))
        assert passed


def test_headline_brittleness_orthogonal_to_accuracy():
    """fragile-copy matches robust on capability but is far more brittle."""
    runs = {}
    for name, agent in (("robust", robust_agent), ("fragile-copy", fragile_copy_agent),
                        ("flaky", flaky_agent)):
        run = run_suite(agent, "tasks", runs=2, seed=42, k=2, agent_name=name)
        runs[name] = score_run(run)
    assert runs["robust"]["capability"] == runs["fragile-copy"]["capability"] == 1.0
    assert runs["fragile-copy"]["brittleness"] > runs["robust"]["brittleness"] + 0.3
    assert runs["flaky"]["capability"] < runs["robust"]["capability"]  # worst capability
    assert runs["flaky"]["brittleness"] < runs["fragile-copy"]["brittleness"]


def test_spurious_detector_flags_verbatim_copy_on_derivation_task():
    task = TASKS["cc-01"]  # requires_derivation
    result = fragile_copy_agent(task, task["tools"])
    flags = detect_spurious(task, result)
    assert [f["flag"] for f in flags] == ["verbatim_copy"]


def test_spurious_detector_does_not_flag_derivation():
    task = TASKS["cc-01"]
    result = robust_agent(task, task["tools"])
    assert detect_spurious(task, result) == []


def test_spurious_detector_does_not_flag_non_derivation_tasks():
    task = TASKS["fe-01"]  # requires_derivation is False
    result = fragile_copy_agent(task, task["tools"])
    assert detect_spurious(task, result) == []
