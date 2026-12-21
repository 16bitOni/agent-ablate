"""Runner: reproducibility, caching, early stop, seeded flakiness."""

from agent_ablate.demo_agents import flaky_agent, robust_agent
from agent_ablate.runner import run_once, run_suite
from agent_ablate.spec import load_suite

TASKS = load_suite("tasks")


def test_same_seed_same_suite_identical():
    a = run_suite(robust_agent, "tasks", runs=2, seed=42, agent_name="robust")
    b = run_suite(robust_agent, "tasks", runs=2, seed=42, agent_name="robust")
    assert a == b


def test_robust_identical_across_seeds_flaky_may_differ():
    a = run_suite(robust_agent, "tasks", runs=2, seed=42, agent_name="robust")
    b = run_suite(robust_agent, "tasks", runs=2, seed=7, agent_name="robust")
    assert a["tasks"] == b["tasks"]


def test_flaky_is_seeded_deterministic_per_run_seed():
    task = next(t for t in TASKS if t["id"] == "cc-01")
    first = [run_once(flaky_agent, task, s)[0] for s in range(10)]
    second = [run_once(flaky_agent, task, s)[0] for s in range(10)]
    assert first == second
    assert any(first) and not all(first)  # genuinely flaky across seeds


def test_cache_skips_agent_on_second_run(tmp_path):
    calls = {"n": 0}

    def counting_agent(task, tools):
        calls["n"] += 1
        return robust_agent(task, tools)

    cache_path = tmp_path / "cache.json"
    run_suite(counting_agent, "tasks", runs=2, seed=42, agent_name="counting",
              cache_path=cache_path)
    first_calls = calls["n"]
    assert first_calls > 0
    run_suite(counting_agent, "tasks", runs=2, seed=42, agent_name="counting",
              cache_path=cache_path)
    assert calls["n"] == first_calls, "cache should have served every call"


def test_agent_exception_counts_as_failed_run_not_crash():
    def boom(task, tools):
        raise RuntimeError("kaboom")

    task = TASKS[0]
    passed, result = run_once(boom, task, run_seed=0)
    assert not passed
    assert "kaboom" in result["steps"][0]


def test_early_stop_marks_never_passing_tasks():
    def always_fail(task, tools):
        return {"output": "", "files": {}, "steps": [], "tool_calls": []}

    run = run_suite(always_fail, "tasks", runs=2, seed=42, agent_name="fail",
                    early_stop=True)
    for block in run["tasks"].values():
        assert block["early_stopped"] is True
        assert all(not p for variants in block["classes"].values()
                   for variant in variants for p in variant)


def test_changed_agent_misses_the_cache(tmp_path):
    calls = {"n": 0}

    def counting_agent(task, tools):
        calls["n"] += 1
        return robust_agent(task, tools)

    cache_path = tmp_path / "cache.json"
    counting_agent.fingerprint = "v1"
    run_suite(counting_agent, "tasks", runs=1, k=1, agent_name="a", cache_path=cache_path)
    first = calls["n"]
    counting_agent.fingerprint = "v2"  # the agent was edited
    run_suite(counting_agent, "tasks", runs=1, k=1, agent_name="a", cache_path=cache_path)
    assert calls["n"] == 2 * first, "an edited agent must be re-run, not served stale results"


def test_parallel_workers_match_serial():
    serial = run_suite(flaky_agent, "tasks", runs=2, seed=42, k=2, agent_name="f")
    parallel = run_suite(flaky_agent, "tasks", runs=2, seed=42, k=2, agent_name="f", workers=4)
    assert parallel == serial
    assert list(parallel["tasks"]) == list(serial["tasks"])  # same order
