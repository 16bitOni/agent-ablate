"""Task spec loading and oracle checks."""

import pytest

from agent_ablate.spec import (
    TaskError,
    evaluate_oracle,
    gold_expected,
    load_suite,
    load_task,
    validate_task,
)


def test_suite_loads_24_tasks_across_4_families():
    tasks = load_suite("tasks")
    assert len(tasks) == 24
    families = {t["family"] for t in tasks}
    assert families == {"file-extract", "calc-from-context",
                        "lookup-with-distractor", "multi-step"}
    for family in families:
        assert sum(1 for t in tasks if t["family"] == family) == 6


def test_task_ids_unique_and_oracles_programmatic():
    tasks = load_suite("tasks")
    assert len({t["id"] for t in tasks}) == 24
    for task in tasks:
        assert task["oracle"]["type"] == "programmatic"
        assert task["oracle"]["checks"]
        assert gold_expected(task)


def test_load_task_rejects_missing_field(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: x\nfamily: file-extract\n", encoding="utf-8")
    with pytest.raises(TaskError):
        load_task(bad)


def test_validate_rejects_unknown_oracle_check():
    task = {"id": "x", "family": "f", "instruction": "i",
            "context": {}, "tools": [],
            "oracle": {"type": "programmatic", "checks": [{"magic": {}}]}}
    with pytest.raises(TaskError):
        validate_task(task)


def test_exact_match_oracle():
    task = {"oracle": {"type": "programmatic",
                       "checks": [{"exact_match": {"expected": "482.50"}}]}}
    assert evaluate_oracle(task, {"output": "482.50"})[0]
    assert not evaluate_oracle(task, {"output": "482.5"})[0]
    assert not evaluate_oracle(task, {"output": " 482.50 "})[0] is False  # stripped


def test_numeric_tol_oracle():
    task = {"oracle": {"type": "programmatic",
                       "checks": [{"numeric_tol": {"expected": 165, "tol": 0.5}}]}}
    assert evaluate_oracle(task, {"output": "165.2"})[0]
    assert not evaluate_oracle(task, {"output": "166"})[0]
    assert not evaluate_oracle(task, {"output": "abc"})[0]


def test_contains_and_file_equals_oracles():
    task = {"oracle": {"type": "programmatic", "checks": [
        {"contains": {"expected": "done"}},
        {"file_equals": {"path": "out/report.csv", "expected": "a,b\n1,2\n"}},
    ]}}
    good = {"output": "all done", "files": {"out/report.csv": "a,b\n1,2\n"}}
    assert evaluate_oracle(task, good)[0]
    assert not evaluate_oracle(task, {"output": "done", "files": {}})[0]


def test_csv_equals_ignores_trailing_newline():
    task = {"oracle": {"type": "programmatic", "checks": [
        {"csv_equals": {"path": "out/report.csv", "expected": "item,amount\ntotal,165\n"}}]}}
    assert evaluate_oracle(task, {"output": "", "files": {"out/report.csv": "item,amount\ntotal,165"}})[0]
    assert not evaluate_oracle(task, {"output": "", "files": {"out/report.csv": "item,amount\ntotal,166\n"}})[0]
