"""Report rendering, regression export, adapters, CLI end-to-end."""

import json
import subprocess
import sys

import pytest

from agent_ablate.adapters import CallableAdapter, LangGraphAdapter, ShellAdapter
from agent_ablate.demo_agents import fragile_copy_agent, robust_agent
from agent_ablate.report import build_report, export_regressions, render_html, write_report
from agent_ablate.runner import run_suite
from agent_ablate.scoring import score_run
from agent_ablate.shrink import shrink
from agent_ablate.perturbations import combined_perturbation
from agent_ablate.spec import load_suite


def _small_run():
    run = run_suite(robust_agent, "tasks", runs=2, seed=42, k=2, agent_name="robust")
    return run


def test_report_json_and_html_round_trip(tmp_path):
    report = build_report(_small_run(), model="scripted demo")
    json_path, html_path = write_report(report, tmp_path)
    assert json.loads(json_path.read_text())["agent"] == "robust"
    html = html_path.read_text()
    assert "robust" in html
    assert "<svg" in html
    assert "Brittleness Score" in html
    assert "Reproducibility appendix" in html


def test_render_html_is_self_contained():
    html = render_html(build_report(_small_run()))
    assert "http://" not in html and "https://" not in html
    assert "<script" not in html


def test_export_regressions_writes_yaml_and_runnable_test(tmp_path):
    task = next(t for t in load_suite("tasks") if t["id"] == "ld-01")
    combined = combined_perturbation(task, seed=42)
    result = shrink(fragile_copy_agent, task, combined.edits, runs=3, seed=42)
    assert result["is_flip"]
    result["task_id"] = "ld-01"
    written, test_path = export_regressions([result], tmp_path)
    assert len(written) == 1 and written[0].suffix == ".yaml"
    assert test_path.exists()
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", str(test_path), "-q"],
        capture_output=True, text=True, cwd=".")
    assert proc.returncode == 0, proc.stdout + proc.stderr


def test_callable_adapter_wraps_a_function():
    adapter = CallableAdapter(robust_agent, name="wrapped")
    assert adapter.name == "wrapped"
    task = load_suite("tasks")[0]
    assert adapter(task, task["tools"])["output"]


def test_shell_adapter_runs_a_json_command(tmp_path):
    script = tmp_path / "agent.py"
    script.write_text(
        "import json, sys\n"
        "payload = json.load(sys.stdin)\n"
        "print(json.dumps({'output': '482.50', 'files': {}, 'steps': [], 'tool_calls': []}))\n",
        encoding="utf-8")
    adapter = ShellAdapter([sys.executable, str(script)])
    task = next(t for t in load_suite("tasks") if t["id"] == "fe-01")
    result = adapter(task, task["tools"])
    assert result["output"] == "482.50"


def test_shell_adapter_bad_json_is_a_failed_run_not_a_crash():
    adapter = ShellAdapter([sys.executable, "-c", "print('not json')"])
    task = load_suite("tasks")[0]
    result = adapter(task, task["tools"])
    assert result["output"] == "" and "error" in result


def test_langgraph_adapter_requires_invoke_and_is_honest_without_langgraph():
    with pytest.raises(TypeError):
        LangGraphAdapter(object())
    try:
        import langgraph  # noqa: F401
        pytest.skip("langgraph installed; stub-error path not exercised")
    except ImportError:
        class FakeGraph:
            def invoke(self, state):
                raise ImportError("No module named 'langgraph'")
        with pytest.raises(ImportError, match="langgraph is not installed"):
            LangGraphAdapter(FakeGraph())({"id": "x"}, [])


def test_cli_demo_end_to_end(tmp_path):
    proc = subprocess.run(
        [sys.executable, "-m", "agent_ablate", "demo", "--runs", "2",
         "--seed", "42", "--out", str(tmp_path / "demo")],
        capture_output=True, text=True, cwd=".")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "fragile-copy" in proc.stdout
    assert "robust" in proc.stdout
    assert (tmp_path / "demo" / "robust" / "report.html").exists()
    assert (tmp_path / "demo" / "fragile-copy" / "report.json").exists()


def test_cli_run_shrink_and_regressions(tmp_path):
    out = tmp_path / "run"
    proc = subprocess.run(
        [sys.executable, "-m", "agent_ablate", "run", "--suite", "tasks",
         "--agent", "fragile-copy", "--runs", "2", "--seed", "42",
         "--out", str(out), "--shrink-one", "--export-regressions"],
        capture_output=True, text=True, cwd=".")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert (out / "report.json").exists()
    assert (out / "report.html").exists()
    assert (out / "run.json").exists()
    assert list((out / "regressions").glob("*.yaml"))
    assert (out / "test_regressions.py").exists()


def test_cli_shrink_reports_minimal_counterexample():
    proc = subprocess.run(
        [sys.executable, "-m", "agent_ablate", "shrink", "--task", "ld-01",
         "--agent", "fragile-copy", "--runs", "3", "--seed", "42"],
        capture_output=True, text=True, cwd=".")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "minimal" in proc.stdout
    assert "first diverging step" in proc.stdout


def test_new_task_template_passes_check(tmp_path):
    from agent_ablate.cli import main
    path = tmp_path / "mine" / "inv-01.yaml"
    assert main(["new-task", str(path)]) == 0
    assert load_suite(path.parent)[0]["id"] == "inv-01"
    assert main(["check", "--suite", str(path.parent)]) == 0
    with pytest.raises(SystemExit):  # never overwrites a task
        main(["new-task", str(path)])


def test_cli_bad_suite_is_a_clean_error(capsys):
    from agent_ablate.cli import main
    assert main(["run", "--suite", "no-such-dir"]) == 2
    assert "suite directory not found" in capsys.readouterr().err


def test_cli_bad_agent_module_is_a_clean_error():
    from agent_ablate.cli import _load_agent
    with pytest.raises(SystemExit, match="cannot load agent"):
        _load_agent("no_such_module_xyz:fn")
