"""CLI: ``agent-ablate run | demo | report | shrink | list | new-task | check``."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from .demo_agents import DEMO_AGENTS, get_demo_agent
from .perturbations import combined_perturbation, generate_all
from .report import build_report, export_regressions, load_report_json, render_html, write_report
from .runner import ProviderError, run_suite
from .scoring import score_run
from .shrink import shrink
from .spec import TaskError, load_suite, load_task
from .validity import check, gate_precision

def _default_suite() -> Path:
    """Seed suite location: repo checkout first, installed package second.

    In a checkout, ``tasks/`` lives at the repo root; in an installed
    wheel/sdist it is shipped as package data under ``agent_ablate/tasks``.
    """
    here = Path(__file__).resolve()
    repo_tasks = here.parent.parent.parent / "tasks"
    if repo_tasks.is_dir():
        return repo_tasks
    return here.parent / "tasks"


DEFAULT_SUITE = _default_suite()


def _load_agent(spec: str, base_url: str | None = None, api_key_env: str | None = None):
    from .llm_agent import agent_from_spec
    try:
        llm = agent_from_spec(spec, base_url, api_key_env)  # deepseek:<model>, ...
    except RuntimeError as exc:  # missing API key: fail loudly, not as 0% pass
        raise SystemExit(str(exc)) from exc
    if llm is not None:
        return llm, spec
    if ":" in spec:  # module:function path, e.g. my_agent:run
        module_name, fn_name = spec.rsplit(":", 1)
        try:
            return getattr(importlib.import_module(module_name), fn_name), spec
        except (ImportError, AttributeError) as exc:
            raise SystemExit(f"cannot load agent {spec!r}: {exc}") from exc
    if spec in DEMO_AGENTS:
        return get_demo_agent(spec), spec
    raise SystemExit(f"unknown agent {spec!r}; use one of {sorted(DEMO_AGENTS)} or module:function")


def _calibration_gate(suite_dir: Path) -> dict:
    """Gate precision/recall on the labeled calibration set
    (``agent_ablate.calibration``): generated valid perturbations plus
    hand-built invalid ones, each breaking exactly one invariant."""
    from .calibration import build_calibration
    return gate_precision(build_calibration(str(suite_dir)))


def cmd_run(args) -> int:
    agent_fn, name = _load_agent(args.agent, args.base_url, args.api_key_env)
    suite = Path(args.suite)
    out = Path(args.out)
    run_doc = run_suite(agent_fn, suite, runs=args.runs, seed=args.seed,
                        k=args.k, agent_name=name,
                        cache_path=None if args.no_cache else out / "cache.json",
                        early_stop=args.early_stop, workers=args.workers)
    gate = _calibration_gate(suite)
    shrink_cases = []
    if args.shrink_one:
        shrink_cases = _shrink_worst(agent_fn, run_doc, suite, args)
    report = build_report(run_doc, gate=gate, shrink_cases=shrink_cases,
                          model="scripted demo" if name in DEMO_AGENTS else "user agent")
    json_path, html_path = write_report(report, out)
    (out / "run.json").write_text(json.dumps(run_doc, indent=1), encoding="utf-8")
    if args.export_regressions and shrink_cases:
        written, test_path = export_regressions(shrink_cases, out)
        print(f"regressions: {len(written)} cases -> {test_path}")
    scoring = score_run(run_doc)
    print(f"agent={name} capability={scoring['capability']:.2%} "
          f"brittleness={scoring['brittleness']:.3f} "
          f"CI95={scoring['ci95']} tasks={scoring['n_tasks']}")
    print(f"wrote {json_path} {html_path} {(out / 'run.json')}")
    return 0


def _shrink_worst(agent_fn, run_doc, suite, args) -> list[dict]:
    """Shrink the single worst (most brittle) task for this agent."""
    scoring = score_run(run_doc)
    worst = max(scoring["per_task"].items(), key=lambda kv: kv[1]["brittleness"])
    task_id = worst[0]
    task = next(t for t in load_suite(suite) if t["id"] == task_id)
    combined = combined_perturbation(task, args.seed)
    result = shrink(agent_fn, task, combined.edits, runs=args.runs, seed=args.seed)
    if not result["is_flip"]:
        return []
    result["task_id"] = task_id
    result["minimal_edits"] = [
        {**e, "description": _describe_edit(e)} for e in result["minimal_edits"]
    ]
    return [result]


def _describe_edit(edit: dict) -> str:
    kind = edit["kind"]
    if kind == "rename":
        return "rename " + ", ".join(f"{k}->{v}" for k, v in edit["mapping"].items())
    if kind == "reorder":
        return f"reorder {edit['target']} to order {edit['order']}"
    if kind == "distractor":
        return f"add decoy file {edit['filename']!r}"
    if kind == "tool_shuffle":
        return f"shuffle tools to {edit['order']}"
    if kind == "benign_error":
        return "prepend failed-attempt transcript"
    return str(edit)


def cmd_demo(args) -> int:
    suite = Path(args.suite)
    rows = []
    for name in DEMO_AGENTS:
        agent_fn = get_demo_agent(name)
        run_doc = run_suite(agent_fn, suite, runs=args.runs, seed=args.seed,
                            k=args.k, agent_name=name)
        scoring = score_run(run_doc)
        rows.append((name, scoring["capability"], scoring["brittleness"], scoring["ci95"]))
        out = Path(args.out) / name
        gate = _calibration_gate(suite)
        shrink_cases = _shrink_worst(agent_fn, run_doc, suite, args) if name == "fragile-copy" else []
        report = build_report(run_doc, gate=gate, shrink_cases=shrink_cases,
                              model="scripted demo")
        write_report(report, out)
    print(f"{'agent':<14}{'capability':>12}{'brittleness':>13}  {'95% CI':>16}")
    for name, cap, brit, ci in rows:
        print(f"{name:<14}{cap:>11.1%} {brit:>12.3f}  [{ci[0]:.3f}, {ci[1]:.3f}]")
    print()
    print("Headline: fragile-copy matches robust on baseline capability but is")
    print("far more brittle — brittleness is orthogonal to accuracy.")
    print(f"Reports: {Path(args.out)}/<agent>/report.html")
    return 0


def cmd_report(args) -> int:
    report = load_report_json(args.input)
    html_path = Path(args.html) if args.html else Path(args.input).parent / "report.html"
    html_path.write_text(render_html(report), encoding="utf-8")
    print(f"wrote {html_path}")
    return 0


def cmd_shrink(args) -> int:
    agent_fn, name = _load_agent(args.agent, args.base_url, args.api_key_env)
    task = load_task(Path(args.suite) / f"{args.task}.yaml")
    combined = combined_perturbation(task, args.seed)
    result = shrink(agent_fn, task, combined.edits, runs=args.runs, seed=args.seed)
    if not result["is_flip"]:
        print(f"no flip for {args.task} with agent {name} "
              f"(baseline {result['baseline_pass']}, perturbed {result['perturbed_pass']})")
        return 1
    print(f"flip on {args.task} (agent {name}): {len(combined.edits)} edits -> "
          f"{len(result['minimal_edits'])} minimal ({result['shrink_pct']:.0%} shrink)")
    for edit in result["minimal_edits"]:
        print(f"  - {_describe_edit(edit)}")
    sd = result["step_diff"]
    print(f"first diverging step #{sd['index']}: {sd['base']!r} -> {sd['perturbed']!r}")
    return 0


def cmd_list(args) -> int:
    for task in load_suite(Path(args.suite)):
        print(f"{task['id']:<8} {task['family']:<24} {task['instruction'].splitlines()[0][:70]}")
    return 0


TASK_TEMPLATE = """\
# An agent-ablate task. After editing, run:  agent-ablate check --suite <this folder>
id: {task_id}                # unique within the suite
# family picks how decoys and stale transcripts are worded:
#   file-extract (uses values.field_label) | lookup-with-distractor (needs values.key)
#   multi-step (CSV output) | calc-from-context | anything else (treated like file-extract)
family: file-extract
# Lines starting with "- " are steps; reorder_steps shuffles them, so keep them independent.
instruction: |
  Read invoice.txt and report the total.
  - Open invoice.txt.
  - Find the line starting with 'Total:'.
  - Report only the value, nothing else.
context:
  files:                     # the agent's whole world; lexical_rename renames these everywhere
    invoice.txt: |
      INVOICE #1041
      Total: 482.50
  values:                    # helper data for perturbations; never shown to an LLM agent
    field_label: 'Total:'
tools: [read_file, list_files]  # tool_shuffle reorders this list (needs 2+ tools)
oracle:
  type: programmatic
  checks:                    # all must pass: exact_match | numeric_tol | contains | file_equals | csv_equals
    - exact_match: {{expected: '482.50'}}
    # - numeric_tol: {{expected: 482.5, tol: 0.01}}
    # - file_equals: {{path: out/report.csv, expected: "item,amount\\ntotal,165\\n"}}
requires_derivation: false   # true if the answer must be computed, not copied
budget: {{max_steps: 40, max_seconds: 300}}
"""


def cmd_new_task(args) -> int:
    path = Path(args.path)
    if path.exists():
        raise SystemExit(f"{path} already exists; not overwriting it")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(TASK_TEMPLATE.format(task_id=args.id or path.stem), encoding="utf-8")
    print(f"wrote {path}; edit it, then: agent-ablate check --suite {path.parent}")
    return 0


def cmd_check(args) -> int:
    """Validate a suite and preview its perturbations, without running an agent."""
    tasks = load_suite(Path(args.suite))  # raises on bad YAML / oracle
    problems = 0
    for task in tasks:
        counts = []
        for cls, perts in generate_all(task, args.seed, k=args.k).items():
            counts.append(f"{cls}={len(perts)}")
            for pert in perts:
                valid, reason = check(task, pert.task, cls)
                if not valid:
                    problems += 1
                    print(f"  {task['id']}/{cls}: invalid perturbation: {reason}")
        print(f"{task['id']:<10} {task['family']:<24} " + " ".join(counts))
    print(f"{len(tasks)} tasks, {problems} problems "
          "(a class with 0 variants does not apply to that task and is skipped in scoring)")
    return 1 if problems else 0


def _add_llm_args(p) -> None:
    p.add_argument("--base-url", help="any OpenAI-compatible endpoint, "
                   "e.g. http://localhost:11434/v1 (use with --agent <label>:<model>)")
    p.add_argument("--api-key-env", help="env var holding the API key for --base-url "
                   "(omit for a server that needs no key)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent-ablate",
                                     description="Brittleness testing for LLM agents.")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="run a suite against one agent")
    p.add_argument("--suite", default=str(DEFAULT_SUITE))
    p.add_argument("--agent", default="robust")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k", type=int, default=3, help="perturbations per class")
    p.add_argument("--out", default="report")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--early-stop", action="store_true")
    p.add_argument("--shrink-one", action="store_true",
                   help="shrink the worst task and include it in the report")
    p.add_argument("--export-regressions", action="store_true")
    p.add_argument("--workers", type=int, default=1,
                   help="tasks to run at once (try 4-8 for API models; same results)")
    _add_llm_args(p)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("demo", help="run all 4 scripted demo agents on the seed suite")
    p.add_argument("--suite", default=str(DEFAULT_SUITE))
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--out", default="report/demo")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("report", help="re-render HTML from a report JSON")
    p.add_argument("--input", required=True)
    p.add_argument("--html")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("shrink", help="shrink a combined perturbation to its minimal flip")
    p.add_argument("--suite", default=str(DEFAULT_SUITE))
    p.add_argument("--task", required=True)
    p.add_argument("--agent", default="fragile-copy")
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=42)
    _add_llm_args(p)
    p.set_defaults(func=cmd_shrink)

    p = sub.add_parser("list", help="list tasks in a suite")
    p.add_argument("--suite", default=str(DEFAULT_SUITE))
    p.set_defaults(func=cmd_list)

    p = sub.add_parser("new-task", help="write a commented task template to start from")
    p.add_argument("path", help="where to write it, e.g. my_tasks/inv-01.yaml")
    p.add_argument("--id", help="task id (default: the file name)")
    p.set_defaults(func=cmd_new_task)

    p = sub.add_parser("check", help="validate a suite and count its perturbations (no agent runs)")
    p.add_argument("--suite", default=str(DEFAULT_SUITE))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k", type=int, default=3)
    p.set_defaults(func=cmd_check)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (TaskError, ProviderError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted; finished runs are saved in the cache, rerun to resume",
              file=sys.stderr)
        return 130


if __name__ == "__main__":
    sys.exit(main())
