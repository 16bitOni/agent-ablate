"""Report: JSON + single self-contained HTML (inline CSS only, no JS/CDN),
plus regression-suite export of minimized counterexamples.

The HTML shows capability (pass rate) vs. brittleness as a plain SVG
scatter — no chart library — plus per-task and per-class tables, the top
counterexamples with their minimal diff, validity-gate precision, and a
reproducibility appendix (seeds, agent, model, cost).
"""

from __future__ import annotations

import html
import json
from pathlib import Path

import yaml

from .scoring import score_run


def build_report(run_doc: dict, gate: dict | None = None,
                 shrink_cases: list[dict] | None = None,
                 spurious_counts: dict | None = None,
                 model: str = "scripted demo") -> dict:
    scoring = score_run(run_doc)
    return {
        "agent": run_doc["agent"], "seed": run_doc["seed"],
        "runs": run_doc["runs"], "k": run_doc.get("k", 3),
        "suite": run_doc.get("suite", ""),
        "model": model, "cost_usd": 0.0,
        "capability": round(scoring["capability"], 4),
        "brittleness": round(scoring["brittleness"], 4),
        "ci95": scoring["ci95"], "lambda": scoring["lambda"],
        "n_tasks": scoring["n_tasks"],
        "per_task": scoring["per_task"],
        "per_class": {k: round(v, 4) for k, v in scoring["per_class"].items()},
        "gate": gate or {},
        "shrink_cases": shrink_cases or [],
        "spurious_counts": spurious_counts or {},
    }


def render_html(report: dict) -> str:
    esc = html.escape
    cap = report["capability"]
    brit = report["brittleness"]
    # SVG scatter: x = capability 0..1 -> 40..460, y = brittleness 0..1 -> 260..20
    cx, cy = 40 + cap * 420, 260 - brit * 240
    rows = ""
    for tid, t in sorted(report["per_task"].items()):
        drops = " ".join(f"{c}:{d:.2f}" for c, d in sorted(t["drops"].items()))
        rows += (f"<tr><td>{esc(tid)}</td><td>{t['baseline']:.2f}</td>"
                 f"<td>{t['brittleness']:.2f}</td><td>{t['sigma']:.2f}</td>"
                 f"<td>{esc(drops)}</td></tr>\n")
    class_rows = "".join(
        f"<tr><td>{esc(c)}</td><td>{v:.3f}</td></tr>\n"
        for c, v in sorted(report["per_class"].items()))
    cases = ""
    for case in report.get("shrink_cases", []):
        edits = "; ".join(
            f"{e.get('kind')}: {esc(str(e.get('description', e)))}"
            for e in case.get("minimal_edits", []))
        sd = case.get("step_diff", {}) or {}
        cases += (f"<li><b>{esc(case.get('task_id', ''))}</b> — minimal edit(s): "
                  f"{edits or '(none)'}; shrink {case.get('shrink_pct', 0):.0%}; "
                  f"first diverging step #{sd.get('index')}: "
                  f"{esc(str(sd.get('base')))} → {esc(str(sd.get('perturbed')))}</li>\n")
    gate = report.get("gate") or {}
    gate_line = ("n/a — no calibration set run" if not gate else
                 f"precision {gate['precision']:.2f}, recall {gate['recall']:.2f} "
                 f"(TP {gate['tp']}, FP {gate['fp']}, TN {gate['tn']}, FN {gate['fn']}, n={gate['n']})")
    spur = report.get("spurious_counts") or {}
    spur_line = ", ".join(f"{k}: {v}" for k, v in spur.items()) or "none flagged"
    return f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Ablate report — {esc(report['agent'])}</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2em auto;padding:0 1em;color:#222}}
table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #ccc;padding:4px 8px;text-align:left;font-size:14px}}
h1{{font-size:24px}}h2{{font-size:18px;margin-top:1.5em}}.big{{font-size:20px}}
svg{{background:#fafafa;border:1px solid #ddd}}code{{background:#f0f0f0;padding:1px 4px}}
</style></head><body>
<h1>Ablate report — agent <code>{esc(report['agent'])}</code></h1>
<p class="big">Capability (pass rate): <b>{cap:.2%}</b> &nbsp;·&nbsp;
Brittleness Score: <b>{brit:.3f}</b> &nbsp;·&nbsp; 95% CI [{report['ci95'][0]:.3f}, {report['ci95'][1]:.3f}]</p>
<p>{report['n_tasks']} tasks, {report['runs']} runs each, seed {report['seed']}, &lambda;={report['lambda']}.
Model: {esc(report['model'])}. Cost: ${report['cost_usd']:.2f}.</p>
<h2>Capability vs. brittleness</h2>
<svg width="500" height="300" viewBox="0 0 500 300">
<line x1="40" y1="260" x2="460" y2="260" stroke="#999"/><line x1="40" y1="20" x2="40" y2="260" stroke="#999"/>
<text x="240" y="290" font-size="12" text-anchor="middle">capability (pass rate) →</text>
<text x="12" y="140" font-size="12" text-anchor="middle" transform="rotate(-90 12 140)">brittleness →</text>
<line x1="250" y1="20" x2="250" y2="260" stroke="#eee"/><line x1="40" y1="140" x2="460" y2="140" stroke="#eee"/>
<circle cx="{cx:.0f}" cy="{cy:.0f}" r="8" fill="#c0392b"/>
<text x="{cx:.0f}" y="{cy - 14:.0f}" font-size="12" text-anchor="middle">{esc(report['agent'])}</text>
</svg>
<p>Top-right = high capability, high brittleness: the benchmark-overfit quadrant.
Bottom-right = genuinely robust. Left = low capability (brittleness ~0 by construction).</p>
<h2>Per-class mean pass-rate drop</h2>
<table><tr><th>Perturbation class</th><th>Mean drop (baseline − perturbed)</th></tr>
{class_rows}</table>
<h2>Per-task breakdown</h2>
<table><tr><th>Task</th><th>Baseline</th><th>Brittleness</th><th>&sigma;</th><th>Drops by class</th></tr>
{rows}</table>
<h2>Minimal counterexamples (shrinker)</h2>
<ul>{cases or "<li>none recorded</li>"}</ul>
<h2>Validity gate</h2><p>{esc(gate_line)}</p>
<h2>Spurious passes flagged (heuristic)</h2><p>{esc(spur_line)}</p>
<h2>Reproducibility appendix</h2>
<ul><li>Suite: <code>{esc(report['suite'])}</code></li>
<li>Seed: {report['seed']}; runs per variant: {report['runs']}; perturbations per class (k): {report['k']}</li>
<li>Agent: <code>{esc(report['agent'])}</code>; model: {esc(report['model'])}</li>
<li>Cost: ${report['cost_usd']:.2f} (offline, scripted demo agents; no LLM calls)</li>
<li>Formula: B = mean<sub>t</sub>[ max(0, mean<sub>c</sub>(b(t) − p<sub>c</sub>(t)) − &lambda;·&sigma;(t)) ], &lambda;={report['lambda']}, equal class weights, clamped [0,1]. Bootstrap CI: 1000 resamples over tasks, seed 0.</li></ul>
<p><i>Ablate v0.1 — mechanical perturbations only; no LLM judge. A passing agent is
certified robust only against these 24 tasks and 5 perturbation classes.</i></p>
</body></html>"""


def write_report(report: dict, out_dir: str | Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "report.json"
    html_path = out_dir / "report.html"
    json_path.write_text(json.dumps(report, indent=1), encoding="utf-8")
    html_path.write_text(render_html(report), encoding="utf-8")
    return json_path, html_path


def load_report_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def export_regressions(shrink_cases: list[dict], out_dir: str | Path) -> tuple[list[Path], Path]:
    """Write minimized failing cases as YAML tasks + a generated pytest file.

    Each case is a full task (base + minimal edits) that the agent under
    test must pass — a regression test for the brittleness that was found.
    """
    out_dir = Path(out_dir)
    reg_dir = out_dir / "regressions"
    reg_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for case in shrink_cases:
        task = case.get("minimal_task")
        if not task:
            continue
        task = {k: v for k, v in task.items() if not k.startswith("_")}
        path = reg_dir / f"{case.get('task_id', 'case')}.yaml"
        path.write_text(yaml.safe_dump(task, sort_keys=False), encoding="utf-8")
        written.append(path)
    test_path = out_dir / "test_regressions.py"
    test_path.write_text(
        '"""Generated by `agent-ablate run --export-regressions`: minimized\n'
        "counterexamples as regression tests. Set ABLATE_AGENT to the agent\n"
        "under test (default: robust). Each case must pass end-to-end.\n"
        '"""\n\n'
        "import os\nfrom pathlib import Path\n\nimport pytest\n\nfrom agent_ablate.demo_agents import get_demo_agent\n"
        "from agent_ablate.runner import run_once\n"
        "from agent_ablate.spec import load_task\n\n"
        "CASES = sorted((Path(__file__).parent / 'regressions').glob('*.yaml'))\n"
        "AGENT = os.environ.get('ABLATE_AGENT', 'robust')\n\n\n"
        "@pytest.mark.parametrize('path', CASES, ids=[p.stem for p in CASES])\n"
        "def test_regression_case_passes(path):\n"
        "    task = load_task(path)\n"
        "    agent = get_demo_agent(AGENT)\n"
        "    passed, result = run_once(agent, task, run_seed=0)\n"
        "    assert passed, f\"{task['id']}: agent {AGENT} failed its regression case: {result}\"\n",
        encoding="utf-8",
    )
    return written, test_path
