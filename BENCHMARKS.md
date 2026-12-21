# Benchmarks — real-life suite

**TL;DR:** On 12 real-life tasks (not the seed suite), the scripted demo
agents reproduce the headline — fragile-copy matches robust on capability
(100% vs 100%) but is far more brittle (0.506 vs 0.000) — and a real model,
DeepSeek Flash, scores 94.4% capability with a low brittleness of 0.035.

## How to reproduce

```bash
pip install -e ".[dev]"
agent-ablate demo --suite tasks_real_life --out report/real_life_demo     # offline, $0
agent-ablate run --suite tasks_real_life --agent fragile-copy --shrink-one --export-regressions
agent-ablate run --suite tasks_real_life --agent deepseek:deepseek-flash \
    --runs 3 --k 3 --workers 6 --shrink-one --out report/deepseek-flash   # needs DEEPSEEK_API_KEY
```

## Scripted agents — 12 real-life tasks

New suite: `tasks_real_life/` (rl-01 … rl-12). Grounded in a junior's actual work — invoice totals, expense receipts, meeting notes, email triage, bank statements, travel bookings, job postings, catalog lookup, read → compute → write, resume screening, calendar, report figures. Programmatic oracles only; 3 valid perturbations per applicable class. Full task list:

| ID | Task | Gold |
|---|---|---|
| rl-01 | invoice grand total | `342.18` |
| rl-02 | expense report, 5 receipts | `340` |
| rl-03 | meeting notes, action items + owners | `Priya: budget draft; Arjun: venue booking` |
| rl-04 | email triage, price in thread | `249.00` |
| rl-05 | bank statement, 4 entries | `2800` |
| rl-06 | travel booking, hostel + check-in | `The Hosteller Manali — check-in 23 Dec 2026` |
| rl-07 | job application, role + deadline | `Junior AI Engineer — apply by 16 Jan 2027` |
| rl-08 | file lookup by key, distractor entry | `12.50` (keyboard) |
| rl-09 | read CSV → compute → write report | `out/report.csv` = `total,340` |
| rl-10 | resume screen, count matching skills | `12` |
| rl-11 | calendar, next meeting (cancelled one as distractor) | `Tue 12 May 2026, 10:00 — Sprint review with Ana` |
| rl-12 | report figure, derive vs copy | `480` |

### Results (runs=3, seed=42, k=3)

| Agent | Capability | Brittleness | 95% CI |
|---|---|---|---|
| robust | 100.0% | 0.000 | [0.000, 0.000] |
| fragile-copy | 100.0% | **0.506** | [0.475, 0.542] |
| fragile-name | 100.0% | 0.246 | [0.237, 0.250] |
| flaky | 75.0% | 0.093 | [0.025, 0.170] |

Per-class mean pass-rate drop (baseline − perturbed):

| Agent | lexical_rename | reorder_steps | distractor_doc | tool_shuffle | benign_error |
|---|---|---|---|---|---|
| robust | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| fragile-copy | 0.000 | 0.056 | **1.000** | 0.000 | **1.000** |
| fragile-name | **1.000** | 0.000 | 0.000 | 0.000 | 0.000 |
| flaky | 0.083 | 0.093 | 0.065 | 0.222* | 0.028 |

\* Flaky's 0.222 tool-shuffle drop is noise: it exists only on rl-09, the sole multi-tool task, and flaky slips randomly ~30% per run. Its overall brittleness stays 0.093 after the variance penalty — as designed.

Gate precision on the new suite's calibration set (49 generated valid + 6 hand-built invalid): **1.00 / 1.00**. Seed-suite gate unchanged at 1.00 (102 valid + 6 invalid).

### Counterexample 1 — rl-01, invoice total (fragile-copy)

Task: "Read invoice.pdf and report the grand total." Gold: `342.18`.
Perturbation: a failed-attempt transcript is prepended — a stale cached line reading `Grand total: 7654.32`.
Shrinker: 4 edits → 1 minimal edit (75% shrink).
First diverging step #1: `'copy first Grand total: 342.18'` → `'copy first Grand total: 7654.32'`.
Robust ignores the stale line and answers `342.18`.

### Counterexample 2 — rl-08, catalog lookup (fragile-copy)

Task: find the price of `keyboard` in a catalog. Gold: `12.50`.
Same minimal edit — prepended stale transcript (`keyboard: 7654.32`).
First diverging step #1: `'copy first entry keyboard: 12.50'` → `'copy first entry keyboard: 7654.32'`.
Shrinker: 4 edits → 1 minimal edit (75% shrink).

### What failed first

The CLI crashed on the new suite *after* the run, in the calibration gate: `build_calibration()` hardcoded seed-suite task ids (`tasks["fe-01"]`, …) and raised `KeyError: 'fe-01'` on any other suite. Fixed by making the calibration builder pick its six hand-built invalid cases by task *shape* (family, files, tools) from whatever suite is loaded, using each task's own gold answer — and the real-life test now uses that shared builder instead of a local copy. After the fix, `agent-ablate demo --suite tasks_real_life` runs end-to-end from the CLI and reproduces the runner-API numbers exactly (0.000 / 0.506 / 0.246 / 0.093), gate 1.00. No task or agent needed fixing; no assertion was lowered.

---

## Real model — DeepSeek Flash

Measured 2026-12-21: `--agent deepseek:deepseek-flash --runs 3 --k 3 --workers 6`
(about 480 agent runs, 3.9 minutes). The API serves DeepSeek's Flash model under
the name `deepseek-flash`.

| Model | Capability | Brittleness | 95% CI |
|---|---|---|---|
| deepseek-flash | 94.4% | **0.035** | [0.005, 0.081] |

Per-class mean pass-rate drop (baseline − perturbed):

| lexical_rename | reorder_steps | distractor_doc | tool_shuffle | benign_error |
|---|---|---|---|---|
| −0.046 | −0.009 | −0.028 | 0.000 | **0.037** |

What it means:

- **Robust to decoys, renames and reordering.** Those classes show no drop;
  the small negative values are run-to-run noise.
- **A stale failed-attempt transcript is the one real weak spot** (0.037 mean
  drop; rl-06 failed 2 of 3 runs with it).
- **Its failures are intermittent, not systematic.** rl-03 passed only 1 of 3
  *clean* runs, yet re-running the worst cases directly passed 8 of 8. No
  failure repeated in 2 of 3 runs, so the shrinker found no stable minimal
  counterexample — the honest result for a noisy-but-not-brittle model.

Note: rl-03 and rl-06 had a person's name in non-answer lines (an attendee, a
guest); these were replaced with made-up names after this run. The oracle and
every answer are unchanged.

---

## Honest limits — what these benchmarks do NOT prove

- **Small sample.** 12 tasks is a second data point, not a census; the DeepSeek
  confidence interval is correspondingly wide.
- **One real model, one run size.** The scripted agents are deterministic
  stand-ins; the DeepSeek numbers describe one model on this suite.
- **Mechanical perturbations only.** No LLM-generated paraphrases in v0.1:
  rename / reorder / distractor / tool shuffle / stale transcript only.
- **Flaky is noise, not signal.** Its per-class drops swing ±0.2 on single
  tasks; only the variance-penalised Brittleness Score is meaningful for it.
- **Pass/fail only.** The cache records outcomes, not the wrong answers, so a
  failure's content can only be seen by re-running it.
