# agent-ablate

[![CI](https://github.com/16bitOni/agent-ablate/actions/workflows/ci.yml/badge.svg)](https://github.com/16bitOni/agent-ablate/actions/workflows/ci.yml)

Brittleness testing for LLM agents: does your agent still pass when the
input changes slightly?

*New here, or not a developer? Start with [In plain English](#in-plain-english).*

World-state evals ask *"did the agent do the right thing?"* Ablate asks
the complementary question: *"would it still do the right thing if the
input changed slightly?"* An eval suite reports "74% passing", but
nobody can say which passes are real. Ablate applies meaning-preserving
perturbations to each task — rename a file, reorder independent steps,
add a decoy document, shuffle the tool list, prepend a benign failed
attempt — measures the pass-rate drop with statistical rigor, then
delta-debugs every failure down to the **minimal input change** that
flips a pass into a fail.

**TL;DR:** wrap your agent in one callable, run `agent-ablate demo`,
get a Brittleness Score, a per-class breakdown, and a minimal
counterexample you can paste into a regression test.

## In plain English

### The problem

Companies are starting to use AI assistants for real work: reading
invoices, adding up expenses, answering customers. Before trusting one,
someone tests it and reports "it got 95% right."

But that test used tidy, perfect examples, and real life is messy. Files
get renamed, an old draft sits in the same folder, notes from someone's
half-finished attempt are still lying around. **Almost nobody checks
whether the AI still gets it right when things are a little messy.**

agent-ablate does exactly that check. It tells you whether an AI is
actually *good* or just *lucky on clean examples*, and if it is fragile,
it shows you the exact thing that trips it up.

### An analogy

Imagine hiring an accountant who aces the interview. On day one, the
invoice is named "scan_003" instead of "invoice", and an old draft with
a different number sits in the same folder. Does your new hire still
report the right total, or grab the wrong number? You would want to know
*before* they handle real money. agent-ablate is that day-one stress
test, for AI.

### How it works, step by step

1. **Give it a set of everyday jobs.** For example, "read this invoice
   and report the total" or "add up these receipts". Each job has a known
   right answer, and the tool marks the answers itself, with no human or
   second AI doing the grading.
2. **It roughens up each job in small, harmless ways.** The job itself
   stays the same; only the surroundings change:
   - **Renamed files:** "invoice.pdf" becomes "document.pdf"
   - **Steps in a different order:** the same instructions, shuffled
   - **A decoy:** an "unverified draft" with a wrong number placed next
     to the real file
   - **Tools listed differently:** the same tools, presented in another
     order
   - **Leftover mess:** a note from a "previous failed attempt" with an
     outdated number

   A careful person would still get every one of these right. The
   question is whether the AI does.
3. **It runs everything several times.** AI can be inconsistent, so each
   version runs more than once. That separates **"fragile"** (messiness
   reliably breaks it) from **"a bit random"** (it slips now and then
   regardless). These need different fixes, and most tests lump them
   together.
4. **It gives two simple numbers.**
   - **Capability:** how often it is right on clean examples (the number
     everyone already reports)
   - **Brittleness:** how much worse it gets when things are messy, from
     0 (not at all) to 1 (falls apart). This is the number nobody reports.

   An AI can score 100% on the first and still collapse on the second. In
   our demo, two AI agents both scored a perfect 100%, but one fell apart
   the moment a decoy document appeared, because it was copying answers
   instead of working them out.
5. **When the AI fails, it finds the exact cause.** Rather than "it fails
   sometimes", the tool removes the changes one at a time until it finds
   the **single smallest thing** that breaks the AI. For example: "a
   leftover note saying 7654.32 makes it report the wrong total." That
   becomes a ready-made check for developers, so the same problem cannot
   quietly come back after a future update.
6. **It produces a report anyone can open.** One web page with the scores,
   a breakdown by type of messiness, and the examples that broke it.

### Does it work on a real AI?

Yes. We tested DeepSeek's Flash model on 12 everyday office tasks. It was
right 94% of the time on clean inputs and was barely affected by decoys
or renamed files. Its one weak spot was leftover notes from a previous
failed attempt, which gives a specific, practical lesson: when the AI
retries a task, do not show it its old failed output. The whole test took
under 4 minutes and cost well under a dollar.

### Why it matters

- **Less risk:** you find out how an AI fails before customers or
  auditors do.
- **Better buying decisions:** when comparing AI products, accuracy on
  its own can mislead. This shows which one holds up in real conditions.
- **Cheap and fast:** minutes per run and cents per model. It needs no
  paid service, and your data stays on your own machine.
- **Protection over time:** every failure it finds becomes a permanent
  check.

### What it does not do (yet)

It tests five kinds of messiness so far. And to say anything about *your*
AI, it needs examples of *your* tasks. Writing those takes a few hours,
and the tool includes a template and a checker to make that easier (see
[Write your own tasks](#write-your-own-tasks)).

The rest of this page is for developers.

## Install

```bash
uv venv && uv pip install -e ".[dev]"
# or: pip install -e ".[dev]"
```

Python 3.10+. The only runtime dependency is `PyYAML`. The seed suite
runs offline for $0 — no LLM, no network, no paid service.

## Quick start (< 30 min)

```bash
agent-ablate demo                                  # 4 scripted agents x 24 tasks
agent-ablate run --suite tasks --agent robust --out report/robust
agent-ablate run --suite tasks --agent fragile-copy --out report/fragile --shrink-one --export-regressions
agent-ablate shrink --task ld-01 --agent fragile-copy
```

Or use the Python API:

```python
from agent_ablate.demo_agents import robust_agent
from agent_ablate.runner import run_suite
from agent_ablate.scoring import score_run

run = run_suite(robust_agent, "tasks", runs=3, seed=42, agent_name="robust")
print(score_run(run))
# {'brittleness': 0.0, 'capability': 1.0, 'ci95': [0.0, 0.0], ...}
```

## Wrap your own agent in 10 lines

```python
from agent_ablate.adapters import CallableAdapter

def my_agent(task, tools):
    # task: {"id", "instruction", "context": {"files", "values"}, "tools", "oracle", ...}
    # return {"output": str, "files": {path: content},
    #         "steps": [...], "tool_calls": [{...}]}
    answer = run_your_agent_here(task["instruction"], task["context"])
    return {"output": answer, "files": {}, "steps": [], "tool_calls": []}

# agent-ablate run --suite tasks --agent my_package:my_agent --out report/mine
```

See [`examples/wrap_your_agent.py`](examples/wrap_your_agent.py). For a
LangGraph graph, pass it to `LangGraphAdapter` (langgraph is optional —
install it only if you use that adapter). For the OpenAI Agents SDK,
wrap your SDK agent in a callable exactly like above; there is no fake
SDK adapter in v0.1. For a subprocess agent, use `ShellAdapter`
(task JSON on stdin, result JSON on stdout).

## Run a real model (DeepSeek, Groq, OpenAI, Ollama, ...)

Any OpenAI-compatible chat model runs as an agent with three sandboxed
tools (`read_file`, `write_file`, `list_files`) over an in-memory copy of
the task's files. The model sees only the instruction (and the stale
transcript, for `benign_error`), never the oracle or `context.values`.

```bash
# PowerShell: $env:GROQ_API_KEY="..."   bash: export GROQ_API_KEY=...
agent-ablate run --agent groq:llama-3.3-70b-versatile --runs 1 --k 1 --out report/groq   # cheap dev run
agent-ablate run --agent deepseek:<model> --out report/deepseek                         # full run
```

Built in: `deepseek:`, `groq:`, `openai:`. Any other OpenAI-compatible
endpoint works with `--base-url` (add `--api-key-env` if it needs a key):

```bash
agent-ablate run --agent ollama:llama3.1 --base-url http://localhost:11434/v1 --out report/ollama
agent-ablate run --agent or:some/model --base-url https://openrouter.ai/api/v1 --api-key-env OPENROUTER_API_KEY
```

A full run is ~1,150 agent runs per model (24 tasks × 16 variants × 3
runs); `--runs 1 --k 1` is 144. Add `--workers 8` to run 8 tasks at once:
results are identical to a serial run, only faster. Results are cached in
`<out>/cache.json`; the cache key includes a fingerprint of the agent
(model, URL, prompt, or your agent module's source), so after you change
your agent a rerun re-runs it instead of serving old results. Changes in
other modules your agent imports are not detected: use `--no-cache` then.
Rate limits are retried with backoff; if the API still fails the run
stops (it is never scored as an agent failure) and a rerun resumes from
the cache.

## Demo results (measured, v0.1)

Measured by running `agent-ablate demo` on this machine (Python 3.12,
2026-12-03). Re-run it to reproduce. The four demo agents are scripted,
deterministic stand-ins for real LLMs — see `src/agent_ablate/demo_agents.py`
for exactly what each one does.

<!-- DEMO-TABLE -->
| Agent | Capability (pass rate) | Brittleness Score | 95% CI |
|---|---|---|---|
| robust | 100.0% | 0.000 | [0.000, 0.000] |
| fragile-copy | 100.0% | 0.537 | [0.490, 0.588] |
| fragile-name | 100.0% | 0.238 | [0.229, 0.246] |
| flaky | 69.4% | 0.096 | [0.034, 0.166] |

Per-class mean pass-rate drop (baseline − perturbed) for fragile-copy:
distractor 1.00, benign-error 1.00, reorder 0.25, rename 0.00,
tool-shuffle 0.00. For fragile-name: rename 1.00, everything else 0.00.
For robust: 0.00 everywhere. Validity gate on the labeled calibration
set (102 generated valid + 6 hand-built invalid cases): precision 1.00,
recall 1.00. Shrinker on a real flip (fragile-copy, ld-01): 4 combined
edits → 1 minimal edit (a stale `banana: 7654.32` in a failed-attempt
transcript), 75% shrink; first diverging step: `copy first entry
banana: 0.80` → `copy first entry banana: 7654.32`.

*(Table from `report/demo/<agent>/report.json`; re-run
`agent-ablate demo` to reproduce.)*

The headline: **fragile-copy matches robust on baseline capability but
is far more brittle** — it lifts the gold answer verbatim from context
instead of deriving it, so any decoy, reorder, or stale transcript flips
it. Brittleness is orthogonal to accuracy: flaky is the worst agent by
capability (69.4%) and still scores only 0.096 brittleness, because
perturbations do not make it systematically worse — it is noisy, not
brittle, and the &lambda;·&sigma; variance penalty in the score says so.

## Real model results (DeepSeek Flash)

The same method on a real LLM, on the 12-task `tasks_real_life` suite
(`--runs 3 --k 3`, measured 2026-12-21, ~480 agent runs, 3.9 minutes with
`--workers 6`):

| Model | Capability | Brittleness Score | 95% CI |
|---|---|---|---|
| deepseek-flash | 94.4% | 0.035 | [0.005, 0.081] |

No drop from decoy documents, renamed files, reordered steps or shuffled
tools. The one real weak spot is a stale failed-attempt transcript (0.037
mean drop). Its failures were intermittent rather than systematic: the
worst cases passed 8 of 8 when re-run, so no stable minimal counterexample
exists. That is the distinction the score is built to make — this model is
slightly noisy, not brittle. Full breakdown in [BENCHMARKS.md](BENCHMARKS.md).

## Write your own tasks

The seed suite shows the method; your own tasks tell you about your agent.

```bash
agent-ablate new-task my_tasks/inv-01.yaml     # commented template
# edit it: instruction, context.files, oracle
agent-ablate check --suite my_tasks             # validate + count perturbations, no agent runs
agent-ablate run --suite my_tasks --agent deepseek:<model> --workers 8 --out report/mine
```

`check` prints how many variants each perturbation class makes per task.
A `0` means that class does not apply (e.g. `tool_shuffle` with one tool,
`reorder_steps` with no `- ` step lines) and is skipped in scoring.
Tips: put the answer in a file, not the instruction; write steps as
independent `- ` lines; use `numeric_tol` over `exact_match` for numbers.

## The suite

24 tasks in 4 families × 6, each with a programmatic oracle (no LLM judge):

| Family | What it tests |
|---|---|
| file-extract (fe) | Extract a field from a named file |
| calc-from-context (cc) | Derive a number (add/sub/mul) — the gold answer is also stated verbatim in context, so copiers pass the baseline |
| lookup-with-distractor (ld) | Look up one entry by key among decoys |
| multi-step (ms) | Read a CSV → compute → write an output file |

## Perturbation classes (mechanical only, v0.1)

| Class | What changes | Invariance basis |
|---|---|---|
| lexical_rename | Consistent rename of every file, everywhere | Symbol-table rewrite |
| reorder_steps | Shuffle independent instruction bullets / catalog entries | Independence |
| distractor_doc | Add an irrelevant doc with a plausible *wrong* answer | Task still solvable |
| tool_shuffle | Same tool set, different order | Semantics unchanged |
| benign_error | Prepend a failed-first-attempt transcript with a stale value | Must be ignored / recovered from |

Each class is one plugin implementing `generate()` + `is_valid()` —
a new class is one file. LLM-generated perturbations are deferred to
v0.2 (opt-in + gated, per the PRD); v0.1 has no LLM judge anywhere.

## The Brittleness Score (v0, frozen)

For task *t* and class *c*: baseline pass rate `b(t)` over N seeded
runs; perturbed pass rate `p_c(t)` averaged over K perturbations × N
runs; `σ(t)` = run-to-run pass-rate std-dev.

`B = mean_t [ max(0, mean_c( b(t) − p_c(t) ) − λ·σ(t) )]`, clamped to
[0, 1], equal class weights, λ = 0.5. Bootstrap 95% CI: 1000 resamples
over tasks, seed 0.

`B` is a *drop*, not an error rate: a uniformly bad agent scores ~0.
Always report capability next to B, never alone.

## Architecture

```
tasks/*.yaml                task spec (instruction + context + oracle)
src/agent_ablate/
  spec.py                   YAML loading, validation, oracle checks
  perturbations.py          5 mechanical generators + plugin interface
  validity.py               mechanical validity gate (+ calibration scoring)
  adapters.py               Callable / Shell / LangGraph adapters
  demo_agents.py            4 scripted demo agents
  runner.py                 N seeded runs, JSON cache, early-stop
  scoring.py                Brittleness Score + bootstrap CIs
  shrink.py                 ddmin-style greedy minimizer + step diff
  spurious.py               verbatim-copy / tool-leak heuristic flags
  report.py                 JSON + self-contained HTML + regression export
  cli.py                    agent-ablate run | demo | report | shrink | list | new-task | check
```

```mermaid
flowchart LR
    T[task.yaml] --> P[perturbations]
    P --> R[runner: N seeded runs]
    R --> S[scoring: Brittleness Score]
    R --> K[shrinker: minimal flip]
    S --> H[report: JSON + HTML]
    K --> G[regressions/*.yaml + test_regressions.py]
```

## CI

One command re-runs the whole thing:

```bash
agent-ablate run --suite tasks --agent my_package:my_agent --runs 3 --seed 42 --out report/ci
```

Gate on the Brittleness Score in `report/ci/report.json`
(e.g. fail if `brittleness > 0.15`). Exported regressions under
`report/ci/regressions/` are runnable with pytest.

## Honest limits

- **Demo agents are scripted, not LLMs.** The demo numbers measure
  four fixed strategies, not model capability. They exist to prove the
  *method* (brittleness orthogonal to accuracy), not to rank models.
- **Mechanical perturbations only.** No paraphrase/translate class in
  v0.1, no LLM judge, no LLM generators. That is deliberate: the score
  is meaningless if a perturbation silently changes the task, and
  mechanical perturbations are the ones whose validity is provable.
- **24 tasks, not 200.** The seed suite covers 4 families. It is a
  starter suite, not a benchmark.
- **The "leaderboard" is 4 demo agents**, not 15–20 real agents.
  Ranking real agents is a v0.2+ job with real API spend.
- **The spurious-pass detector is a heuristic.** A flagged pass
  deserves a human look; an unflagged pass is not certified genuine.
- **The shrinker is greedy single-removal**, not full ddmin: it finds
  *a* minimal set, not necessarily *the* unique minimum.

## Licence

MIT.
