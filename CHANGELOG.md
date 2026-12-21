# Changelog

## Unreleased

- Cache key now includes an agent fingerprint (model + URL + prompt for
  LLM agents, module source otherwise): an edited agent is re-run instead
  of served stale results. Old cache entries are simply not reused.
- `--workers N` runs N tasks in parallel; results identical to serial.
- `--base-url` / `--api-key-env` for any OpenAI-compatible endpoint
  (Ollama, OpenRouter, ...); `openai:` provider built in.
- `agent-ablate new-task` (commented template) and `agent-ablate check`
  (validate a suite and count perturbations without running an agent).
- CLI errors (bad suite, missing task file, bad agent module, API outage)
  print one line and exit 2 instead of a traceback; Ctrl+C exits 130.
- Real LLM agents: `--agent groq:<model>` / `deepseek:<model>` runs any
  OpenAI-compatible chat model with sandboxed file tools (stdlib only,
  no new dependency). Answers and oracle are never sent to the model.
- `ProviderError`: an API outage stops the run instead of being scored
  as an agent failure; the cache is saved so a rerun resumes.

## 0.1.0 — 2026-12-03

Initial release.

- Task spec (YAML) with programmatic oracles: `exact_match`,
  `numeric_tol`, `contains`, `file_equals`, `csv_equals`. 24 seed tasks
  in 4 families (file-extract, calc-from-context,
  lookup-with-distractor, multi-step).
- Agent interface: one callable `agent(task, tools) -> result`.
  Adapters: `CallableAdapter`, `ShellAdapter` (subprocess JSON),
  `LangGraphAdapter` (optional dep, honest ImportError when missing).
  OpenAI Agents SDK route documented as "wrap it in a callable".
- 5 mechanical perturbation classes, each a plugin with `generate()` +
  `is_valid()`: `lexical_rename`, `reorder_steps`, `distractor_doc`,
  `tool_shuffle`, `benign_error`. Deterministic given seed, >=3
  variants per task. No LLM generators in v0.1.
- Mechanical validity gate with published precision/recall on a
  labeled calibration set.
- Runner: N seeded runs, JSON response cache, early-stop flag,
  reproducible run documents.
- Brittleness Score (PRD §9 v0 formula, frozen): `lambda=0.5`, equal
  class weights, bootstrap 95% CIs.
- Shrinker: greedy ddmin-style minimization + trajectory step diff.
- Spurious-pass detector (labelled heuristic): verbatim-copy and
  tool-leak flags.
- Report: JSON + single self-contained HTML (inline CSS, SVG scatter,
  no JS/CDN); regression export (`regressions/*.yaml` +
  generated `test_regressions.py`).
- CLI: `agent-ablate run | demo | report | shrink | list`
  (plus `ablate` alias).
- 4 scripted demo agents showing brittleness orthogonal to accuracy.

### Cut vs. the PRD (deliberately, for a shippable v0.1)

- No research paper, no 15–20-agent public leaderboard (4 demo agents).
- No 200-task suite (24 seed tasks).
- No LLM perturbation generators and no LLM judge (mechanical only).
- No spurious-pass detector beyond a labelled heuristic.
- No hosted anything; offline, $0.
