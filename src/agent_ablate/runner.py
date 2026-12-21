"""Runner: N seeded runs per task/variant, with a JSON response cache.

Reproducibility contract: same seed + same agent + same suite + same
``runs``/``k`` = byte-identical ``run.json`` (results are recorded as
pass/fail lists, so agent nondeterminism is the only source of drift,
and demo agents are seeded through ``_run_seed``).

Cache key: ``(agent name, agent fingerprint, task/perturbation hash, seed,
runs)``. The fingerprint changes when the agent's code changes, so a
fixed agent is re-run instead of served stale results. A cache hit
skips the agent entirely. ``--no-cache`` disables it.

``workers > 1`` runs tasks in parallel threads. Results are identical to
a serial run: every call's seed comes from the variant hash, not order.

Early stop (``--early-stop``, off by default): a task whose baseline is
0/N is uninformative for brittleness — the agent never passes, so no
perturbation can flip it — so its perturbed pass rates are recorded as
0 without running them. A task that is N/N on the baseline *and* N/N on
every class tried so far (at least 2 classes) is recorded as stable for
the remaining classes. Both cases are marked ``early_stopped: true`` in
the output so the shortcut is visible, never silent.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable

from .perturbations import PerturbedTask, generate_all
from .spec import evaluate_oracle, load_suite


class ProviderError(RuntimeError):
    """The model API failed (rate limit, outage). Not the agent's fault: the
    run stops instead of recording a fake failure in the cache."""


def task_hash(task: dict) -> str:
    """Stable hash of a task dict (perturbations included)."""
    blob = json.dumps(task, sort_keys=True, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def agent_fingerprint(agent_fn: Callable) -> str:
    """Short hash of what the agent is, so editing it invalidates its cache.

    An agent may set a ``fingerprint`` attribute (the LLM agent does: model,
    URL, prompt). Otherwise the source of the agent's module is hashed.
    shortcut: edits in *other* modules the agent imports are not seen; use
    ``--no-cache`` or delete cache.json after changing those.
    """
    fp = getattr(agent_fn, "fingerprint", None)
    if fp is None:
        target = getattr(agent_fn, "fn", agent_fn)  # unwrap CallableAdapter
        try:
            fp = inspect.getsource(inspect.getmodule(target) or target)
        except (OSError, TypeError):  # no source on disk (REPL, builtin)
            fp = getattr(target, "__qualname__", type(target).__qualname__)
    return hashlib.sha256(str(fp).encode("utf-8")).hexdigest()[:12]


def run_once(agent_fn: Callable, task: dict, run_seed: int) -> tuple[bool, dict]:
    """One agent call on a copy of ``task`` with ``_run_seed`` injected."""
    attempt = copy.deepcopy(task)
    attempt["_run_seed"] = run_seed
    try:
        result = agent_fn(attempt, list(task.get("tools", [])))
    except ProviderError:
        raise
    except Exception as exc:  # an agent crash is a failed run, not a crash
        result = {"output": "", "files": {}, "steps": [f"agent error: {exc}"],
                  "tool_calls": [], "error": str(exc)[:300]}
    if not isinstance(result, dict):
        result = {"output": "", "files": {}, "steps": ["bad result"], "tool_calls": []}
    passed, _ = evaluate_oracle(task, result)
    return passed, result


def run_task_variants(agent_fn: Callable, task: dict, runs: int, seed: int,
                      k: int = 3, classes: list[str] | None = None,
                      cache: dict | None = None, agent_name: str = "agent",
                      early_stop: bool = False) -> dict:
    """Baseline + perturbed runs for one task. Returns the task's result block."""
    thash = task_hash(task)
    fingerprint = agent_fingerprint(agent_fn)

    def cached(key: str, compute):
        if cache is not None and key in cache:
            return cache[key]
        value = compute()
        if cache is not None:
            cache[key] = value
        return value

    def run_n(variant_task: dict, variant_hash: str, n: int) -> list[bool]:
        key = f"{agent_name}|{fingerprint}|{variant_hash}|{seed}|{n}"
        return cached(key, lambda: [
            run_once(agent_fn, variant_task,
                     random.Random(f"{seed}:{variant_hash}:{i}").randrange(2**31))[0]
            for i in range(n)
        ])

    baseline = run_n(task, thash, runs)
    block: dict = {
        "task_id": task["id"], "family": task["family"],
        "baseline": baseline, "classes": {}, "early_stopped": False,
    }
    if early_stop and all(not p for p in baseline):
        for cls in (classes or ["lexical_rename", "reorder_steps", "distractor_doc",
                                "tool_shuffle", "benign_error"]):
            block["classes"][cls] = [[False] * runs for _ in range(k)]
        block["early_stopped"] = True
        return block

    variants = generate_all(task, seed, k=k, classes=classes)
    stable_classes = 0
    for cls, pert_list in variants.items():
        if early_stop and all(baseline) and stable_classes >= 2:
            block["classes"][cls] = [[True] * runs for _ in range(len(pert_list))]
            block["early_stopped"] = True
            continue
        outcomes = []
        for pert in pert_list:
            outcomes.append(run_n(pert.task, task_hash(pert.task), runs))
        block["classes"][cls] = outcomes
        if all(all(o) for o in outcomes):
            stable_classes += 1
    return block


def run_suite(agent_fn: Callable, suite_dir: str | Path, runs: int = 3,
              seed: int = 42, k: int = 3, classes: list[str] | None = None,
              cache_path: str | Path | None = None, agent_name: str = "agent",
              early_stop: bool = False, workers: int = 1) -> dict:
    """Run a whole suite directory. Returns the run document.

    ``workers`` > 1 runs that many tasks at once (threads), for agents that
    wait on a network API. Output is the same as a serial run."""
    tasks = load_suite(suite_dir)
    cache: dict = {}
    if cache_path and Path(cache_path).exists():
        cache = json.loads(Path(cache_path).read_text(encoding="utf-8"))
    results = {}

    def one(task: dict) -> dict:
        return run_task_variants(
            agent_fn, task, runs, seed, k=k, classes=classes,
            cache=cache, agent_name=agent_name, early_stop=early_stop)

    try:
        if workers <= 1:
            for task in tasks:
                results[task["id"]] = one(task)
        else:
            pool = ThreadPoolExecutor(max_workers=workers)
            try:
                futures = {task["id"]: pool.submit(one, task) for task in tasks}
                for tid, future in futures.items():  # suite order, not finish order
                    results[tid] = future.result()
            finally:  # on a provider error or Ctrl+C, don't start queued tasks
                pool.shutdown(wait=True, cancel_futures=True)
    finally:  # keep finished work even if the provider gives out mid-suite
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            snapshot = dict(cache)  # threads may still be adding keys
            Path(cache_path).write_text(json.dumps(snapshot, indent=1), encoding="utf-8")
    return {
        "agent": agent_name, "seed": seed, "runs": runs, "k": k,
        "suite": str(suite_dir), "tasks": results,
    }
