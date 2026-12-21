"""Agent adapters: how a stranger's agent plugs into Ablate.

The agent interface is one callable::

    agent(task: dict, tools: list[str]) -> dict
    # returns {"output": str, "files": {path: content},
    #          "steps": [str, ...], "tool_calls": [{tool, args, result}]}

* :class:`CallableAdapter` — wrap any Python function (the 10-line route).
* :class:`ShellAdapter` — shell out to any command that reads a task JSON
  on stdin and prints a result JSON on stdout (the PRD's generic route).
* :class:`LangGraphAdapter` — thin wrapper around a LangGraph-style
  runnable. LangGraph is an *optional* dependency: if it is not
  installed the adapter raises a clear ImportError with the install
  hint instead of failing obscurely. No LangGraph code ships here and
  the package does not depend on it.

The OpenAI Agents SDK has no adapter in v0.1 on purpose: wrapping an
SDK agent in a 10-line callable (see ``examples/wrap_your_agent.py``)
is the honest route, and a fake SDK adapter would be worse than none.
"""

from __future__ import annotations

import json
import subprocess
from typing import Any, Callable

AgentFn = Callable[[dict, list], dict]


class CallableAdapter:
    """Wrap any ``fn(task, tools) -> result`` callable."""

    def __init__(self, fn: AgentFn, name: str | None = None):
        self.fn = fn
        self.name = name or getattr(fn, "__name__", "callable-agent")

    def __call__(self, task: dict, tools: list) -> dict:
        return self.fn(task, tools)


class ShellAdapter:
    """Run an agent as a subprocess: task JSON on stdin, result JSON on stdout.

    The child must print exactly one JSON object with at least ``output``.
    ``timeout`` kills a hung agent; a timeout counts as a failed run, and
    the stderr (truncated) is kept on the result for debugging.
    """

    def __init__(self, command: list[str] | str, name: str | None = None,
                 timeout: int = 120):
        self.command = command
        self.name = name or "shell-agent"
        self.timeout = timeout

    def __call__(self, task: dict, tools: list) -> dict:
        payload = json.dumps({"task": task, "tools": tools})
        try:
            proc = subprocess.run(
                self.command, input=payload, capture_output=True, text=True,
                timeout=self.timeout, shell=isinstance(self.command, str),
            )
        except subprocess.TimeoutExpired:
            return {"output": "", "files": {}, "steps": ["timeout"],
                    "tool_calls": [], "error": f"timeout after {self.timeout}s"}
        if proc.returncode != 0:
            return {"output": "", "files": {}, "steps": ["shell error"],
                    "tool_calls": [],
                    "error": (proc.stderr or f"exit {proc.returncode}")[:500]}
        try:
            result = json.loads(proc.stdout.strip().splitlines()[-1])
        except (json.JSONDecodeError, IndexError):
            return {"output": "", "files": {}, "steps": ["bad json"],
                    "tool_calls": [], "error": f"unparseable stdout: {proc.stdout[:200]!r}"}
        if not isinstance(result, dict) or "output" not in result:
            return {"output": "", "files": {}, "steps": ["bad result"],
                    "tool_calls": [], "error": "result JSON lacks 'output'"}
        result.setdefault("files", {})
        result.setdefault("steps", [])
        result.setdefault("tool_calls", [])
        return result


class LangGraphAdapter:
    """Wrap a LangGraph-style runnable (``.invoke(state) -> state``).

    The runnable receives ``{"task": task, "tools": tools}`` and must
    return a state dict containing ``output`` (and optionally ``files``,
    ``steps``, ``tool_calls``). This adapter does NOT import langgraph;
    pass any object with an ``invoke`` method. If you want the real
    LangGraph package, install it — ``pip install langgraph`` — and pass
    your compiled graph; the adapter itself stays dependency-free.
    """

    def __init__(self, runnable: Any, name: str | None = None):
        if not hasattr(runnable, "invoke"):
            raise TypeError(
                "LangGraphAdapter needs an object with .invoke(state). "
                "Pass a compiled LangGraph graph (pip install langgraph) "
                "or any runnable with that method."
            )
        self.runnable = runnable
        self.name = name or "langgraph-agent"

    def __call__(self, task: dict, tools: list) -> dict:
        try:
            state = self.runnable.invoke({"task": task, "tools": tools})
        except ImportError as exc:
            raise ImportError(
                "langgraph is not installed. Install it with "
                "`pip install langgraph` (or `uv pip install langgraph`) "
                "and pass your compiled graph to LangGraphAdapter."
            ) from exc
        if not isinstance(state, dict) or "output" not in state:
            raise ValueError("LangGraph runnable must return a state dict with 'output'")
        state.setdefault("files", {})
        state.setdefault("steps", [])
        state.setdefault("tool_calls", [])
        return state
