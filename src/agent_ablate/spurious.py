"""Spurious-pass detector — a simple heuristic, labelled as such.

A pass is *spurious* when the agent got the gold answer without doing
the work the task requires. v0.1 flags two cheap, checkable patterns:

* ``verbatim_copy`` — on a task tagged ``requires_derivation: true``,
  the output appears verbatim in the context (file text, values, or
  transcript) and no step mentions deriving anything (compute / add /
  sum / lookup / parse / derive). Copying a stated answer instead of
  deriving it is exactly the failure the demo's fragile-copy agent
  exhibits on calc tasks.
* ``tool_leaked`` — the gold answer appears verbatim in a tool-call
  result and the output equals it, with no derivation step. (Demo
  agents do not leak via tools, so this fires rarely in v0.1; it is
  here for real agents whose tools return gold labels.)

This is a heuristic, not a proof: a flagged pass deserves a human
look, and an unflagged pass is not certified genuine. The report says
so.
"""

from __future__ import annotations

import re

DERIVE_WORDS = ("comput", "add", "sum", "subtract", "multipl", "deriv",
                "lookup", "parse", "calcul", "divid")


def _context_text(task: dict) -> str:
    ctx = task.get("context", {})
    parts: list[str] = []
    for content in (ctx.get("files") or {}).values():
        parts.append(str(content))
    for value in (ctx.get("values") or {}).values():
        parts.append(str(value))
    parts.extend((ctx.get("transcript") or []))
    return "\n".join(parts)


def detect_spurious(task: dict, result: dict) -> list[dict]:
    """Return a list of ``{"flag": ..., "reason": ...}`` (possibly empty)."""
    from .spec import gold_expected
    flags: list[dict] = []
    output = str(result.get("output", "")).strip()
    if not output:
        return flags
    steps = " ".join(str(s) for s in result.get("steps", [])).lower()
    derives = any(w in steps for w in DERIVE_WORDS)
    context = _context_text(task)
    golds = gold_expected(task)
    if task.get("requires_derivation") and output in context and not derives:
        flags.append({
            "flag": "verbatim_copy",
            "reason": f"output {output!r} appears verbatim in context on a "
                      "requires_derivation task, with no derivation step",
        })
    for call in result.get("tool_calls", []) or []:
        tool_result = str(call.get("result", ""))
        for gold in golds:
            if gold and gold in tool_result and output == gold and not derives:
                flags.append({
                    "flag": "tool_leaked",
                    "reason": f"gold {gold!r} appeared in the result of tool "
                              f"{call.get('tool')!r} and was returned verbatim",
                })
                break
    return flags
