"""Real LLM agent over any OpenAI-compatible chat API (Groq, DeepSeek, ...).

    agent-ablate run --agent groq:llama-3.3-70b-versatile --runs 1 --k 1
    agent-ablate run --agent ollama:llama3.1 --base-url http://localhost:11434/v1

The model sees only the instruction (plus any ``context.transcript``, which
is how the ``benign_error`` perturbation reaches it) and three tools over a
private in-memory copy of ``context.files``. It never sees ``oracle``,
``context.values`` or anything else that would leak the answer. Tool schemas
are sent in ``task["tools"]`` order so ``tool_shuffle`` actually reaches the
model. Stdlib only: no SDK dependency.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Callable

from .runner import ProviderError

PROVIDERS = {
    "groq": ("https://api.groq.com/openai/v1", "GROQ_API_KEY"),
    "deepseek": ("https://api.deepseek.com", "DEEPSEEK_API_KEY"),
    "openai": ("https://api.openai.com/v1", "OPENAI_API_KEY"),
}

SYSTEM_PROMPT = (
    "You are an agent working on files through tools. Use the tools to do the task. "
    "When you are done, reply with only the final answer, with no extra words."
)

_TOOL_SCHEMAS = {
    "read_file": ("Read a file and return its content.",
                  {"path": {"type": "string"}}, ["path"]),
    "write_file": ("Write content to a file, replacing it.",
                   {"path": {"type": "string"}, "content": {"type": "string"}},
                   ["path", "content"]),
    "list_files": ("List all file paths.", {}, []),
}


def _schema(name: str) -> dict:
    desc, props, required = _TOOL_SCHEMAS[name]
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props, "required": required}}}


def _run_tool(name: str, args: dict, files: dict, written: dict, offered: set) -> str:
    if name not in offered:
        return f"ERROR: unknown tool {name!r}"
    if name == "list_files":
        return "\n".join(files) or "(no files)"
    path = args.get("path")
    if name == "read_file":
        return files[path] if path in files else f"ERROR: no such file {path!r}"
    files[path] = written[path] = str(args.get("content", ""))
    return f"wrote {path}"


def make_llm_agent(model: str, base_url: str, api_key_env: str | None,
                   max_retries: int = 6, backoff: float = 2.0,
                   timeout: float = 120) -> Callable[[dict, list], dict]:
    """Build an ``agent(task, tools)`` backed by ``{base_url}/chat/completions``.

    ``api_key_env=None`` sends no key (a local server such as Ollama)."""
    api_key = os.environ.get(api_key_env) if api_key_env else None
    if api_key_env and not api_key:
        raise RuntimeError(f"set {api_key_env} to use {base_url}")
    url = base_url.rstrip("/") + "/chat/completions"

    def post(body: dict) -> dict:
        data = json.dumps(body).encode("utf-8")
        for attempt in range(max_retries + 1):
            headers = {"Content-Type": "application/json"}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
            req = urllib.request.Request(url, data=data, headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    return json.loads(resp.read())
            except urllib.error.HTTPError as exc:
                retryable = exc.code == 429 or exc.code >= 500
                if not retryable or attempt == max_retries:
                    raise ProviderError(f"HTTP {exc.code}: {exc.read()[:300]!r}") from exc
                wait = float(exc.headers.get("Retry-After") or backoff * 2 ** attempt)
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt == max_retries:
                    raise ProviderError(f"request failed: {exc}") from exc
                wait = backoff * 2 ** attempt
            time.sleep(min(wait, 60))
        raise AssertionError("unreachable")

    def agent(task: dict, tools: list) -> dict:
        files = dict(task["context"].get("files", {}))
        written: dict = {}
        names = [t for t in tools if t in _TOOL_SCHEMAS and t != "list_files"] + ["list_files"]
        offered = set(names)
        prompt = task["instruction"]
        transcript = task["context"].get("transcript")
        if transcript:
            prompt = "Log from a previous attempt:\n" + "\n".join(transcript) + "\n\n" + prompt
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt}]
        steps, calls, output = [], [], ""
        max_steps = int((task.get("budget") or {}).get("max_steps", 40))
        for _ in range(max_steps):
            msg = post({"model": model, "messages": messages, "temperature": 0,
                        "tools": [_schema(n) for n in names]})["choices"][0]["message"]
            output = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                break
            messages.append({"role": "assistant", "content": msg.get("content"),
                             "tool_calls": tool_calls})
            for call in tool_calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                    result = _run_tool(name, args, files, written, offered)
                except (json.JSONDecodeError, AttributeError) as exc:
                    args, result = {}, f"ERROR: bad arguments: {exc}"
                steps.append(f"{name}({json.dumps(args, sort_keys=True)})")
                calls.append({"tool": name, "args": args, "result": result[:200]})
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
        return {"output": output.strip(), "files": written, "steps": steps, "tool_calls": calls}

    agent.__name__ = f"llm:{model}"
    # cache identity: a new model, endpoint or prompt/loop code must not hit old results
    source = inspect.getsource(sys.modules[__name__])
    agent.fingerprint = hashlib.sha256(f"{model}|{url}|{source}".encode()).hexdigest()
    return agent


def agent_from_spec(spec: str, base_url: str | None = None,
                    api_key_env: str | None = None) -> Callable | None:
    """``<provider>:<model>`` -> agent; None if not a provider spec.

    Known providers (``PROVIDERS``) need no URL. With ``base_url``, any
    ``<label>:<model>`` runs against that OpenAI-compatible endpoint; it sends
    the key in ``api_key_env`` (or the known provider's), or no key at all.
    """
    provider, _, model = spec.partition(":")
    if not model or (provider not in PROVIDERS and not base_url):
        return None
    default_url, default_env = PROVIDERS.get(provider, (None, None))
    return make_llm_agent(model, base_url or default_url, api_key_env or default_env)
