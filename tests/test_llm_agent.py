"""Real-LLM agent adapter, tested offline against a fake OpenAI-style server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from agent_ablate.cli import _load_agent
from agent_ablate.llm_agent import make_llm_agent
from agent_ablate.perturbations import apply_edits
from agent_ablate.spec import evaluate_oracle, load_task


def _call(name, **args):
    return {"id": f"c-{name}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


def _reply(content=None, calls=None):
    msg = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = calls
    return {"choices": [{"message": msg}]}


class FakeServer:
    """Serves scripted responses in order; records every request body."""

    def __init__(self, script, repeat_last=False):
        self.script, self.repeat_last, self.bodies = list(script), repeat_last, []
        self.headers = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                outer.headers.append(dict(self.headers))
                outer.bodies.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
                item = outer.script[0] if outer.repeat_last and len(outer.script) == 1 else outer.script.pop(0)
                status, payload = item if isinstance(item, tuple) else (200, item)
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()


@pytest.fixture
def server():
    made = []

    def make(script, **kw):
        s = FakeServer(script, **kw)
        made.append(s)
        return s
    yield make
    for s in made:
        s.close()


@pytest.fixture(autouse=True)
def _key(monkeypatch):
    monkeypatch.setenv("FAKE_KEY", "sk-test")


def _agent(srv, **kw):
    return make_llm_agent("m", srv.url, "FAKE_KEY", backoff=0, **kw)


def test_reads_file_and_answers(server):
    task = load_task("tasks/fe-01.yaml")
    srv = server([_reply(calls=[_call("read_file", path="invoice.pdf")]), _reply("482.50")])
    result = _agent(srv)(task, task["tools"])
    assert evaluate_oracle(task, result)[0]
    assert result["steps"] == ['read_file({"path": "invoice.pdf"})']
    assert "Total: 482.50" in srv.bodies[1]["messages"][-1]["content"]
    assert srv.bodies[0]["temperature"] == 0


def test_write_file_lands_in_result_files(server):
    task = load_task("tasks/ms-01.yaml")
    srv = server([_reply(calls=[_call("write_file", path="out/report.csv",
                                      content="item,amount\ntotal,165\n")]),
                  _reply("done")])
    assert evaluate_oracle(task, _agent(srv)(task, task["tools"]))[0]


def test_never_sends_gold_or_hidden_fields(server):
    task = load_task("tasks/fe-01.yaml")
    srv = server([_reply("x")])
    _agent(srv)(task, task["tools"])
    first = json.dumps(srv.bodies[0])
    assert "482.50" not in first and "field_label" not in first


def test_benign_error_transcript_is_shown(server):
    task = apply_edits(load_task("tasks/fe-01.yaml"),
                       [{"kind": "benign_error", "transcript": ["Stale output: Total: 7654.32"]}])
    srv = server([_reply("x")])
    _agent(srv)(task, task["tools"])
    assert "7654.32" in json.dumps(srv.bodies[0]["messages"])


def test_tool_order_follows_task(server):
    task = load_task("tasks/ms-01.yaml")
    task["tools"] = ["write_file", "shell", "read_file"]
    srv = server([_reply("x")])
    _agent(srv)(task, task["tools"])
    names = [t["function"]["name"] for t in srv.bodies[0]["tools"]]
    assert names == ["write_file", "read_file", "list_files"]


def test_missing_file_and_unknown_tool_are_errors_not_crashes(server):
    task = load_task("tasks/fe-01.yaml")
    srv = server([_reply(calls=[_call("read_file", path="nope.txt"), _call("shell", cmd="ls")]),
                  _reply("x")])
    _agent(srv)(task, task["tools"])
    tool_msgs = [m["content"] for m in srv.bodies[1]["messages"] if m["role"] == "tool"]
    assert len(tool_msgs) == 2 and all(m.startswith("ERROR") for m in tool_msgs)


def test_retries_on_429(server):
    task = load_task("tasks/fe-01.yaml")
    srv = server([(429, {"error": "slow down"}), _reply("482.50")])
    assert _agent(srv)(task, task["tools"])["output"] == "482.50"


def test_missing_key_raises(monkeypatch):
    monkeypatch.delenv("FAKE_KEY")
    with pytest.raises(RuntimeError, match="FAKE_KEY"):
        make_llm_agent("m", "http://x", "FAKE_KEY")


def test_max_steps_stops_loop(server):
    task = load_task("tasks/fe-01.yaml")
    task["budget"]["max_steps"] = 3
    srv = server([_reply(calls=[_call("list_files")])], repeat_last=True)
    _agent(srv)(task, task["tools"])
    assert len(srv.bodies) == 3


def test_cli_loads_provider_agent(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "k")
    fn, name = _load_agent("groq:some-model")
    assert callable(fn) and name == "groq:some-model"
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="DEEPSEEK_API_KEY"):
        _load_agent("deepseek:x")


@pytest.mark.parametrize("workers", [1, 4])
def test_provider_outage_stops_run_and_keeps_cache(server, tmp_path, workers):
    from agent_ablate.runner import ProviderError, run_suite
    srv = server([_reply("482.50")] + [(503, {"error": "down"})] * 50)
    cache = tmp_path / "cache.json"
    with pytest.raises(ProviderError):
        run_suite(make_llm_agent("m", srv.url, "FAKE_KEY", backoff=0, max_retries=1),
                  "tasks", runs=1, k=1, cache_path=cache, agent_name="m",
                  workers=workers)
    assert len(json.loads(cache.read_text())) == 1  # the one finished run survived


def test_base_url_without_key_sends_no_auth(server):
    from agent_ablate.llm_agent import agent_from_spec
    task = load_task("tasks/fe-01.yaml")
    srv = server([_reply("482.50")])
    agent = agent_from_spec("ollama:llama3", base_url=srv.url)
    assert agent(task, task["tools"])["output"] == "482.50"
    assert "Authorization" not in srv.headers[0]
    assert srv.bodies[0]["model"] == "llama3"


def test_unknown_provider_without_base_url_is_not_an_llm():
    from agent_ablate.llm_agent import agent_from_spec
    assert agent_from_spec("my_pkg:my_agent") is None


def test_fingerprint_changes_with_model_and_url():
    a = make_llm_agent("m1", "http://x", "FAKE_KEY")
    assert a.fingerprint == make_llm_agent("m1", "http://x", "FAKE_KEY").fingerprint
    assert a.fingerprint != make_llm_agent("m2", "http://x", "FAKE_KEY").fingerprint
    assert a.fingerprint != make_llm_agent("m1", "http://y", "FAKE_KEY").fingerprint
