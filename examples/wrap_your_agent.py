"""Wrap your own agent in 10 lines and run Ablate on it.

    agent-ablate run --suite tasks --agent wrap_your_agent:my_agent --out report/mine

The OpenAI Agents SDK route is exactly this: build your SDK agent once,
then expose one function that takes (task, tools) and returns a result
dict. There is no fake SDK adapter in v0.1 — a 10-line callable is the
honest interface, and it works for LangChain, CrewAI, raw API calls,
or anything else.
"""

from __future__ import annotations


def my_agent(task: dict, tools: list) -> dict:
    """Replace the body with your agent. Keep the contract:

    - input:  task dict (id, instruction, context.files/values, tools, ...)
    - output: {"output": str, "files": {path: content},
               "steps": [str, ...], "tool_calls": [{"tool", "args", "result"}]}
    - "files" is how multi-step tasks are graded (file_equals oracle).
    - "steps" is what the shrinker's trajectory diff compares.
    """
    instruction = task["instruction"]
    # --- your agent goes here, e.g. (OpenAI Agents SDK sketch) ---
    # from agents import Agent, Runner
    # agent = Agent(name="mine", instructions="...", tools=[...])
    # result = Runner.run_sync(agent, instruction)
    # return {"output": result.final_output, "files": {}, "steps": [], "tool_calls": []}
    # --- demo placeholder: echo the instruction back (will fail most tasks) ---
    return {"output": f"(not implemented) {instruction[:40]}",
            "files": {}, "steps": ["not implemented"], "tool_calls": []}


if __name__ == "__main__":
    from agent_ablate.demo_agents import robust_agent  # noqa: F401  (example import)
    from agent_ablate.runner import run_suite
    from agent_ablate.scoring import score_run

    run = run_suite(my_agent, "tasks", runs=2, seed=42, agent_name="my_agent")
    print(score_run(run))
