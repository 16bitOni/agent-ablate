"""Demo agents, re-exported for convenience.

The canonical implementations live in ``agent_ablate.demo_agents``;
this file exists so the demo can be read as a standalone example.
Each agent is a scripted, deterministic stand-in for a real LLM —
see that module's docstring for exactly what each strategy does.
"""

from agent_ablate.demo_agents import (  # noqa: F401
    DEMO_AGENTS,
    flaky_agent,
    fragile_copy_agent,
    fragile_name_agent,
    get_demo_agent,
    robust_agent,
)

if __name__ == "__main__":
    from agent_ablate.spec import load_suite

    task = load_suite("tasks")[0]
    for name in DEMO_AGENTS:
        agent = get_demo_agent(name)
        print(name, "->", agent(task, task["tools"])["output"])
