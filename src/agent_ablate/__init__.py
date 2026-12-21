"""Ablate — brittleness testing for LLM agents.

Does your agent still pass when the input changes slightly? Ablate
applies meaning-preserving perturbations to agent tasks, measures the
pass-rate drop with statistical rigor, and delta-debugs every failure
down to the minimal input change that flips a pass into a fail.
"""

__version__ = "0.1.0"

from .demo_agents import get_demo_agent  # noqa: F401
from .scoring import score_run  # noqa: F401
