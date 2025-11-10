"""Agent package public interface."""

from .config import AgentConfig, AgentDependencies
from .factory import create_agent
from .orchestrator import FactCheckAgent

__all__ = [
    "AgentConfig",
    "AgentDependencies",
    "FactCheckAgent",
    "create_agent",
]

