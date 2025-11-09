"""LangGraph graph for Studio debugging."""

from src.core.agent import create_agent


# Create agent and expose graph for LangGraph Studio
_agent = create_agent()
graph = _agent.get_claim_graph()
