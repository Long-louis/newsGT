"""LangGraph assembly helpers for the claim verification workflow."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

from langgraph.graph import END, START, StateGraph

from src.core.state import ClaimVerificationState

UpdateFn = Callable[[ClaimVerificationState], Dict]
RouteFn = Callable[[ClaimVerificationState], str]


@dataclass(frozen=True)
class ClaimNodeHandlers:
    """Callable collection used to build the claim verification graph."""

    initialize_claim: UpdateFn
    route_after_initialize: RouteFn
    execute_search: UpdateFn
    route_after_search: RouteFn
    cluster_evidence: UpdateFn
    update_source_reputation: UpdateFn
    validate_evidence: UpdateFn
    route_after_validation: RouteFn
    finalize_verdict: UpdateFn


def build_claim_graph(handlers: ClaimNodeHandlers):
    """Compile the LangGraph using externally provided node handlers."""
    graph = StateGraph(ClaimVerificationState)

    graph.add_node("initialize_claim", handlers.initialize_claim)
    graph.add_node("execute_search", handlers.execute_search)
    graph.add_node("cluster_evidence", handlers.cluster_evidence)
    graph.add_node("validate_evidence", handlers.validate_evidence)
    graph.add_node("update_source_reputation", handlers.update_source_reputation)
    graph.add_node("finalize_verdict", handlers.finalize_verdict)

    graph.add_edge(START, "initialize_claim")
    graph.add_conditional_edges(
        "initialize_claim",
        handlers.route_after_initialize,
        {"search": "execute_search", "finalize": "finalize_verdict"},
    )
    graph.add_conditional_edges(
        "execute_search",
        handlers.route_after_search,
        {
            "cluster": "cluster_evidence",
            "validate": "validate_evidence",
        },
    )
    graph.add_edge("cluster_evidence", "update_source_reputation")
    graph.add_edge("update_source_reputation", "validate_evidence")
    graph.add_conditional_edges(
        "validate_evidence",
        handlers.route_after_validation,
        {"proceed": "finalize_verdict", "fail": "finalize_verdict"},
    )
    graph.add_edge("finalize_verdict", END)

    return graph.compile()
