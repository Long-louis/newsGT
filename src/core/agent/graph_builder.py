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
    plan_search: UpdateFn
    execute_search: UpdateFn
    evaluate_results: UpdateFn
    route_after_evaluate: RouteFn
    finalize_search: UpdateFn
    cluster_evidence: UpdateFn
    evaluate_clusters: UpdateFn
    validate_evidence: UpdateFn
    route_after_validation: RouteFn
    generate_verdict: UpdateFn
    update_source_reputation: UpdateFn
    finalize_verdict: UpdateFn


def build_claim_graph(handlers: ClaimNodeHandlers):
    """Compile the LangGraph using externally provided node handlers."""
    graph = StateGraph(ClaimVerificationState)

    graph.add_node("initialize_claim", handlers.initialize_claim)
    graph.add_node("plan_search", handlers.plan_search)
    graph.add_node("execute_search", handlers.execute_search)
    graph.add_node("evaluate_results", handlers.evaluate_results)
    graph.add_node("finalize_search", handlers.finalize_search)
    graph.add_node("cluster_evidence", handlers.cluster_evidence)
    graph.add_node("evaluate_clusters", handlers.evaluate_clusters)
    graph.add_node("validate_evidence", handlers.validate_evidence)
    graph.add_node("generate_verdict", handlers.generate_verdict)
    graph.add_node("update_source_reputation", handlers.update_source_reputation)
    graph.add_node("finalize_verdict", handlers.finalize_verdict)

    graph.add_edge(START, "initialize_claim")
    graph.add_conditional_edges(
        "initialize_claim",
        handlers.route_after_initialize,
        {"search": "plan_search", "finalize": "finalize_verdict"},
    )
    graph.add_edge("plan_search", "execute_search")
    graph.add_edge("execute_search", "evaluate_results")
    graph.add_conditional_edges(
        "evaluate_results",
        handlers.route_after_evaluate,
        {
            "continue": "execute_search",
            "expand": "plan_search",
            "finalize": "finalize_search",
        },
    )
    graph.add_edge("finalize_search", "cluster_evidence")
    graph.add_edge("cluster_evidence", "evaluate_clusters")
    graph.add_edge("evaluate_clusters", "validate_evidence")
    graph.add_conditional_edges(
        "validate_evidence",
        handlers.route_after_validation,
        {"proceed": "generate_verdict", "retry": "plan_search", "fail": "finalize_verdict"},
    )
    graph.add_edge("generate_verdict", "update_source_reputation")
    graph.add_edge("update_source_reputation", "finalize_verdict")
    graph.add_edge("finalize_verdict", END)

    return graph.compile()

