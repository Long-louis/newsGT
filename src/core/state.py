"""State definitions for LangGraph-based fact-checking workflow."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, TypedDict

from src.core.models import ClaimFingerprint, EvidenceCard, SearchPlanStep


class VerificationWorkflowState(TypedDict, total=False):
    """
    LangGraph state for the end-to-end fact-checking workflow.

    This state captures request-level information (input text, extracted claims,
    aggregated results) so that the LangGraph agent can reason about the entire
    verification task rather than a single claim in isolation.
    """

    # Request context
    input_text: str
    depth: str
    return_trace: bool
    thread_id: str

    # Planner output
    claims: List[Dict[str, Any]]
    prioritized_claims: List[Dict[str, Any]]

    # Aggregated results
    claim_results: List[Dict[str, Any]]
    search_traces: List[Dict[str, Any]]
    metadata: Dict[str, Any]


class ClaimVerificationState(TypedDict, total=False):
    """
    LangGraph state for verifying a single claim.

    This state object flows through sequential LangGraph nodes to capture
    intermediate artifacts (search results, validations, verdicts) needed to
    produce the final claim result.
    """

    # Input parameters
    claim: Dict[str, Any]
    depth: str
    return_trace: bool
    thread_id: str

    # Search planning/execution
    search_plan: List[str]
    search_step_index: int
    aggregated_evidence: List[Dict[str, Any]]
    last_step_evidence: List[Dict[str, Any]]
    search_trace: Any
    evidence_stats: Dict[str, Any]
    search_plan_steps: List[SearchPlanStep]
    fingerprint: ClaimFingerprint
    search_round: int
    max_search_rounds: int
    decision_history: List[str]
    retry_count: int
    max_retries: int
    started_at: float
    time_budget_seconds: int
    last_search_timestamp: float
    evidence_cards: List[EvidenceCard]
    new_evidence_cards: List[EvidenceCard]
    search_errors: List[str]
    evaluation_metrics: Dict[str, Any]
    result_quality_evaluation: Dict[str, Any]
    last_new_evidence_count: int
    debate_transcript: List[Dict[str, Any]]
    verdict_payload: Dict[str, Any]
    final_output: Dict[str, Any]
    needs_human_review: bool
    next_action: str
    validation_outcome: str
    validation_notes: str
    dynamic_trusted_domains: List[str]
    source_assessment_notes: List[Dict[str, Any]]

    # Intermediate artifacts
    search_result: Dict[str, Any]
    evidence_list: List[Dict[str, Any]]
    evidence_validation: Dict[str, Any]
    preliminary_verdict: Dict[str, Any]
    ranked_evidence: List[Dict[str, Any]]
    trace_payload: Optional[Dict[str, Any]]

    # Outputs
    final_verdict: Dict[str, Any]
    verdict_metrics: Dict[str, Any]

    # new 
    evidence_clusters: Optional[Dict[str, Any]]
    cluster_evaluation: Optional[Dict[str, Any]]


