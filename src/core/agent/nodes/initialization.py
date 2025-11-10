"""Nodes related to claim initialization."""

from __future__ import annotations

from typing import Any, Dict

from loguru import logger

from src.core.state import ClaimVerificationState


def initialize_claim(agent, state: ClaimVerificationState) -> Dict[str, Any]:
    """Normalize claim fingerprints and budget search rounds."""
    thread_id = state["thread_id"]
    claim_info = state["claim"]
    depth = state["depth"]

    logger.bind(component="agent", thread_id=thread_id).info(
        "🧾 Initializing claim fingerprint..."
    )
    initializer_updates = agent.claim_initializer.initialize(
        claim_info, depth, thread_id
    )

    if state.get("return_trace"):
        initializer_updates.setdefault("trace_payload", {"steps": []})

    fingerprint = initializer_updates.get("fingerprint")
    logger.bind(component="agent", thread_id=thread_id).debug(
        "Claim fingerprint: {}", fingerprint
    )

    if initializer_updates.get("needs_human_review"):
        logger.bind(component="agent", thread_id=thread_id).warning(
            "Claim flagged for human review during initialization"
        )

    return initializer_updates


def route_after_initialize(_: Any, state: ClaimVerificationState) -> str:
    """Decide next node after initialization."""
    return "finalize" if state.get("needs_human_review") else "search"

