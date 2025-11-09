"""Helpers to connect fact-check claims with Echo Chamber analysis."""

from __future__ import annotations

from typing import Any, Dict, Optional

from loguru import logger

from src.echo_chamber.echo_agent import EchoChamberAgent
from src.echo_chamber.models import EchoChamberResult


def _select_seed_summary(claim: Dict[str, Any]) -> Optional[str]:
    """Pick the best available summary text from a claim result."""
    for key in ("evidence_summary", "reasoning"):
        candidate = (claim.get(key) or "").strip()
        if len(candidate) >= 20:  # ensure the summary has enough context
            return candidate
    caveats = claim.get("caveats") or []
    if caveats:
        joined = "；".join(str(item).strip() for item in caveats if item)
        if len(joined) >= 20:
            return joined
    return None


def _select_query_seed(claim: Dict[str, Any]) -> Optional[str]:
    """Choose the headline or URL from key sources to guide echo search."""
    key_sources = claim.get("key_sources") or []
    for source in key_sources:
        title = (source.get("title") or "").strip()
        if title:
            return title
    for source in key_sources:
        url = (source.get("url") or "").strip()
        if url:
            return url
    return None


def run_echo_chamber_for_claim(
    echo_agent: EchoChamberAgent,
    claim: Dict[str, Any],
    multilingual: bool = True,
    classification_mode: str = "cluster",
) -> Optional[Dict[str, Any]]:
    """Run echo chamber analysis for a single claim and return serializable data."""
    topic = (claim.get("claim") or "").strip()
    if not topic:
        return None

    seed_summary = _select_seed_summary(claim)
    if not seed_summary:
        logger.debug("EchoChamber skipped: insufficient summary for topic='{}'", topic[:60])
        return None

    query_seed = _select_query_seed(claim) or topic[:120]

    try:
        result: EchoChamberResult = echo_agent.map_echo_chambers(
            topic=topic,
            query=query_seed,
            multilingual=multilingual,
            classification_mode=classification_mode,
            seed_summary=seed_summary,
        )
    except Exception as exc:  # pragma: no cover - fallback for runtime failures
        logger.warning("EchoChamber failed: {}", exc)
        return None

    payload = result.model_dump()
    payload["seed_summary"] = result.seed_summary or seed_summary
    payload["query_source"] = query_seed
    return payload
