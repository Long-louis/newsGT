"""Shared data models for constrained-autonomy fact checking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(slots=True)
class ClaimFingerprint:
    """
    Structured representation of a claim after LLM normalization.

    Captures the semantic anchors that downstream search and validation
    components rely on, while keeping the surface text for reference.
    """

    text: str
    entities: List[str] = field(default_factory=list)
    event_type: Optional[str] = None
    modality: Optional[str] = None
    timeframe: Optional[str] = None
    numeric_value: Optional[str] = None
    location: Optional[str] = None
    topics: List[str] = field(default_factory=list)
    is_verifiable: bool = True
    issues: List[str] = field(default_factory=list)

    def summary(self) -> str:
        """Produce a short natural-language summary for prompts."""
        parts: List[str] = []
        if self.entities:
            parts.append(", ".join(self.entities))
        if self.event_type:
            parts.append(self.event_type)
        numeric_value = (
            str(self.numeric_value).strip() if self.numeric_value is not None else ""
        )
        if numeric_value and numeric_value.lower() != "unknown":
            parts.append(f"数值: {numeric_value}")
        timeframe = (
            str(self.timeframe).strip() if self.timeframe is not None else ""
        )
        if timeframe and timeframe.lower() != "unknown":
            parts.append(f"时间: {timeframe}")
        return f"{self.text} | " + "; ".join(parts) if parts else self.text


@dataclass(slots=True)
class SearchPlanStep:
    """
    Normalized search plan instruction produced by the planner LLM.

    `tool` is intentionally limited to the sanctioned search tools.
    """

    tool: str
    query: str
    rationale: str
    parameters: Dict[str, Any] = field(default_factory=dict)

    def clamp(self) -> None:
        """Ensure only supported keys remain in parameters."""
        allowed_keys = {
            "include_domains",
            "exclude_domains",
            "time_range",
            "country",
            "num_results",
            "platforms",
        }
        self.parameters = {k: v for k, v in self.parameters.items() if k in allowed_keys}


@dataclass(slots=True)
class EvidenceCard:
    """
    Normalized evidence artifact passed between graph nodes.

    Aligns with guard validations and verdict composer schema.
    """

    url: str
    domain: str
    title: Optional[str] = None
    published_at: Optional[str] = None
    snippet: Optional[str] = None
    tier: Optional[str] = None
    source_type: Optional[str] = None
    extracted_facts: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def is_official(self, official_domains: List[str]) -> bool:
        return any(domain and domain in self.domain for domain in official_domains)

    def is_independent_of(self, other_domain: str) -> bool:
        return self.domain and other_domain and self.domain != other_domain


