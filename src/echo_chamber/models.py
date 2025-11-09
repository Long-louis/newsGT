from typing import List, Dict, Any
from pydantic import BaseModel, Field


class SourceItem(BaseModel):
    url: str
    title: str
    snippet: str
    published_date: str
    domain: str
    category: str  # financial / social / political / other / cluster_X
    language: str | None = None  # detected or inferred language code (zh/en/other)


class NarrativeSummary(BaseModel):
    category: str
    representative_sources: List[SourceItem] = Field(default_factory=list)
    core_claims: List[str] = Field(default_factory=list)
    tone: str = ""  # neutral / positive / negative / speculative
    framing: str = ""  # e.g., investment vs partnership vs controversy
    emphasized_elements: List[str] = Field(default_factory=list)  # entities or numbers highlighted
    omissions: List[str] = Field(default_factory=list)
    stance: str = ""  # supportive / skeptical / mixed / unclear
    raw_summary: str = ""  # full LLM summary text


class EchoChamberResult(BaseModel):
    topic: str
    query: str
    categories: List[NarrativeSummary]
    divergence_score: float
    divergence_dimensions: Dict[str, float]
    notes: List[str] = Field(default_factory=list)
    generated_at: str
    # Optional consolidated views
    overall_summary: str | None = None
    category_focus: Dict[str, str] | None = None
    classification_mode: str | None = None  # 'cluster' or 'llm_group'
    seed_summary: str | None = None
