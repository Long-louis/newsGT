"""API request and response models"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class VerifyRequest(BaseModel):
    """Request model for fact verification"""
    input: str = Field(..., description="News text or URL to verify")
    language: str = Field(default="auto", description="Language: zh, en, or auto")
    depth: str = Field(default="standard", description="Search depth: quick, standard, or deep")
    return_trace: bool = Field(default=False, description="Include detailed search trace")
    thread_id: Optional[str] = Field(
        default=None,
        description="Unique identifier to group LangSmith traces into the same thread"
    )
    
    class Config:
        json_schema_extra = {
            "example": {
                "input": "特斯拉2024年第一季度营收达到250亿美元",
                "language": "zh",
                "depth": "standard",
                "return_trace": False,
                "thread_id": "f47ac10b-58cc-4372-a567-0e02b2c3d479"
            }
        }


class KeySource(BaseModel):
    """Key source model"""
    url: str
    title: str
    quote: str
    tier: str


class ClaimResult(BaseModel):
    """Result for a single claim"""
    claim: str
    verdict: str = Field(..., description="supported, contradicted, unverified, or disputed")
    confidence: float = Field(..., ge=0, le=1)
    evidence_summary: str
    key_sources: List[KeySource]
    reasoning: str
    caveats: List[str] = Field(default_factory=list)
    search_trace: Optional[Dict[str, Any]] = None
    echo_chamber: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Echo chamber analysis output for this claim"
    )


class VerifyResponse(BaseModel):
    """Response model for fact verification"""
    request_id: str
    processing_time: float
    overall_credibility: float = Field(..., ge=0, le=1)
    claims: List[ClaimResult]
    search_trace: List[Dict[str, Any]] = Field(default_factory=list)
    metadata: Optional[Dict[str, Any]] = None
    thread_id: Optional[str] = Field(
        default=None,
        description="Unique identifier used to group related LangSmith traces"
    )
    langsmith_url: Optional[str] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    version: str
    timestamp: str

