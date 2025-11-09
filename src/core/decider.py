"""Decider: Make final verdict on claims based on evidence"""

import json
from typing import List, Dict, Any, Optional
from langchain_openai import AzureChatOpenAI

from src.config.prompts import get_decider_prompt


class VerdictDecider:
    """Makes final verdict on claims based on ranked evidence"""
    
    def __init__(self, llm: AzureChatOpenAI):
        self.llm = llm
    
    def decide(
        self,
        claim: str,
        top_evidence: List[Dict[str, Any]],
        search_trace: str,
        thread_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Make verdict on claim based on evidence
        
        Args:
            claim: The claim being verified
            top_evidence: Top-ranked evidence
            search_trace: Summary of search process
        
        Returns:
            Verdict dictionary with decision, confidence, and reasoning
        """
        if not top_evidence:
            return self._unverified_verdict(
                claim,
                "No evidence found",
                ["Unable to find credible sources"]
            )
        
        # Format evidence for LLM
        evidence_text = self._format_evidence(top_evidence)
        
        # Get LLM decision
        prompt = get_decider_prompt(claim, evidence_text, search_trace)
        
        try:
            llm = self.llm.with_config(metadata={"thread_id": thread_id}) if thread_id else self.llm
            response = llm.invoke(prompt)
            
            # Parse JSON response
            content = response.content.strip()
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:-1])
            
            verdict = json.loads(content)
            
            # Validate verdict
            if not self._validate_verdict(verdict):
                return self._fallback_verdict(claim, top_evidence)
            
            return verdict
            
        except (json.JSONDecodeError, Exception) as e:
            print(f"Error in verdict decision: {e}, using fallback")
            return self._fallback_verdict(claim, top_evidence)
    
    def _format_evidence(self, evidence_list: List[Dict[str, Any]]) -> str:
        """Format evidence for LLM prompt"""
        formatted = ""
        for i, evidence in enumerate(evidence_list, 1):
            formatted += f"\n[Evidence {i}]\n"
            formatted += f"Source: {evidence.get('title', 'Unknown')}\n"
            formatted += f"URL: {evidence.get('url', '')}\n"
            formatted += f"Tier: {evidence.get('tier', 'unknown')}\n"
            formatted += f"Published: {evidence.get('publish_time', 'Unknown')}\n"
            formatted += f"Relevance Score: {evidence.get('score', 0):.2f}\n"
            formatted += f"Content: {evidence.get('passage', '')[:500]}\n"
        return formatted
    
    def _validate_verdict(self, verdict: Dict[str, Any]) -> bool:
        """Validate verdict structure"""
        required_fields = ["verdict", "confidence", "evidence_summary", "key_sources", "reasoning"]
        
        if not all(field in verdict for field in required_fields):
            return False
        
        valid_verdicts = ["supported", "contradicted", "unverified", "disputed"]
        if verdict["verdict"] not in valid_verdicts:
            return False
        
        if not 0 <= verdict["confidence"] <= 1:
            return False
        
        return True
    
    def _fallback_verdict(
        self,
        claim: str,
        evidence_list: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Rule-based fallback verdict"""
        
        # Count tier1 and tier2 sources
        tier1_count = sum(1 for e in evidence_list if "tier1" in e.get("tier", ""))
        tier2_count = sum(1 for e in evidence_list if "tier2" in e.get("tier", ""))
        high_tier_count = tier1_count + tier2_count
        
        # Check evidence quality
        high_score_count = sum(1 for e in evidence_list if e.get("score", 0) > 0.7)
        
        # Decide based on rules
        if tier1_count >= 1 or high_tier_count >= 2:
            if high_score_count >= 2:
                verdict = "supported"
                confidence = 0.75
                reasoning = f"Found {high_tier_count} high-tier sources with strong relevance"
            else:
                verdict = "unverified"
                confidence = 0.5
                reasoning = "High-tier sources found but relevance uncertain"
        else:
            verdict = "unverified"
            confidence = 0.4
            reasoning = "Insufficient high-tier sources found"
        
        return {
            "verdict": verdict,
            "confidence": confidence,
            "evidence_summary": f"Analyzed {len(evidence_list)} sources",
            "key_sources": [
                {
                    "url": e.get("url", ""),
                    "title": e.get("title", ""),
                    "quote": e.get("passage", "")[:100],
                    "tier": e.get("tier", "")
                }
                for e in evidence_list[:3]
            ],
            "reasoning": reasoning,
            "caveats": ["Automated rule-based verdict due to LLM parsing error"]
        }
    
    def _unverified_verdict(
        self,
        claim: str,
        reason: str,
        caveats: List[str]
    ) -> Dict[str, Any]:
        """Generate unverified verdict"""
        return {
            "verdict": "unverified",
            "confidence": 0.0,
            "evidence_summary": reason,
            "key_sources": [],
            "reasoning": reason,
            "caveats": caveats
        }


def create_decider(llm: AzureChatOpenAI) -> VerdictDecider:
    """Factory function to create VerdictDecider"""
    return VerdictDecider(llm)

