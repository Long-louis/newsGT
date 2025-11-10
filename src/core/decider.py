"""Decider: Make final verdict on claims based on evidence"""

import json
from loguru import logger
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
            logger.bind(component="decider", thread_id=thread_id or "na").warning(
                "No evidence available, returning unverified verdict"
            )
            return self._unverified_verdict(
                claim,
                "No evidence found",
                ["Unable to find credible sources"]
            )
        
        # Format evidence for LLM
        evidence_text = self._format_evidence(top_evidence)
        logger.bind(component="decider", thread_id=thread_id or "na").debug(
            "Decider formatted evidence: {}",
            evidence_text[:4000],
        )
        
        # Get LLM decision
        prompt = get_decider_prompt(claim, evidence_text, search_trace)
        logger.bind(component="decider", thread_id=thread_id or "na").debug(
            "Decider prompt (length={}): {}",
            len(prompt),
            prompt if len(prompt) <= 4000 else f"{prompt[:2000]}...\n[... {len(prompt) - 4000} characters omitted ...]\n...{prompt[-2000:]}"
        )
        
        try:
            llm = self.llm.with_config(metadata={"thread_id": thread_id}) if thread_id else self.llm
            response = llm.invoke(prompt)
            logger.bind(component="decider", thread_id=thread_id or "na").debug(
                "Decider raw response: {}",
                getattr(response, "content", "")[:4000],
            )
            
            # Parse JSON response
            content = response.content.strip()
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:-1])
            
            verdict = json.loads(content)
            
            # Validate verdict
            if not self._validate_verdict(verdict):
                logger.bind(component="decider", thread_id=thread_id or "na").warning(
                    "Invalid LLM verdict structure, using fallback"
                )
                return self._fallback_verdict(claim, top_evidence, thread_id)
            
            logger.bind(component="decider", thread_id=thread_id or "na").info(
                "Verdict decided: {} (confidence={:.2f})",
                verdict.get("verdict"),
                verdict.get("confidence", 0),
            )
            logger.bind(component="decider", thread_id=thread_id or "na").debug(
                "Verdict payload: {}",
                verdict,
            )
            return verdict
            
        except (json.JSONDecodeError, Exception) as e:
            logger.bind(component="decider", thread_id=thread_id or "na").warning(
                "Error deciding verdict ({}), using fallback",
                e,
            )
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
        evidence_list: List[Dict[str, Any]],
        thread_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Rule-based fallback verdict"""
        
        # Count official and news_wire sources
        official_count = sum(1 for e in evidence_list if "official" in e.get("tier", ""))
        news_wire_count = sum(1 for e in evidence_list if "news_wire" in e.get("tier", ""))
        high_tier_count = official_count + news_wire_count
        
        # Check evidence quality
        high_score_count = sum(1 for e in evidence_list if e.get("score", 0) > 0.7)
        
        # Decide based on rules
        if official_count >= 1 or high_tier_count >= 2:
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
        
        result = {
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
        
        logger.bind(component="decider", thread_id=thread_id or "na").debug("Fallback verdict result: {}", result)
        return result
    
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

