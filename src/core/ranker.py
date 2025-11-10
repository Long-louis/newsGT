"""Ranker: Score and rank evidence relevance"""

import json
from loguru import logger
from typing import List, Dict, Any, Optional
from langchain_openai import AzureChatOpenAI

from src.config.prompts import get_ranker_prompt


class EvidenceRanker:
    """Ranks evidence by relevance to claims"""
    
    def __init__(self, llm: AzureChatOpenAI, sources_config: Dict[str, Any]):
        self.llm = llm
        self.sources_config = sources_config
        # Build domain to tier mapping
        self.domain_to_tier = {}
        for tier_name, tier_config in sources_config.items():
            for domain in tier_config.get("domains", []):
                # Handle both dict format (with 'url' field) and string format
                if isinstance(domain, dict):
                    domain_url = domain.get("url", "")
                else:
                    domain_url = str(domain)
                
                if domain_url:
                    self.domain_to_tier[domain_url] = {
                        "tier": tier_name,
                        "score": tier_config.get("score", 0.5)
                    }
    
    def rank_evidence(
        self,
        claim: str,
        key_elements: Dict[str, str],
        evidence_list: List[Dict[str, Any]],
        thread_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """
        Rank evidence by relevance to claim
        
        Args:
            claim: The claim being verified
            key_elements: Key elements extracted from claim
            evidence_list: List of evidence items from search
        
        Returns:
            Top-ranked evidence items with scores
        """
        if not evidence_list:
            logger.bind(component="ranker", thread_id=thread_id or "na").info(
                "[thread_id={}] No evidence to rank",
                thread_id or "na",
            )
            return []
        
        # Add tier information to each evidence item
        for evidence in evidence_list:
            evidence["tier"] = self._get_tier_for_url(evidence.get("url", ""))
            evidence["tier_score"] = self._get_tier_score(evidence["tier"])

        # Format evidence for LLM
        passages_text = self._format_evidence_for_llm(evidence_list)
        logger.bind(component="ranker", thread_id=thread_id or "na").info(
            "[thread_id={}] Ranking {} evidence items",
            thread_id or "na",
            len(evidence_list),
        )
        logger.bind(component="ranker", thread_id=thread_id or "na").debug(
            "[thread_id={}] Ranker formatted passages: {}",
            thread_id or "na",
            passages_text[:4000],
        )
        
        # Get LLM ranking
        prompt = get_ranker_prompt(claim, key_elements, passages_text)
        logger.bind(component="ranker", thread_id=thread_id or "na").debug(
            "[thread_id={}] Ranker prompt (length={}): {}",
            thread_id or "na",
            len(prompt),
            prompt if len(prompt) <= 4000 else f"{prompt[:2000]}...\n[... {len(prompt) - 4000} characters omitted ...]\n...{prompt[-2000:]}"
        )
        
        try:
            llm = self.llm.with_config(metadata={"thread_id": thread_id}) if thread_id else self.llm
            response = llm.invoke(prompt)
            logger.bind(component="ranker", thread_id=thread_id or "na").debug(
                "[thread_id={}] Ranker raw response: {}",
                thread_id or "na",
                getattr(response, "content", "")[:4000],
            )
            
            # Parse JSON response
            content = response.content.strip()
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:-1])
            
            ranked_evidence = json.loads(content)
            
            print("ranked_evidence",len(ranked_evidence))

            if not isinstance(ranked_evidence, list):
                # Fallback to rule-based ranking
                logger.bind(component="ranker", thread_id=thread_id or "na").warning(
                    "[thread_id={}] LLM returned non-list ranking, falling back to rule-based",
                    thread_id or "na",
                )
                return self._rule_based_ranking(claim, key_elements, evidence_list)
            
            # Validate and return top 5
            valid_ranked = [e for e in ranked_evidence if self._validate_ranked_evidence(e)]
            logger.bind(component="ranker", thread_id=thread_id or "na").info(
                "[thread_id={}] LLM ranking produced {} valid items",
                thread_id or "na",
                len(valid_ranked),
            )
            logger.bind(component="ranker", thread_id=thread_id or "na").debug(
                "[thread_id={}] Ranker structured results: {}",
                thread_id or "na",
                valid_ranked,
            )
            return valid_ranked[:5]
            
        except (json.JSONDecodeError, Exception) as e:
            logger.bind(component="ranker", thread_id=thread_id or "na").warning(
                "[thread_id={}] Error in LLM ranking ({}), using rule-based fallback",
                thread_id or "na",
                e,
            )
            return self._rule_based_ranking(claim, key_elements, evidence_list)
    
    def _rule_based_ranking(
        self,
        claim: str,
        key_elements: Dict[str, str],
        evidence_list: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        """Fallback rule-based ranking"""
        
        scored_evidence = []
        
        for evidence in evidence_list:
            score = 0.0
            
            # Tier score (max 0.3)
            score += evidence.get("tier_score", 0.5) * 0.3
            
            # Check if key elements appear in snippet
            snippet = evidence.get("snippet", "").lower()
            title = evidence.get("title", "").lower()
            
            for key, value in key_elements.items():
                if value and value.lower() in snippet:
                    score += 0.15
                if value and value.lower() in title:
                    score += 0.1
            
            # Published date recency (if available)
            pub_date = evidence.get("published_date", "")
            if pub_date and pub_date != "Unknown":
                score += 0.1
            
            scored_evidence.append((score, evidence))
        
        # Sort by score
        scored_evidence.sort(key=lambda x: x[0], reverse=True)
        
        # Format top 5
        ranked = []
        for score, evidence in scored_evidence[:]:
            ranked.append({
                "passage": evidence.get("snippet", ""),
                "score": score,
                "url": evidence.get("url", ""),
                "title": evidence.get("title", ""),
                "publish_time": evidence.get("published_date", "Unknown"),
                "tier": evidence.get("tier", "unknown"),
                "reasoning": f"Score {score:.2f} based on tier, keyword match, and recency"
            })
        print(len(ranked))
        return ranked[:5]
    
    def _get_tier_for_url(self, url: str) -> str:
        """Determine tier for a URL based on domain"""
        for domain, tier_info in self.domain_to_tier.items():
            if domain in url:
                return tier_info["tier"]
        return "unknown"
    
    def _get_tier_score(self, tier: str) -> float:
        """Get score for a tier"""
        tier_config = self.sources_config.get(tier, {})
        return tier_config.get("score", 0.5)
    
    def _format_evidence_for_llm(self, evidence_list: List[Dict[str, Any]]) -> str:
        """Format evidence list for LLM prompt"""
        formatted = ""
        for i, evidence in enumerate(evidence_list[:20], 1):  # Limit to 20 to avoid token limit
            formatted += f"\n[{i}] {evidence.get('title', 'No title')}\n"
            formatted += f"URL: {evidence.get('url', '')}\n"
            formatted += f"Published: {evidence.get('published_date', 'Unknown')}\n"
            formatted += f"Tier: {evidence.get('tier', 'unknown')}\n"
            formatted += f"Snippet: {evidence.get('snippet', '')[:300]}\n"
        return formatted
    
    def _validate_ranked_evidence(self, evidence: Dict[str, Any]) -> bool:
        """Validate ranked evidence structure"""
        required = ["url", "score"]
        return all(field in evidence for field in required)


def create_ranker(llm: AzureChatOpenAI, sources_config: Dict[str, Any]) -> EvidenceRanker:
    """Factory function to create EvidenceRanker"""
    return EvidenceRanker(llm, sources_config)

