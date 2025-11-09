"""Main Agent: Orchestrates the fact-checking workflow"""

import json
import time
import uuid
from loguru import logger
from typing import Dict, Any, List, Optional
from langchain_openai import AzureChatOpenAI

from src.config.settings import get_settings, setup_langsmith, setup_logging
from src.core.planner import create_planner
from src.core.searcher import create_searcher
from src.core.ranker import create_ranker
from src.core.decider import create_decider
from src.core.guard import create_guard


class FactCheckAgent:
    """Main agent orchestrating the fact-checking workflow"""
    
    def __init__(self):
        # Setup configuration
        self.settings = get_settings()
        setup_langsmith()
        setup_logging()
        
        # Initialize LLM
        self.llm = AzureChatOpenAI(
            azure_endpoint=self.settings.azure_openai_endpoint,
            api_key=self.settings.azure_openai_api_key,
            api_version=self.settings.azure_openai_api_version,
            deployment_name=self.settings.azure_openai_deployment_name,
            temperature=0.1,  # Low temperature for consistent fact-checking
        )
        
        # Load sources configuration
        with open(self.settings.sources_config_path, 'r', encoding='utf-8') as f:
            self.sources_config = json.load(f)
        
        # Initialize components
        self.planner = create_planner(self.llm)
        self.searcher = create_searcher(self.llm, self.sources_config)
        self.ranker = create_ranker(self.llm, self.sources_config)
        self.decider = create_decider(self.llm)
        self.guard = create_guard(self.sources_config)
    
    def verify(
        self,
        input_text: str,
        depth: str = "standard",
        return_trace: bool = False,
        thread_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Verify claims in input text
        
        Args:
            input_text: News article or text to fact-check
            depth: Search depth - "quick", "standard", or "deep"
            return_trace: Whether to include detailed search trace
        
        Returns:
            Verification result with claims, verdicts, and metadata
        """
        start_time = time.time()
        thread_id = thread_id or str(uuid.uuid4())
        thread_label = f"[thread_id={thread_id}]"
        
        logger.bind(component="agent", thread_id=thread_id).info(
            "Starting verification (depth={}, return_trace={})",
            depth,
            return_trace,
        )
        
        # Step 1: Extract claims
        logger.bind(component="agent", thread_id=thread_id).info("📋 Step 1: Extracting claims...")
        claims = self.planner.extract_claims(input_text, thread_id=thread_id)
        
        if not claims:
            logger.bind(component="agent", thread_id=thread_id).info(
                "No verifiable claims found - see planner logs above for reason"
            )
            return {
                "request_id": self._generate_request_id(),
                "processing_time": time.time() - start_time,
                "overall_credibility": 0.0,
                "claims": [],
                "message": "No verifiable claims found in input text",
                "search_trace": []
            }
        logger.bind(component="agent", thread_id=thread_id).info("✓ Found {} verifiable claims", len(claims))
        logger.bind(component="agent", thread_id=thread_id).debug("Claims detail: {}", claims)
        
        # Step 2: Prioritize claims
        prioritized_claims = self.planner.prioritize_claims(claims)
        
        # Process each claim
        results = []
        for i, claim_info in enumerate(prioritized_claims, 1):
            logger.bind(component="agent", thread_id=thread_id).info(
                "🔍 Processing claim {}/{}",
                i,
                len(prioritized_claims),
            )
            logger.bind(component="agent", thread_id=thread_id).debug(
                "Claim preview: {}",
                claim_info["claim"][:120],
            )
            
            result = self._verify_single_claim(
                claim_info,
                depth,
                return_trace,
                thread_id
            )
            results.append(result)
        
        # Calculate overall credibility
        overall_credibility = self._calculate_overall_credibility(results)
        
        processing_time = time.time() - start_time
        logger.bind(component="agent", thread_id=thread_id).info(
            "Verification completed in {:.2f}s (overall_credibility={:.2f})",
            processing_time,
            overall_credibility,
        )
        
        metadata = {
            "depth": depth,
            "claims_analyzed": len(results),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "thread_id": thread_id
        }
        logger.bind(component="agent", thread_id=thread_id).debug(
            "Final claim results: {}",
            results,
        )

        return {
            "request_id": self._generate_request_id(),
            "processing_time": processing_time,
            "overall_credibility": overall_credibility,
            "claims": results,
            "search_trace": [] if not return_trace else self._aggregate_traces(results),
            "metadata": metadata,
            "thread_id": thread_id
        }
    
    def _verify_single_claim(
        self,
        claim_info: Dict[str, Any],
        depth: str,
        return_trace: bool,
        thread_id: str
    ) -> Dict[str, Any]:
        """Verify a single claim"""
        
        claim_text = claim_info["claim"]
        key_elements = claim_info.get("key_elements", {})
        thread_label = f"[thread_id={thread_id}]"
        
        logger.bind(component="agent", thread_id=thread_id).info("🔎 Searching for evidence...")
        
        # Step 2: Search for evidence
        search_result = self.searcher.search(
            claim=claim_text,
            key_elements=key_elements,
            depth=depth,
            thread_id=thread_id
        )
        
        evidence_list = search_result["evidence"]
        search_trace = search_result["trace"]
        
        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Found {} evidence items (early_stop={})",
            len(evidence_list),
            search_result.get("early_stop"),
        )
        logger.bind(component="agent", thread_id=thread_id).debug(
            "Search trace steps: {}",
            search_trace.steps,
        )
        
        # Step 3: Validate evidence
        logger.bind(component="agent", thread_id=thread_id).info("🛡️ Validating evidence quality...")
        evidence_validation = self.guard.validate_evidence(
            evidence_list, thread_id=thread_id
        )
        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Evidence validation: {} (issues={})",
            evidence_validation["reason"],
            evidence_validation.get("issues"),
        )
        
        # Step 4: Generate verdict directly from Exa results
        # Note: Exa API returns semantically ranked results, so we skip ranker/decider
        # Ranker and Decider are kept in codebase for other search tools
        logger.bind(component="agent", thread_id=thread_id).info("⚖️ Generating verdict from Exa results...")
        verdict = self._generate_verdict_from_exa_results(
            claim=claim_text,
            evidence_list=evidence_list,
            evidence_validation=evidence_validation,
            search_trace=search_trace.get_summary(),
            thread_id=thread_id
        )
        
        # Step 5: Validate verdict
        logger.bind(component="agent", thread_id=thread_id).info("🔒 Validating verdict...")
        verdict_validation = self.guard.validate_verdict(
            verdict, evidence_list, thread_id=thread_id
        )
        
        # Step 6: Enforce standards (may modify verdict)
        final_verdict = self.guard.enforce_minimum_standards(
            verdict,
            evidence_validation,
            thread_id=thread_id
        )
        
        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Verdict: {} (confidence={:.2f})",
            final_verdict["verdict"],
            final_verdict["confidence"],
        )
        logger.bind(component="agent", thread_id=thread_id).debug(
            "Verdict details: {}",
            final_verdict,
        )
        
        # Prepare result
        result = {
            "claim": claim_text,
            "verdict": final_verdict["verdict"],
            "confidence": final_verdict["confidence"],
            "evidence_summary": final_verdict.get("evidence_summary", ""),
            "key_sources": final_verdict.get("key_sources", []),
            "reasoning": final_verdict.get("reasoning", ""),
            "caveats": final_verdict.get("caveats", []),
        }
        
        if return_trace:
            result["search_trace"] = {
                "steps": [{"step": s["step"], "results_count": s["results_count"]} 
                         for s in search_trace.steps],
                "evidence_validation": evidence_validation,
                "verdict_validation": verdict_validation,
            }
        
        return result
    
    def _generate_verdict_from_exa_results(
        self,
        claim: str,
        evidence_list: List[Dict[str, Any]],
        evidence_validation: Dict[str, Any],
        search_trace: str,
        thread_id: str
    ) -> Dict[str, Any]:
        """
        Generate verdict directly from Exa search results
        
        Note: Exa API returns semantically ranked results, so we don't need
        separate ranking/deciding steps. This method generates a simple verdict
        based on evidence quality and quantity.
        
        Ranker and Decider are kept in the codebase for other search tools.
        """
        if not evidence_list:
            return {
                "verdict": "unverified",
                "confidence": 0.0,
                "evidence_summary": "未找到相关证据",
                "key_sources": [],
                "reasoning": "未找到任何相关证据来验证此主张",
                "caveats": ["未找到任何证据来源"]
            }
        
        # Count sources by tier
        official_count = 0
        news_wire_count = 0
        other_count = 0
        
        # Get domains from sources_config (supports new dict format)
        official_domains = []
        official_config = self.sources_config.get("official", {}).get("domains", [])
        for domain in official_config:
            if isinstance(domain, dict):
                official_domains.append(domain.get("url", ""))
            elif isinstance(domain, str):
                official_domains.append(domain)
        
        news_wire_domains = []
        news_wire_config = self.sources_config.get("news_wire", {}).get("domains", [])
        for domain in news_wire_config:
            if isinstance(domain, dict):
                news_wire_domains.append(domain.get("url", ""))
            elif isinstance(domain, str):
                news_wire_domains.append(domain)
        
        key_sources = []
        for evidence in evidence_list[:5]:  # Top 5 from Exa (already ranked)
            url = evidence.get("url", "")
            tier = "other"
            
            # Determine tier
            for domain in official_domains:
                if domain in url:
                    tier = "official"
                    official_count += 1
                    break
            else:
                for domain in news_wire_domains:
                    if domain in url:
                        tier = "news_wire"
                        news_wire_count += 1
                        break
                else:
                    other_count += 1
            
            key_sources.append({
                "url": url,
                "title": evidence.get("title", "No title"),
                "quote": evidence.get("snippet", "")[:200] if evidence.get("snippet") else "",
                "tier": tier
            })
        
        # Determine verdict based on evidence quality
        high_tier_count = official_count + news_wire_count
        total_count = len(evidence_list)
        
        # Verdict logic:
        # - Supported: ≥2 official/news_wire sources OR 1 official source
        # - Unverified: <2 high-tier sources, but has some evidence
        # - Contradicted: Need to check for debunking (future enhancement)
        # - Disputed: Need to check for conflicting evidence (future enhancement)
        
        if official_count >= 1 or high_tier_count >= 2:
            verdict = "supported"
            confidence = min(0.9, 0.5 + (high_tier_count * 0.15) + (official_count * 0.1))
            evidence_summary = f"找到{high_tier_count}个高可信度来源（official: {official_count}, news_wire: {news_wire_count}）"
            reasoning = f"找到{high_tier_count}个高可信度来源支持此主张，其中{official_count}个为官方来源"
        elif total_count >= 3:
            verdict = "unverified"
            confidence = 0.4
            evidence_summary = f"找到{total_count}个来源，但高可信度来源不足"
            reasoning = f"找到{total_count}个相关来源，但高可信度来源（official/news_wire）不足，无法充分验证"
        else:
            verdict = "unverified"
            confidence = 0.2
            evidence_summary = f"仅找到{total_count}个来源"
            reasoning = f"仅找到{total_count}个相关来源，证据不足"
        
        # Add caveats based on validation issues
        caveats = []
        if evidence_validation.get("issues"):
            caveats.extend(evidence_validation["issues"])
        
        return {
            "verdict": verdict,
            "confidence": round(confidence, 2),
            "evidence_summary": evidence_summary,
            "key_sources": key_sources[:3],  # Top 3 sources
            "reasoning": reasoning,
            "caveats": caveats
        }
    
    def _calculate_overall_credibility(self, results: List[Dict[str, Any]]) -> float:
        """Calculate overall credibility score"""
        if not results:
            return 0.0
        
        # Weight by verdict type
        verdict_weights = {
            "supported": 1.0,
            "unverified": 0.5,
            "disputed": 0.3,
            "contradicted": 0.0
        }
        
        total_score = 0.0
        for result in results:
            verdict = result.get("verdict", "unverified")
            confidence = result.get("confidence", 0)
            
            # Score = verdict_weight * confidence
            score = verdict_weights.get(verdict, 0.5) * confidence
            total_score += score
        
        # Average score
        overall = total_score / len(results)
        return round(overall, 2)
    
    def _aggregate_traces(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Aggregate search traces from all claims"""
        traces = []
        for i, result in enumerate(results, 1):
            if "search_trace" in result:
                traces.append({
                    "claim_index": i,
                    "claim": result["claim"][:80],
                    "trace": result["search_trace"]
                })
        return traces
    
    def _generate_request_id(self) -> str:
        """Generate unique request ID"""
        import uuid
        return str(uuid.uuid4())


def create_agent() -> FactCheckAgent:
    """Factory function to create FactCheckAgent"""
    return FactCheckAgent()

