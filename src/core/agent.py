"""Main Agent: Orchestrates the fact-checking workflow"""

import json
import time
import uuid
from typing import Dict, Any, List, Optional
from langchain_openai import AzureChatOpenAI

from src.config.settings import get_settings, setup_langsmith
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
        
        # Step 1: Extract claims
        print("📋 Step 1: Extracting claims...")
        claims = self.planner.extract_claims(input_text, thread_id=thread_id)
        
        if not claims:
            return {
                "request_id": self._generate_request_id(),
                "processing_time": time.time() - start_time,
                "overall_credibility": 0.0,
                "claims": [],
                "message": "No verifiable claims found in input text",
                "search_trace": []
            }
        
        print(f"✓ Found {len(claims)} verifiable claims")
        
        # Step 2: Prioritize claims
        prioritized_claims = self.planner.prioritize_claims(claims)
        
        # Process each claim
        results = []
        for i, claim_info in enumerate(prioritized_claims, 1):
            print(f"\n🔍 Processing claim {i}/{len(prioritized_claims)}")
            print(f"   Claim: {claim_info['claim'][:80]}...")
            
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
        
        metadata = {
            "depth": depth,
            "claims_analyzed": len(results),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "thread_id": thread_id
        }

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
        
        # Step 2: Search for evidence
        print("   🔎 Searching for evidence...")
        search_result = self.searcher.search(
            claim=claim_text,
            key_elements=key_elements,
            depth=depth,
            thread_id=thread_id
        )
        
        evidence_list = search_result["evidence"]
        search_trace = search_result["trace"]
        
        print(f"   ✓ Found {len(evidence_list)} evidence items")
        
        # Step 3: Validate evidence
        print("   🛡️ Validating evidence quality...")
        evidence_validation = self.guard.validate_evidence(evidence_list)
        print(f"   ✓ Validation: {evidence_validation['reason']}")
        
        # Step 4: Rank evidence
        print("   📊 Ranking evidence...")
        ranked_evidence = self.ranker.rank_evidence(
            claim=claim_text,
            key_elements=key_elements,
            evidence_list=evidence_list,
            thread_id=thread_id
        )
        print(f"   ✓ Top {len(ranked_evidence)} evidence ranked")
        
        # Step 5: Make verdict
        print("   ⚖️ Making verdict...")
        verdict = self.decider.decide(
            claim=claim_text,
            top_evidence=ranked_evidence,
            search_trace=search_trace.get_summary(),
            thread_id=thread_id
        )
        
        # Step 6: Validate verdict
        print("   🔒 Validating verdict...")
        verdict_validation = self.guard.validate_verdict(verdict, ranked_evidence)
        
        # Step 7: Enforce standards (may modify verdict)
        final_verdict = self.guard.enforce_minimum_standards(
            verdict,
            evidence_validation
        )
        
        print(f"   ✓ Verdict: {final_verdict['verdict']} (confidence: {final_verdict['confidence']:.2f})")
        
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

