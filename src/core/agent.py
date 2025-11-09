"""Main Agent: Orchestrates the fact-checking workflow."""

from __future__ import annotations

import json
import time
import uuid
from typing import Any, Dict, List, Optional

from langchain_openai import AzureChatOpenAI
from langgraph.graph import END, START, StateGraph
from loguru import logger

from src.config.settings import get_settings, setup_langsmith, setup_logging
from src.core.guard import create_guard
from src.core.planner import create_planner
from src.core.ranker import create_ranker
from src.core.decider import create_decider
from src.core.searcher import create_searcher, SearchTrace
from src.core.state import ClaimVerificationState


class FactCheckAgent:
    """Main agent orchestrating the fact-checking workflow."""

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
        with open(self.settings.sources_config_path, "r", encoding="utf-8") as f:
            self.sources_config = json.load(f)

        # Initialize components
        self.planner = create_planner(self.llm)
        self.searcher = create_searcher(self.llm, self.sources_config)
        self.ranker = create_ranker(self.llm, self.sources_config)
        self.decider = create_decider(self.llm)
        self.guard = create_guard(self.sources_config)

        # Compile LangGraph for per-claim verification
        self.claim_graph = self._build_claim_graph()

    def verify(
        self,
        input_text: str,
        depth: str = "standard",
        return_trace: bool = False,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Verify claims in input text.

        Args:
            input_text: News article or text to fact-check.
            depth: Search depth - "quick", "standard", or "deep".
            return_trace: Whether to include detailed search trace.

        Returns:
            Verification result with claims, verdicts, and metadata.
        """
        start_time = time.time()
        thread_id = thread_id or str(uuid.uuid4())

        logger.bind(component="agent", thread_id=thread_id).info(
            "Starting verification (depth={}, return_trace={})", depth, return_trace
        )

        # Step 1: Extract claims
        logger.bind(component="agent", thread_id=thread_id).info(
            "📋 Step 1: Extracting claims..."
        )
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
                "search_trace": [],
            }
        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Found {} verifiable claims", len(claims)
        )
        logger.bind(component="agent", thread_id=thread_id).debug(
            "Claims detail: {}", claims
        )

        # Step 2: Prioritize claims
        prioritized_claims = self.planner.prioritize_claims(claims)

        # Process each claim through the LangGraph
        claim_results: List[Dict[str, Any]] = []
        for index, claim_info in enumerate(prioritized_claims, 1):
            logger.bind(component="agent", thread_id=thread_id).info(
                "🔍 Processing claim {}/{}", index, len(prioritized_claims)
            )
            logger.bind(component="agent", thread_id=thread_id).debug(
                "Claim preview: {}", claim_info["claim"][:120]
            )
            claim_result = self._run_claim_graph(
                claim_info=claim_info,
                depth=depth,
                return_trace=return_trace,
                thread_id=thread_id,
            )
            claim_results.append(claim_result)

        overall_credibility = self._calculate_overall_credibility(claim_results)
        processing_time = time.time() - start_time

        logger.bind(component="agent", thread_id=thread_id).info(
            "Verification completed in {:.2f}s (overall_credibility={:.2f})",
            processing_time,
            overall_credibility,
        )

        metadata = {
            "depth": depth,
            "claims_analyzed": len(claim_results),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "thread_id": thread_id,
        }

        return {
            "request_id": self._generate_request_id(),
            "processing_time": processing_time,
            "overall_credibility": overall_credibility,
            "claims": claim_results,
            "search_trace": []
            if not return_trace
            else self._aggregate_traces(claim_results),
            "metadata": metadata,
            "thread_id": thread_id,
        }

    def _run_claim_graph(
        self,
        claim_info: Dict[str, Any],
        depth: str,
        return_trace: bool,
        thread_id: str,
    ) -> Dict[str, Any]:
        """Execute the LangGraph workflow for a single claim."""
        initial_state: ClaimVerificationState = {
            "claim": claim_info,
            "depth": depth,
            "return_trace": return_trace,
            "thread_id": thread_id,
        }

        final_state = self.claim_graph.invoke(initial_state)
        claim_text = claim_info["claim"]
        final_verdict = final_state.get("final_verdict", {})

        result = {
            "claim": claim_text,
            "verdict": final_verdict.get("verdict", "unverified"),
            "confidence": final_verdict.get("confidence", 0.0),
            "evidence_summary": final_verdict.get("evidence_summary", ""),
            "key_sources": final_verdict.get("key_sources", []),
            "reasoning": final_verdict.get("reasoning", ""),
            "caveats": final_verdict.get("caveats", []),
        }

        if return_trace and final_state.get("trace_payload"):
            trace_payload = final_state["trace_payload"]
            result["search_trace"] = {
                "steps": trace_payload.get("steps", []),
                "evidence_validation": trace_payload.get("evidence_validation"),
                "verdict_validation": trace_payload.get("verdict_validation"),
            }

        return result

    def _build_claim_graph(self):
        """Compile a LangGraph that verifies a single claim."""
        graph = StateGraph(ClaimVerificationState)
        graph.add_node("initialize_search", self._initialize_search_node)
        graph.add_node("execute_search_step", self._execute_search_step_node)
        graph.add_node("evaluate_search", self._evaluate_search_progress_node)
        graph.add_node("finalize_search", self._finalize_search_node)
        graph.add_node("validate_evidence", self._validate_evidence_node)
        graph.add_node("generate_verdict", self._generate_verdict_node)
        graph.add_node("finalize_verdict", self._finalize_verdict_node)

        graph.add_edge(START, "initialize_search")
        graph.add_edge("initialize_search", "execute_search_step")
        graph.add_edge("execute_search_step", "evaluate_search")
        graph.add_conditional_edges(
            "evaluate_search",
            self._decide_search_next_action,
            {"continue": "execute_search_step", "finalize": "finalize_search"},
        )
        graph.add_edge("finalize_search", "validate_evidence")
        graph.add_edge("validate_evidence", "generate_verdict")
        graph.add_edge("generate_verdict", "finalize_verdict")
        graph.add_edge("finalize_verdict", END)

        return graph.compile()

    # LangGraph nodes -----------------------------------------------------
    def _initialize_search_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Prepare search plan and tracking structures."""
        depth = state["depth"]
        search_plan = self.searcher.build_search_plan(depth)
        trace = SearchTrace()
        trace_payload = {"steps": []} if state.get("return_trace") else None

        return {
            "search_plan": search_plan,
            "search_step_index": 0,
            "aggregated_evidence": [],
            "last_step_evidence": [],
            "search_trace": trace,
            "trace_payload": trace_payload,
            "evidence_stats": {"total": 0, "high_tier": 0},
        }

    def _execute_search_step_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Execute the current search step and aggregate evidence."""
        plan = state.get("search_plan", [])
        step_index = state.get("search_step_index", 0)
        if step_index >= len(plan):
            return {}

        step_name = plan[step_index]
        step_label = self._step_label(step_name)
        thread_id = state["thread_id"]
        claim_info = state["claim"]
        aggregated = state.get("aggregated_evidence", [])
        config = self._determine_search_config(
            step_name, aggregated, state["depth"]
        )
        trace: SearchTrace = state.get("search_trace") or SearchTrace()

        logger.bind(component="agent", thread_id=thread_id).info(
            "🔎 Search step %s (config=%s)", step_label, config
        )

        new_evidence = self._invoke_search_step(
            step_name=step_name,
            claim_info=claim_info,
            aggregated_evidence=aggregated,
            config=config,
            trace=trace,
            thread_id=thread_id,
        )

        merged_evidence = self.searcher._merge_evidence_lists(
            aggregated, new_evidence
        )
        evidence_stats = self._calculate_evidence_stats(merged_evidence)

        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Step %s returned %d items (total=%d, high-tier=%d)",
            step_label,
            len(new_evidence),
            evidence_stats["total"],
            evidence_stats["high_tier"],
        )

        trace_payload = state.get("trace_payload")
        if trace_payload is not None:
            steps = trace_payload.setdefault("steps", [])
            steps.append({"step": step_label, "results_count": len(new_evidence)})

        return {
            "aggregated_evidence": merged_evidence,
            "last_step_evidence": new_evidence,
            "search_step_index": step_index + 1,
            "search_trace": trace,
            "trace_payload": trace_payload,
            "evidence_stats": evidence_stats,
        }

    def _evaluate_search_progress_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Decide whether additional search steps are required."""
        plan = state.get("search_plan", [])
        step_index = state.get("search_step_index", 0)
        aggregated = state.get("aggregated_evidence", [])

        sufficient = self.searcher.has_sufficient_evidence(aggregated)
        has_more_steps = step_index < len(plan)
        allow_early_stop = state.get("depth") != "deep"
        should_continue = has_more_steps and (not sufficient or not allow_early_stop)

        thread_id = state["thread_id"]
        logger.bind(component="agent", thread_id=thread_id).info(
            "⚖️ Search evaluation: sufficient=%s, has_more_steps=%s, continue=%s",
            sufficient,
            has_more_steps,
            should_continue,
        )

        return {
            "should_continue_search": should_continue,
            "sufficient_evidence": sufficient,
        }

    def _decide_search_next_action(
        self, state: ClaimVerificationState
    ) -> str:
        """Routing function for conditional search edges."""
        return "continue" if state.get("should_continue_search") else "finalize"

    def _finalize_search_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Finalize search results before validation."""
        aggregated = state.get("aggregated_evidence", [])
        trace = state.get("search_trace")
        plan = state.get("search_plan", [])
        step_index = state.get("search_step_index", 0)
        depth = state.get("depth")

        early_stop = step_index < len(plan) and depth != "deep"

        trace_payload = state.get("trace_payload")
        if trace_payload is not None:
            metadata = trace_payload.setdefault("metadata", {})
            metadata.update(
                {
                    "steps_completed": step_index,
                    "planned_steps": len(plan),
                    "early_stop": early_stop,
                }
            )

        search_result = {
            "evidence": aggregated,
            "trace": trace,
            "early_stop": early_stop,
        }

        return {
            "search_result": search_result,
            "evidence_list": aggregated,
            "search_trace": trace,
            "trace_payload": trace_payload,
        }

    def _validate_evidence_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Validate evidence quality and compliance."""
        evidence_list = state.get("evidence_list", [])
        thread_id = state["thread_id"]

        logger.bind(component="agent", thread_id=thread_id).info(
            "🛡️ Validating evidence quality..."
        )
        evidence_validation = self.guard.validate_evidence(
            evidence_list, thread_id=thread_id
        )
        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Evidence validation: {} (issues={})",
            evidence_validation.get("reason"),
            evidence_validation.get("issues"),
        )

        trace_payload = state.get("trace_payload")
        if state.get("return_trace"):
            merged_payload = dict(trace_payload or {})
            merged_payload["evidence_validation"] = evidence_validation
        else:
            merged_payload = trace_payload

        return {
            "evidence_validation": evidence_validation,
            "trace_payload": merged_payload,
        }

    def _generate_verdict_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Generate preliminary verdict from evidence."""
        claim_info = state["claim"]
        claim_text = claim_info["claim"]
        evidence_list = state.get("evidence_list", [])
        evidence_validation = state.get("evidence_validation", {})
        thread_id = state["thread_id"]
        search_trace = state.get("search_trace")

        logger.bind(component="agent", thread_id=thread_id).info(
            "⚖️ Generating verdict from evidence..."
        )
        search_summary = ""
        if search_trace and hasattr(search_trace, "get_summary"):
            search_summary = search_trace.get_summary()

        ranked_evidence: List[Dict[str, Any]] = []
        verdict_strategy = "direct_weighted"

        if self._should_use_ranker(
            evidence_list, state.get("evidence_stats", {})
        ):
            ranked_evidence = self.ranker.rank_evidence(
                claim=claim_text,
                key_elements=claim_info.get("key_elements", {}),
                evidence_list=evidence_list,
                thread_id=thread_id,
            )
            if ranked_evidence:
                verdict_strategy = "ranker_decider"
                preliminary_verdict = self.decider.decide(
                    claim=claim_text,
                    top_evidence=ranked_evidence,
                    search_trace=search_summary,
                    thread_id=thread_id,
                )
            else:
                preliminary_verdict = self._generate_verdict_from_exa_results(
                    claim=claim_text,
                    evidence_list=evidence_list,
                    evidence_validation=evidence_validation,
                    search_trace=search_summary,
                    thread_id=thread_id,
                )
        else:
            preliminary_verdict = self._generate_verdict_from_exa_results(
                claim=claim_text,
                evidence_list=evidence_list,
                evidence_validation=evidence_validation,
                search_trace=search_summary,
                thread_id=thread_id,
            )

        trace_payload = state.get("trace_payload")
        if trace_payload is not None:
            trace_payload["verdict_strategy"] = verdict_strategy

        return {
            "preliminary_verdict": preliminary_verdict,
            "ranked_evidence": ranked_evidence,
            "trace_payload": trace_payload,
        }

    def _finalize_verdict_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Validate and finalize the verdict."""
        preliminary_verdict = state.get("preliminary_verdict", {})
        evidence_list = state.get("evidence_list", [])
        evidence_validation = state.get("evidence_validation", {})
        thread_id = state["thread_id"]

        logger.bind(component="agent", thread_id=thread_id).info(
            "🔒 Validating verdict..."
        )
        verdict_validation = self.guard.validate_verdict(
            preliminary_verdict, evidence_list, thread_id=thread_id
        )

        final_verdict = self.guard.enforce_minimum_standards(
            preliminary_verdict,
            evidence_validation,
            thread_id=thread_id,
        )

        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Verdict: {} (confidence={:.2f})",
            final_verdict.get("verdict"),
            final_verdict.get("confidence", 0.0),
        )
        logger.bind(component="agent", thread_id=thread_id).debug(
            "Verdict details: {}", final_verdict
        )

        trace_payload = state.get("trace_payload")
        if state.get("return_trace"):
            merged_payload = dict(trace_payload or {})
            merged_payload["verdict_validation"] = verdict_validation
        else:
            merged_payload = trace_payload

        return {
            "final_verdict": final_verdict,
            "trace_payload": merged_payload,
        }

    def _invoke_search_step(
        self,
        step_name: str,
        claim_info: Dict[str, Any],
        aggregated_evidence: List[Dict[str, Any]],
        config: Dict[str, Any],
        trace: SearchTrace,
        thread_id: str,
    ) -> List[Dict[str, Any]]:
        """Delegate search execution for a specific step with agent-tuned config."""
        claim_text = claim_info["claim"]
        key_elements = claim_info.get("key_elements", {})

        if step_name == self.searcher.STEP_WHITELIST:
            return self.searcher.whitelist_search(
                claim=claim_text,
                key_elements=key_elements,
                num_results=config.get("num_results", 10),
                trace=trace,
            )
        if step_name == self.searcher.STEP_TIMELINE:
            return self.searcher.timeline_backtrack_search(
                claim=claim_text,
                previous_evidence=aggregated_evidence,
                max_articles=config.get("max_articles", 3),
                trace=trace,
                thread_id=thread_id,
            )
        if step_name == self.searcher.STEP_OFFICIAL:
            return self.searcher.official_document_search(
                claim=claim_text,
                num_results=config.get("num_results", 5),
                trace=trace,
            )
        if step_name == self.searcher.STEP_CROSS_VALIDATION:
            return self.searcher.cross_validation_search(
                claim=claim_text,
                key_elements=key_elements,
                num_results=config.get("num_results", 5),
                max_variations=config.get("max_variations", 2),
                trace=trace,
            )
        if step_name == self.searcher.STEP_REVERSE:
            return self.searcher.reverse_verification_search(
                claim=claim_text,
                num_results=config.get("num_results", 3),
                trace=trace,
            )

        raise ValueError(f"Unknown search step: {step_name}")

    def _determine_search_config(
        self,
        step_name: str,
        aggregated_evidence: List[Dict[str, Any]],
        depth: str,
    ) -> Dict[str, Any]:
        """Choose tool parameters based on current evidence quality."""
        high_tier = self.searcher.count_high_tier_sources(aggregated_evidence)
        config: Dict[str, Any] = {}

        if step_name == self.searcher.STEP_WHITELIST:
            config["num_results"] = 12 if high_tier == 0 else 8
        elif step_name == self.searcher.STEP_TIMELINE:
            config["max_articles"] = 4 if depth == "deep" and high_tier == 0 else 3
        elif step_name == self.searcher.STEP_OFFICIAL:
            config["num_results"] = 6 if high_tier < 1 else 4
        elif step_name == self.searcher.STEP_CROSS_VALIDATION:
            config["num_results"] = 8 if high_tier < 2 else 5
            config["max_variations"] = 3 if depth == "deep" else 2
        elif step_name == self.searcher.STEP_REVERSE:
            config["num_results"] = 4 if depth == "deep" else 3

        return config

    def _step_label(self, step_name: str) -> str:
        """Human-readable label for logging and traces."""
        mapping = {
            self.searcher.STEP_WHITELIST: "Whitelist Priority",
            self.searcher.STEP_TIMELINE: "Timeline Backtrack",
            self.searcher.STEP_OFFICIAL: "Official Documents",
            self.searcher.STEP_CROSS_VALIDATION: "Cross Validation",
            self.searcher.STEP_REVERSE: "Reverse Verification",
        }
        return mapping.get(step_name, step_name)

    def _calculate_evidence_stats(
        self, evidence: List[Dict[str, Any]]
    ) -> Dict[str, int]:
        """Summarize evidence quality for downstream decisions."""
        return {
            "total": len(evidence),
            "high_tier": self.searcher.count_high_tier_sources(evidence),
        }

    def _should_use_ranker(
        self,
        evidence_list: List[Dict[str, Any]],
        evidence_stats: Dict[str, Any],
    ) -> bool:
        """Determine whether to invoke ranker + decider pipeline."""
        if not evidence_list:
            return False
        high_tier = evidence_stats.get("high_tier", 0) if evidence_stats else 0
        return len(evidence_list) >= 5 or high_tier >= 3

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
        """Generate unique request ID."""
        return str(uuid.uuid4())


def create_agent() -> FactCheckAgent:
    """Factory function to create FactCheckAgent"""
    return FactCheckAgent()

