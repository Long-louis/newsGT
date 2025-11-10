"""Main Agent: Orchestrates the fact-checking workflow."""

from __future__ import annotations

import json
import re
import time
import uuid
import math  # <-- 新增导入
import re    # <-- 确保这个也存在
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Set
from urllib.parse import urlparse

import dateparser
from langchain_openai import AzureChatOpenAI
from langgraph.graph import END, START, StateGraph
from loguru import logger

from src.config.prompts import (
    get_result_quality_evaluation_prompt,
    get_source_assessment_prompt,
    get_search_evaluation_prompt,
    get_verdict_debate_prompt,
)
from src.config.settings import get_settings, setup_langsmith, setup_logging
from src.core.guard import create_guard
from src.core.claim_initializer import create_claim_initializer
from src.core.planner import create_planner
from src.core.ranker import create_ranker
from src.core.decider import create_decider
from src.core.search_plan import create_search_planner
from src.core.searcher import create_searcher, SearchTrace
from src.core.state import ClaimVerificationState
from src.core.models import ClaimFingerprint, EvidenceCard, SearchPlanStep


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
        self.sources_config_path = self.settings.sources_config_path
        with open(self.sources_config_path, "r", encoding="utf-8") as f:
            self.sources_config = json.load(f)
        if "reputation_scores" not in self.sources_config:
            self.sources_config["reputation_scores"] = {}
        # Initialize components
        self.planner = create_planner(self.llm)
        self.searcher = create_searcher(
            self.llm,
            self.sources_config,
            enable_mindspider=self.settings.enable_mindspider,
        )
        self.ranker = create_ranker(self.llm, self.sources_config)
        self.decider = create_decider(self.llm)
        self.guard = create_guard(self.sources_config)
        self.claim_initializer = create_claim_initializer(self.llm)
        self.search_planner = create_search_planner(
            self.llm, enable_mindspider=self.settings.enable_mindspider
        )

        # Compile LangGraph for per-claim verification
        self.claim_graph = self._build_claim_graph()

    def get_claim_graph(self) -> StateGraph:
        """Expose the compiled LangGraph for debugging tools (e.g., LangGraph Studio)."""
        return self.claim_graph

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
        graph.add_node("initialize_claim", self._initialize_claim_node)
        graph.add_node("plan_search", self._plan_search_node)
        graph.add_node("execute_search", self._execute_search_node)
        graph.add_node("evaluate_results", self._evaluate_results_node)
        graph.add_node("finalize_search", self._finalize_search_node)
        # new
        graph.add_node("cluster_evidence", self._cluster_evidence_node)
        graph.add_node("evaluate_clusters", self._evaluate_clusters_node)
        graph.add_node("update_source_reputation", self._update_source_reputation_node)

        graph.add_node("validate_evidence", self._validate_evidence_node)
        graph.add_node("generate_verdict", self._generate_verdict_node)
        graph.add_node("finalize_verdict", self._finalize_verdict_node)

        graph.add_edge(START, "initialize_claim")
        graph.add_conditional_edges(
            "initialize_claim",
            self._route_after_initialize,
            {"search": "plan_search", "finalize": "finalize_verdict"},
        )
        graph.add_edge("plan_search", "execute_search")
        graph.add_edge("execute_search", "evaluate_results")
        graph.add_conditional_edges(
            "evaluate_results",
            self._route_after_evaluate,
            {"continue": "execute_search", "expand": "plan_search", "finalize": "finalize_search"},
        )
        # graph.add_edge("finalize_search", "validate_evidence")

        graph.add_edge("finalize_search", "cluster_evidence")
        graph.add_edge("cluster_evidence", "evaluate_clusters")
        graph.add_edge("evaluate_clusters", "validate_evidence")

        graph.add_conditional_edges(
            "validate_evidence",
            self._route_after_validation,
            {"proceed": "generate_verdict", "retry": "plan_search", "fail": "finalize_verdict"},
        )
        # graph.add_edge("generate_verdict", "finalize_verdict")
        graph.add_edge("generate_verdict", "update_source_reputation")
        graph.add_edge("update_source_reputation", "finalize_verdict")
        graph.add_edge("finalize_verdict", END)

        return graph.compile()

    # LangGraph nodes -----------------------------------------------------
    def _initialize_claim_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Normalize claim fingerprints and budget search rounds."""
        thread_id = state["thread_id"]
        claim_info = state["claim"]
        depth = state["depth"]

        logger.bind(component="agent", thread_id=thread_id).info(
            "🧾 Initializing claim fingerprint..."
        )
        initializer_updates = self.claim_initializer.initialize(
            claim_info, depth, thread_id
        )

        if state.get("return_trace"):
            initializer_updates.setdefault("trace_payload", {"steps": []})

        fingerprint = initializer_updates.get("fingerprint")
        logger.bind(component="agent", thread_id=thread_id).debug(
            "Claim fingerprint: {}", fingerprint
        )

        if initializer_updates.get("needs_human_review"):
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Claim flagged for human review during initialization"
            )

        return initializer_updates

    def _route_after_initialize(
        self, state: ClaimVerificationState
    ) -> str:
        return "finalize" if state.get("needs_human_review") else "search"

    def _plan_search_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Let the LLM propose a constrained search plan."""
        fingerprint = state.get("fingerprint")
        if fingerprint is None:
            claim_text = state["claim"].get("claim", "")
            fingerprint = ClaimFingerprint(text=claim_text)
        depth = state["depth"]
        thread_id = state["thread_id"]

        decision_history = state.get("decision_history", [])
        plan_steps = self.search_planner.build_plan(
            fingerprint=fingerprint,
            depth=depth,
            search_round=state.get("search_round", 0),
            decision_history=decision_history,
            thread_id=thread_id,
        )

        trace = state.get("search_trace") or SearchTrace()
        trace_payload = state.get("trace_payload")
        if state.get("return_trace"):
            if trace_payload is None:
                trace_payload = {"steps": []}
            else:
                trace_payload.setdefault("steps", [])
        else:
            trace_payload = None

        if trace_payload is not None:
            trace_payload["plan"] = [
                {
                    "tool": step.tool,
                    "query": step.query,
                    "rationale": step.rationale,
                }
                for step in plan_steps
            ]

        logger.bind(component="agent", thread_id=thread_id).info(
            "🧠 Planned %d search steps", len(plan_steps)
        )

        updated_history = list(decision_history)
        summary = "plan:" + "|".join(step.tool for step in plan_steps) if plan_steps else "plan:none"
        updated_history.append(summary)

        return {
            "search_plan_steps": plan_steps,
            "search_plan": [step.tool for step in plan_steps],
            "search_step_index": 0,
            "search_trace": trace,
            "trace_payload": trace_payload,
            "decision_history": updated_history,
        }

    def _execute_search_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Execute planned search steps with dynamic source assessment."""
        plan_steps = state.get("search_plan_steps", [])
        step_index = state.get("search_step_index", 0)
        thread_id = state["thread_id"]

        if not plan_steps:
            logger.bind(component="agent", thread_id=thread_id).info(
                "No planned search steps available; skipping execution"
            )
            return {
                "new_evidence_cards": [],
                "search_errors": [],
                "last_step_evidence": [],
            }

        if step_index >= len(plan_steps):
            return {
                "new_evidence_cards": [],
                "search_errors": [],
                "last_step_evidence": [],
            }

        batch_steps = plan_steps[step_index : step_index + 3]
        logger.bind(component="agent", thread_id=thread_id).info(
            "🚀 Executing search batch (%d total remaining, running %d steps)",
            len(plan_steps) - step_index,
            len(batch_steps),
        )

        aggregated_evidence = state.get("aggregated_evidence", [])
        new_evidence: List[Dict[str, Any]] = []
        new_cards: List[EvidenceCard] = []
        search_errors: List[str] = list(state.get("search_errors", []))
        trace: SearchTrace = state.get("search_trace") or SearchTrace()
        trace_payload = state.get("trace_payload")
        claim_info = state["claim"]
        key_elements = claim_info.get("key_elements", {})
        fingerprint = state.get("fingerprint")
        depth = state["depth"]

        dynamic_trusted = self._merge_dynamic_domains(
            state.get("dynamic_trusted_domains", []),
            [],
        )
        dynamic_trusted_set = set(dynamic_trusted)
        source_assessment_notes = list(state.get("source_assessment_notes", []))

        def apply_step_result(
            plan_step: SearchPlanStep,
            evidence: List[Dict[str, Any]],
            trace_info: Dict[str, Any],
        ) -> None:
            new_evidence.extend(evidence)
            step_cards = self._to_evidence_cards(
                evidence,
                plan_step.tool,
                dynamic_trusted_set,
            )
            if trace_info.get("assessment"):
                for card in step_cards:
                    card.metadata.setdefault("source_assessment", trace_info["assessment"])
            new_cards.extend(step_cards)

            if trace_payload is not None:
                steps = trace_payload.setdefault("steps", [])
                step_entry = {
                    "step": trace_info.get(
                        "step_label", self._step_label(plan_step.tool)
                    ),
                    "query": trace_info.get("query", plan_step.query),
                    "results_count": trace_info.get("results_count", 0),
                    "error": trace_info.get("error"),
                }
                if trace_info.get("assessment"):
                    step_entry["source_assessment"] = trace_info["assessment"]
                if trace_info.get("filter_mode"):
                    step_entry["filter_mode"] = trace_info["filter_mode"]
                if trace_info.get("dynamic_domains"):
                    step_entry["dynamic_domains"] = trace_info["dynamic_domains"]
                steps.append(step_entry)

            metadata = {"rationale": plan_step.rationale}
            if trace_info.get("assessment"):
                metadata["source_assessment"] = trace_info["assessment"]
            if trace_info.get("filter_mode"):
                metadata["filter_mode"] = trace_info["filter_mode"]
            if trace_info.get("error"):
                error_message = f"{plan_step.tool}:{trace_info['error']}"
                search_errors.append(error_message)
                metadata["error"] = trace_info["error"]
            if trace_info.get("duration") is not None:
                metadata["duration"] = trace_info["duration"]

            trace.add_step(
                trace_info.get("step_label", self._step_label(plan_step.tool)),
                trace_info.get("query", plan_step.query),
                evidence,
                metadata,
            )

        remaining_steps = batch_steps

        if (
            batch_steps
            and step_index == 0
            and state.get("search_round", 0) == 0
            and batch_steps[0].tool == "exa_search"
        ):
            first_step = batch_steps[0]
            try:
                evidence, trace_info = self._run_planned_step(
                    first_step,
                    claim_info,
                    key_elements,
                    fingerprint,
                    depth,
                    thread_id,
                    dynamic_trusted,
                    True,
                )
            except Exception as error:  # pragma: no cover - unexpected runtime failure
                trace_info = {
                    "step_label": self._step_label(first_step.tool),
                    "query": first_step.query,
                    "results_count": 0,
                    "error": str(error),
                }
                evidence = []

            if evidence:
                assessment = self._assess_open_search_results(
                    claim_info=claim_info,
                    evidence=evidence,
                    existing_trusted=dynamic_trusted,
                    thread_id=thread_id,
                )
                if assessment:
                    trusted_domains = [
                        entry.get("domain")
                        for entry in assessment.get("trusted_domains", [])
                        if isinstance(entry, dict)
                    ]
                    dynamic_trusted = self._merge_dynamic_domains(
                        dynamic_trusted, trusted_domains
                    )
                    dynamic_trusted_set = set(dynamic_trusted)
                    summary_assessment = {
                        "trusted": trusted_domains[:5],
                        "saved": assessment.get("saved_domains", [])[:5],
                        "avoid": [
                            entry.get("domain")
                            for entry in assessment.get("avoid_domains", [])[:5]
                            if isinstance(entry, dict)
                        ],
                    }
                    trace_info["assessment"] = summary_assessment
                    source_assessment_notes.append(
                        {
                            "round": state.get("search_round", 0) + 1,
                            "step": self._step_label(first_step.tool),
                            "assessment": summary_assessment,
                        }
                    )

            apply_step_result(first_step, evidence, trace_info)
            remaining_steps = batch_steps[1:]

        if not remaining_steps:
            merged_evidence = self.searcher._merge_evidence_lists(
                aggregated_evidence, new_evidence
            )
            updated_cards = self._merge_evidence_cards(
                state.get("evidence_cards", []), new_cards
            )
            evidence_stats = self._calculate_evidence_stats(
                merged_evidence, dynamic_trusted
            )
            search_round = state.get("search_round", 0) + 1

            updated_history = list(state.get("decision_history", []))
            updated_history.append(f"execute:r{search_round}:new{len(new_cards)}")

            logger.bind(component="agent", thread_id=thread_id).info(
                "✓ Search batch completed (new=%d, total=%d, high-tier=%d)",
                len(new_cards),
                evidence_stats["total"],
                evidence_stats["high_tier"],
            )

            return {
                "aggregated_evidence": merged_evidence,
                "evidence_cards": updated_cards,
                "new_evidence_cards": new_cards,
                "last_step_evidence": new_evidence,
                "search_step_index": step_index + len(batch_steps),
                "search_round": search_round,
                "last_search_timestamp": time.time(),
                "search_errors": search_errors,
                "trace_payload": trace_payload,
                "search_trace": trace,
                "evidence_stats": evidence_stats,
                "decision_history": updated_history,
                "last_new_evidence_count": len(new_cards),
                "dynamic_trusted_domains": dynamic_trusted,
                "source_assessment_notes": source_assessment_notes,
            }

        with ThreadPoolExecutor(max_workers=len(remaining_steps)) as executor:
            futures = [
                (
                    plan_step,
                    executor.submit(
                        self._run_planned_step,
                        plan_step,
                        claim_info,
                        key_elements,
                        fingerprint,
                        depth,
                        thread_id,
                        dynamic_trusted,
                        False,
                    ),
                )
                for plan_step in remaining_steps
            ]

            for plan_step, future in futures:
                try:
                    evidence, trace_info = future.result(timeout=5.0)
                except FuturesTimeoutError:
                    trace_info = {
                        "step_label": self._step_label(plan_step.tool),
                        "query": plan_step.query,
                        "results_count": 0,
                        "error": "timeout",
                        "duration": 5.0,
                    }
                    evidence = []
                except Exception as error:  # pragma: no cover - unexpected thread failure
                    trace_info = {
                        "step_label": self._step_label(plan_step.tool),
                        "query": plan_step.query,
                        "results_count": 0,
                        "error": str(error),
                    }
                    evidence = []

                apply_step_result(plan_step, evidence, trace_info)

        merged_evidence = self.searcher._merge_evidence_lists(
            aggregated_evidence, new_evidence
        )
        updated_cards = self._merge_evidence_cards(
            state.get("evidence_cards", []), new_cards
        )
        evidence_stats = self._calculate_evidence_stats(
            merged_evidence, dynamic_trusted
        )
        search_round = state.get("search_round", 0) + 1

        updated_history = list(state.get("decision_history", []))
        updated_history.append(f"execute:r{search_round}:new{len(new_cards)}")

        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Search batch completed (new=%d, total=%d, high-tier=%d)",
            len(new_cards),
            evidence_stats["total"],
            evidence_stats["high_tier"],
        )

        return {
            "aggregated_evidence": merged_evidence,
            "evidence_cards": updated_cards,
            "new_evidence_cards": new_cards,
            "last_step_evidence": new_evidence,
            "search_step_index": step_index + len(batch_steps),
            "search_round": search_round,
            "last_search_timestamp": time.time(),
            "search_errors": search_errors,
            "trace_payload": trace_payload,
            "search_trace": trace,
            "evidence_stats": evidence_stats,
            "decision_history": updated_history,
            "last_new_evidence_count": len(new_cards),
            "dynamic_trusted_domains": dynamic_trusted,
            "source_assessment_notes": source_assessment_notes,
        }

    def _run_planned_step(
        self,
        plan_step: SearchPlanStep,
        claim_info: Dict[str, Any],
        key_elements: Dict[str, Any],
        fingerprint: Optional[ClaimFingerprint],
        depth: str,
        thread_id: str,
        dynamic_domains: Optional[List[str]],
        is_open_search: bool,
    ) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Execute a planned search step synchronously."""
        start_time = time.perf_counter()
        raw_claim = claim_info.get("claim", "") if isinstance(claim_info, dict) else ""
        claim_text = raw_claim.strip() if isinstance(raw_claim, str) else ""
        plan_query = (plan_step.query or "").strip()

        components: List[str] = []
        if claim_text:
            components.append(claim_text)

        if plan_query:
            if not claim_text:
                components.append(plan_query)
            elif not self._is_redundant_keyword_query(claim_text, plan_query):
                components.append(plan_query)

        if not components and plan_query:
            components.append(plan_query)

        base_text = components[0] if components else ""
        if not base_text:
            base_text = plan_query or claim_text
        if plan_step.tool == "exa_search" and base_text:
            if any(self._contains_cjk(part) for part in components):
                translated = self._get_query_translation(
                    claim_info, base_text, target_language="English", thread_id=thread_id
                )
                if translated:
                    components.append(translated)
        elif plan_step.tool == "bocha_search" and base_text:
            if not any(self._contains_cjk(part) for part in components):
                translated = self._get_query_translation(
                    claim_info, base_text, target_language="Chinese", thread_id=thread_id
                )
                if translated:
                    components.append(translated)

        search_query = self._join_query_components(components)

        trace_info = {
            "step_label": self._step_label(plan_step.tool),
            "query": search_query,
            "results_count": 0,
            "error": None,
            "rationale": plan_step.rationale,
        }
        trace_info["filter_mode"] = (
            "open" if plan_step.tool == "exa_search" and is_open_search else "whitelist"
        )
        if dynamic_domains:
            trace_info["dynamic_domains"] = dynamic_domains[:10]

        params = plan_step.parameters or {}
        num_results = params.get("num_results")
        if not isinstance(num_results, int) or num_results <= 0:
            num_results = 10 if plan_step.tool == "exa_search" else 5

        include_domains = self._clean_domains(params.get("include_domains"))
        if is_open_search and plan_step.tool == "exa_search":
            include_domains = None
        time_range = self._clean_time_range(params.get("time_range"))

        logger.bind(component="agent", thread_id=thread_id).debug(
            "Running tool=%s query='%s' domains=%s time_range=%s open_mode=%s",
            plan_step.tool,
            search_query,
            include_domains,
            time_range,
            "open" if plan_step.tool == "exa_search" and is_open_search else "whitelist",
        )

        try:
            if plan_step.tool == "exa_search":
                evidence = self.searcher.whitelist_search(
                    claim=search_query,
                    key_elements=key_elements,
                    source_type=claim_info.get("source_type"),
                    num_results=num_results,
                    include_domains=include_domains,
                    time_range=time_range,
                    trace=None,
                    thread_id=thread_id,
                    enforce_domain_filter=not is_open_search,
                    dynamic_domains=dynamic_domains,
                )
            elif plan_step.tool == "bocha_search":
                evidence = self.searcher.whitelist_search(
                    claim=search_query,
                    key_elements=key_elements,
                    source_type=claim_info.get("source_type"),
                    providers_override=["bocha"],
                    num_results=num_results,
                    include_domains=include_domains,
                    time_range=time_range,
                    trace=None,
                    thread_id=thread_id,
                    dynamic_domains=dynamic_domains,
                )
            elif plan_step.tool == "searx_search":
                evidence = self.searcher.cross_validation_search(
                    claim=plan_step.query or claim_info.get("claim", ""),
                    key_elements=key_elements,
                    num_results=num_results,
                    max_variations=2 if depth != "deep" else 3,
                    include_domains=include_domains,
                    trace=None,
                    thread_id=thread_id,
                )
            elif plan_step.tool == "social_seed":
                evidence = self.searcher.reverse_verification_search(
                    claim=plan_step.query or claim_info.get("claim", ""),
                    num_results=num_results,
                    include_domains=include_domains,
                    trace=None,
                    thread_id=thread_id,
                )
            elif plan_step.tool == "mindspider_search":
                platforms = plan_step.parameters.get("platforms")
                if isinstance(platforms, str):
                    platforms = [platforms]
                evidence = self.searcher.mindspider_sentiment_search(
                    claim=plan_step.query or claim_info.get("claim", ""),
                    key_elements=key_elements,
                    num_results=num_results,
                    platforms=platforms,
                    trace=None,
                    thread_id=thread_id,
                )
            else:
                raise ValueError(f"Unsupported search tool: {plan_step.tool}")

            trace_info["results_count"] = len(evidence)
        except Exception as error:  # pragma: no cover - network failures
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Search plan step '%s' failed: %s", plan_step.tool, error
            )
            trace_info["error"] = str(error)
            evidence = []

        trace_info["duration"] = round(time.perf_counter() - start_time, 2)
        return evidence, trace_info

    @staticmethod
    def _join_query_components(components: List[str]) -> str:
        """Join query components while removing duplicates and blanks."""
        unique: List[str] = []
        for part in components:
            if not isinstance(part, str):
                continue
            cleaned = part.strip()
            if cleaned and cleaned not in unique:
                unique.append(cleaned)
        return " | ".join(unique)

    @classmethod
    def _is_redundant_keyword_query(cls, claim_text: str, plan_query: str) -> bool:
        """Detect whether planner keywords add no new information to the claim text."""
        if not claim_text or not plan_query:
            return False

        normalized_claim = cls._normalize_query_text(claim_text)
        normalized_query = cls._normalize_query_text(plan_query)

        if normalized_query and normalized_claim:
            if normalized_query == normalized_claim:
                return True
            if normalized_query in normalized_claim:
                return True

        claim_lower = claim_text.lower()
        tokens = [
            token.lower()
            for token in cls._tokenize_keywords(plan_query)
            if len(token.strip()) >= 2
        ]
        if tokens and all(token in claim_lower for token in tokens):
            return True

        return False

    @staticmethod
    def _normalize_query_text(text: str) -> str:
        if not text:
            return ""
        parts = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]+", text.lower())
        return "".join(parts)

    @staticmethod
    def _tokenize_keywords(text: str) -> List[str]:
        if not text:
            return []
        return [
            token.strip()
            for token in re.split(r"[\s,;|/]+", text)
            if token and token.strip()
        ]

    @staticmethod
    def _contains_cjk(text: str) -> bool:
        if not text:
            return False
        return bool(re.search(r"[\u4e00-\u9fff]", text))

    def _get_query_translation(
        self,
        claim_info: Dict[str, Any],
        base_text: str,
        target_language: str,
        thread_id: Optional[str],
    ) -> str:
        """Translate base text for query reuse with caching."""
        if not base_text:
            return ""

        normalized_text = base_text.strip()
        if not normalized_text:
            return ""

        translations_cache = claim_info.setdefault("_query_translations", {})
        per_text_cache = translations_cache.setdefault(normalized_text, {})
        language_key = target_language.lower()

        cached = per_text_cache.get(language_key)
        if isinstance(cached, str) and cached.strip():
            return cached

        translated = self._translate_text(normalized_text, target_language, thread_id)
        if translated:
            per_text_cache[language_key] = translated
        return translated

    def _translate_text(
        self, text: str, target_language: str, thread_id: Optional[str]
    ) -> str:
        """Translate text into the specified language using the agent LLM."""
        if not text:
            return ""

        target = target_language.lower()
        if target == "english":
            prompt = (
                "Translate the following text into natural, concise English. "
                "Return only the translated sentence without explanation:\n\n"
                f"{text}"
            )
        elif target in {"chinese", "zh", "simplified_chinese"}:
            prompt = (
                "请将下面的内容翻译成自然、准确的简体中文，直接输出译文，不要附带解释：\n\n"
                f"{text}"
            )
        else:
            return ""

        translator = (
            self.llm.with_config(metadata={"thread_id": thread_id})
            if thread_id
            else self.llm
        )

        try:
            response = translator.invoke(prompt)
            content = getattr(response, "content", "")
        except Exception as error:  # pragma: no cover - LLM failures
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Query translation to %s failed: %s", target_language, error
            )
            return ""

        return self._clean_translation_output(content)

    @staticmethod
    def _clean_translation_output(content: Any) -> str:
        """Clean translation output from potential formatting artifacts."""
        if not isinstance(content, str):
            return ""

        cleaned = content.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 3:
                cleaned = "\n".join(lines[1:-1]).strip()
        if cleaned.startswith(("'", '"')) and cleaned.endswith(("'", '"')):
            cleaned = cleaned[1:-1].strip()
        return cleaned

    def _clean_domains(self, value: Any) -> Optional[List[str]]:
        if not value:
            return None
        items = value if isinstance(value, list) else [value]
        domains = [item.strip() for item in items if isinstance(item, str) and item.strip()]
        return domains or None

    def _clean_time_range(
        self, value: Any
    ) -> Optional[Dict[str, Optional[str]]]:
        if not isinstance(value, dict):
            return None

        def normalize(component: Any) -> Optional[str]:
            if isinstance(component, str):
                candidate = component.strip()
            else:
                candidate = ""
            if not candidate:
                return None
            if re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidate):
                return candidate
            try:
                parsed = dateparser.parse(candidate)
            except Exception:
                parsed = None
            if not parsed:
                return None
            return parsed.strftime("%Y-%m-%d")

        start_str = normalize(value.get("start"))
        end_str = normalize(value.get("end"))

        if not start_str and not end_str:
            return None
        return {"start": start_str, "end": end_str}

    @staticmethod
    def _merge_dynamic_domains(
        existing: Optional[List[str]],
        new_items: Optional[List[str]],
    ) -> List[str]:
        merged: List[str] = []
        seen = set()
        for domain in (existing or []) + (new_items or []):
            normalized = FactCheckAgent._normalize_domain(domain)
            if not normalized or normalized in seen:
                continue
            merged.append(normalized)
            seen.add(normalized)
        return merged

    def _assess_open_search_results(
        self,
        claim_info: Dict[str, Any],
        evidence: List[Dict[str, Any]],
        existing_trusted: List[str],
        thread_id: str,
    ) -> Dict[str, Any]:
        if not evidence:
            return {}

        results_block = self._format_results_for_source_assessment(evidence)
        category_overview = self._summarize_source_categories()
        prompt = get_source_assessment_prompt(
            claim=claim_info.get("claim", ""),
            results_block=results_block,
            category_overview=category_overview,
        )

        llm = self.llm.with_config(metadata={"thread_id": thread_id})
        try:
            response = llm.invoke(prompt)
            content = getattr(response, "content", "").strip()
        except Exception as error:  # pragma: no cover - LLM failures
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Source assessment failed: %s", error
            )
            return {}

        parsed = self._parse_source_assessment_response(content)
        if parsed.get("trusted_domains"):
            saved = self._integrate_trusted_domains(parsed["trusted_domains"])
            if saved:
                parsed["saved_domains"] = saved
        return parsed

    def _format_results_for_source_assessment(
        self,
        evidence: List[Dict[str, Any]],
        limit: int = 8,
    ) -> str:
        lines: List[str] = []
        for idx, item in enumerate(evidence[:limit], 1):
            url = item.get("url", "")
            parsed = urlparse(url) if url else None
            domain = self._normalize_domain(
                (parsed.netloc if parsed else item.get("domain", "")) or ""
            )
            title = (item.get("title") or item.get("headline") or "No title").strip()
            snippet = (item.get("snippet") or item.get("text") or "").strip()
            published = item.get("published_date") or item.get("published") or "Unknown"

            lines.append(f"{idx}. {domain or 'unknown'} | {title[:80]}")
            lines.append(f"   Published: {published}")
            if snippet:
                lines.append(f"   Snippet: {snippet[:180]}")
            if url:
                lines.append(f"   URL: {url}")
            lines.append("")

        return "\n".join(lines).strip() or "暂无搜索结果"

    def _summarize_source_categories(self, limit: int = 10) -> str:
        parts: List[str] = []
        count = 0
        for key, config in self.sources_config.items():
            if count >= limit:
                break
            name = config.get("name", key)
            description = (config.get("description") or "").strip()
            summary = f"{key}: {name}"
            if description:
                summary += f" - {description[:60]}"
            parts.append(summary)
            count += 1
        return "\n".join(parts)

    def _integrate_trusted_domains(
        self, trusted_entries: List[Dict[str, Any]]
    ) -> List[str]:
        if not trusted_entries or not getattr(self, "sources_config_path", None):
            return []

        saved_domains: List[str] = []
        for entry in trusted_entries:
            domain = self._normalize_domain(entry.get("domain", ""))
            category = entry.get("category", "").strip()
            if not domain or not category:
                continue
            category_config = self.sources_config.get(category)
            if not isinstance(category_config, dict):
                continue
            domains_list = category_config.setdefault("domains", [])
            existing = {
                self._normalize_domain(item.get("url", ""))
                if isinstance(item, dict)
                else self._normalize_domain(item)
                for item in domains_list
            }
            if domain in existing:
                continue
            record: Dict[str, Any] = {
                "url": domain,
                "name": entry.get("display_name") or domain,
                "categories": entry.get("categories") or [category],
            }
            region = entry.get("region")
            if isinstance(region, str) and region.strip():
                record["region"] = region.strip()
            reason = entry.get("reason")
            if isinstance(reason, str) and reason.strip():
                record["description"] = reason.strip()
            domains_list.append(record)
            saved_domains.append(domain)

        if saved_domains:
            try:
                with open(self.sources_config_path, "w", encoding="utf-8") as f:
                    json.dump(self.sources_config, f, ensure_ascii=False, indent=2)
            except Exception as error:
                logger.warning("Failed to update sources.json: %s", error)
                return []

        return saved_domains

    def _parse_source_assessment_response(self, content: str) -> Dict[str, Any]:
        if not content:
            return {}

        if content.startswith("```"):
            lines = content.splitlines()
            if len(lines) >= 3:
                content = "\n".join(lines[1:-1]).strip()

        try:
            data = json.loads(content)
        except json.JSONDecodeError as error:
            logger.warning("Failed to parse source assessment response: %s", error)
            return {}

        trusted_entries: List[Dict[str, Any]] = []
        for item in data.get("trusted_domains") or []:
            if not isinstance(item, dict):
                continue
            domain = self._normalize_domain(item.get("domain", ""))
            category = str(item.get("category", "")).strip()
            if not domain or not category:
                continue
            entry: Dict[str, Any] = {"domain": domain, "category": category}
            region = item.get("region")
            if isinstance(region, str) and region.strip():
                entry["region"] = region.strip()
            display_name = item.get("display_name")
            if isinstance(display_name, str) and display_name.strip():
                entry["display_name"] = display_name.strip()
            confidence = item.get("confidence")
            if isinstance(confidence, str) and confidence.strip():
                entry["confidence"] = confidence.strip().lower()
            reason = item.get("reason")
            if isinstance(reason, str) and reason.strip():
                entry["reason"] = reason.strip()
            categories_value = item.get("categories")
            if isinstance(categories_value, list) and categories_value:
                normalized_categories = [
                    str(cat).strip() for cat in categories_value if str(cat).strip()
                ]
                if normalized_categories:
                    entry["categories"] = normalized_categories
            trusted_entries.append(entry)

        avoid_entries: List[Dict[str, Any]] = []
        for item in data.get("avoid_domains") or []:
            if isinstance(item, dict):
                domain = self._normalize_domain(item.get("domain", ""))
                if not domain:
                    continue
                entry = {"domain": domain}
                reason = item.get("reason")
                if isinstance(reason, str) and reason.strip():
                    entry["reason"] = reason.strip()
                avoid_entries.append(entry)
            elif isinstance(item, str):
                domain = self._normalize_domain(item)
                if domain:
                    avoid_entries.append({"domain": domain})

        result: Dict[str, Any] = {
            "trusted_domains": trusted_entries,
            "avoid_domains": avoid_entries,
        }

        trusted_summary = ", ".join(
            f"{entry['domain']}->{entry.get('category', 'unknown')}"
            for entry in trusted_entries[:5]
        ) or "无"
        avoid_summary = ", ".join(
            entry["domain"] for entry in avoid_entries[:5]
        ) or "无"
        logger.bind(component="agent").info(
            "🧾 信源评估判定: trusted=%s avoid=%s",
            trusted_summary,
            avoid_summary,
        )

        return result

    @staticmethod
    def _normalize_domain(domain: str) -> str:
        if not domain:
            return ""
        candidate = domain.strip()
        if not candidate:
            return ""
        if "://" in candidate:
            parsed = urlparse(candidate)
            candidate = parsed.netloc or candidate
        candidate = candidate.strip().lower()
        if candidate.startswith("www."):
            candidate = candidate[4:]
        return candidate.split("/")[0]

    def _to_evidence_cards(
        self,
        evidence: List[Dict[str, Any]],
        source_label: str,
        dynamic_trusted: Optional[Set[str]] = None,
    ) -> List[EvidenceCard]:
        cards: List[EvidenceCard] = []
        for item in evidence:
            url = item.get("url", "")
            parsed = urlparse(url) if url else None
            raw_domain = parsed.netloc if parsed else ""
            domain = self._normalize_domain(raw_domain)
            tier = self._classify_domain_tier(domain, dynamic_trusted)
            cards.append(
                EvidenceCard(
                    url=url,
                    domain=domain,
                    title=item.get("title") or item.get("headline"),
                    published_at=item.get("published_date") or item.get("published"),
                    snippet=item.get("snippet") or item.get("text"),
                    tier=tier,
                    source_type=source_label,
                    extracted_facts=item.get("highlights", []),
                    metadata={
                        "source_step": item.get("source_step") or source_label,
                        "author": item.get("author"),
                        "search_provider": item.get("search_provider"),
                    },
                )
            )
        return cards

    def _merge_evidence_cards(
        self, existing: List[EvidenceCard], new_cards: List[EvidenceCard]
    ) -> List[EvidenceCard]:
        if not existing:
            existing = []
        seen = {card.url: card for card in existing if card.url}
        merged = list(existing)
        for card in new_cards:
            if card.url and card.url in seen:
                continue
            merged.append(card)
            if card.url:
                seen[card.url] = card
        return merged

    def _classify_domain_tier(
        self,
        domain: str,
        dynamic_trusted: Optional[Set[str]] = None,
    ) -> str:
        if not domain:
            return "unknown"
        if any(dom and dom in domain for dom in self.searcher.official_domains):
            return "official"
        if any(dom and dom in domain for dom in self.searcher.news_wire_domains):
            return "news_wire"
        if dynamic_trusted:
            normalized = domain.lower()
            for trusted in dynamic_trusted:
                if trusted and trusted in normalized:
                    return "dynamic_high"
        if any(dom and dom in domain for dom in self.searcher.priority_domains):
            return "priority"
        return "other"

    def _compute_evidence_metrics(
        self, cards: List[EvidenceCard]
    ) -> Dict[str, Any]:
        if not cards:
            return {
                "total": 0,
                "official_count": 0,
                "high_tier_count": 0,
                "independent_sources": 0,
            }
        total = len(cards)
        official_count = sum(1 for card in cards if (card.tier or "") == "official")
        news_wire = sum(1 for card in cards if (card.tier or "") == "news_wire")
        dynamic_high = sum(1 for card in cards if (card.tier or "") == "dynamic_high")
        high_tier = official_count + news_wire + dynamic_high
        independent_domains = {
            card.domain
            for card in cards
            if card.domain and (card.tier or "") in {"official", "news_wire", "dynamic_high"}
        }
        return {
            "total": total,
            "official_count": official_count,
            "high_tier_count": high_tier,
            "independent_sources": len(independent_domains),
            "dynamic_high_count": dynamic_high,
        }
    
    def _cluster_evidence_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """
        [新节点] 对所有证据卡片按内容进行聚类。
        (此版本已更新，使用新 Prompt 并改进了数据提取)
        """
        thread_id = state["thread_id"]
        evidence_cards: List[EvidenceCard] = state.get("evidence_cards", [])
        
        if not evidence_cards:
            logger.bind(component="agent", thread_id=thread_id).info(
                "No evidence cards found, skipping clustering."
            )
            # 确保返回新 Prompt 定义的空结构
            return {"evidence_clusters": {"category_map": {}, "category_descriptions": {}}}

        logger.bind(component="agent", thread_id=thread_id).info(
            "📊 Clustering {} evidence cards...", len(evidence_cards)
        )

        # 1. (鲁棒性修改) 准备用于 LLM 聚类的输入
        raw_data_list = []
        for i, card in enumerate(evidence_cards):
            
            # --- 改进的数据提取逻辑 ---
            content_parts = []
            title = card.title or ""
            if title.lower() not in ["", "no title", "untitled"]:
                content_parts.append(title.strip())

            # 优先使用 extracted_facts (即 Exa 的 highlights)
            if card.extracted_facts:
                # extracted_facts 是一个字符串列表
                facts = [f.strip() for f in card.extracted_facts if f.strip()]
                content_parts.extend(facts)
            else:
                # 降级使用 snippet
                snippet = card.snippet or ""
                if snippet.strip():
                    content_parts.append(snippet.strip()[:250]) # 截断以保持简洁

            # 组合所有部分
            fact_content = " | ".join(content_parts)
            fact_content = fact_content.replace("\n", " ").replace("\r", " ")
            # --- 逻辑结束 ---

            # 跳过完全没有有效内容的卡片
            if len(fact_content) < 10: # 过滤掉类似 "OpenAI:" 这样的无效片段
                continue

            raw_data_list.append({
                "input_id": f"ID_{i}",
                "source_url": card.url or "",
                "fact_content": fact_content
            })

        if not raw_data_list:
            logger.bind(component="agent", thread_id=thread_id).warning(
                "All evidence cards were filtered out due to low content quality."
            )
            return {"evidence_clusters": {"category_map": {}, "category_descriptions": {}}}

        # 2. 准备 Prompt
        raw_data_json_string = json.dumps(raw_data_list, ensure_ascii=False, indent=2)

        # (使用您提供的 Prompt)
        cluster_prompt = f"""你是一个严谨、专注细节的“事实核查与新闻聚类分析师”。

我将为你提供一个 JSON 列表。列表中的每个对象都包含一个唯一的 `input_id`、一个 `source_url` (网址) 和一个 `fact_content` (事实片段)。
你需要将这些事实片段聚类到不同的“事实类别”中。

关键规则（必须遵守）：
1.  **语义等价性**：如果两个 `fact_content` 描述的是【完全相同】的核心事件（例如 "战略合作"），它们应属于同一类别。
2.  **事实偏差性**：如果两个 `fact_content` 的核心事件有【实质性不同】（例如 "战略合作" vs "投资1000亿"），它们【必须】被归入不同的类别。重点关注事件的主体、客体与动作。
3.  **不要评判真假**：你的任务只是客观地按“声称的内容”进行分类。`source_url` 仅供参考，不影响聚类。

我将提供一个 JSON 列表，格式如下：
`[{{ "input_id": "id_1", "source_url": "网址1", "fact_content": "内容1" }}, ...]`

## 输出格式（必须严格遵守）：
你可以输出你的思考过程，但是在最后，你必须将输出包裹在一个 Markdown 代码块中 (```json ... ```)：
JSON 内部格式如下：
1.  `"category_map"`: 一个字典。
    * `key`: 原始的 `"input_id"`。
    * `value`: 你分配的“事实类别ID”（例如 "Fact_A", "Fact_B" ...）。
2.  `"category_descriptions"`: 一个字典。
    * `key`: 你创建的“事实类别ID”（例如 "Fact_A"）。
    * `value`: 对该类别核心事实的【简短】、中立的描述。

## 待聚类的数据:
{raw_data_json_string}
"""
        
        # 3. 调用 LLM 并解析新 JSON 输出
        try:
            response = self.llm.invoke(cluster_prompt)
            content = getattr(response, "content", "{}").strip()
            
            # (鲁棒性修改) 提取 Markdown JSON 代码块
            clusters_json_str = content
            if "```json" in content:
                match = re.search(r"```json\s*([\s\S]+?)\s*```", content)
                if match:
                    clusters_json_str = match.group(1).strip()
                else:
                    logger.bind(component="agent", thread_id=thread_id).warning(
                        "Could not find JSON code block in cluster response. Using raw content."
                    )

            clusters = json.loads(clusters_json_str)
            
            # 验证新格式
            if "category_map" not in clusters or "category_descriptions" not in clusters:
                raise ValueError("Missing 'category_map' or 'category_descriptions'")

            logger.bind(component="agent", thread_id=thread_id).info(
                "✓ Clustering complete: Found {} categories.", len(clusters.get("category_descriptions", {}))
            )

        except Exception as e:
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Evidence clustering failed to parse: %s. Response snippet: %s", e, content[:200]
            )
            # 确保返回新 Prompt 定义的空结构
            clusters = {"category_map": {}, "category_descriptions": {}}

        # 注意：我们将整个新结构的 dict 存储在 'evidence_clusters' 中
        # 您可能需要确保 state.py 中的 evidence_clusters 类型是 Optional[Dict[str, Any]]
        return {"evidence_clusters": clusters}


    def _evaluate_clusters_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """
        [新节点] 评估聚类结果，判断证据间是否存在冲突。
        (此版本已修改，以适配新聚类节点的输出)
        """
        thread_id = state["thread_id"]
        # 'clusters' 现在是 {"category_map": ..., "category_descriptions": ...}
        clusters = state.get("evidence_clusters")

        if not clusters or not clusters.get("category_descriptions"):
            logger.bind(component="agent", thread_id=thread_id).info(
                "No cluster descriptions found, skipping cluster evaluation."
            )
            return {"cluster_evaluation": {"summary": "No clusters to evaluate.", "conflict": False}}

        logger.bind(component="agent", thread_id=thread_id).info(
            "Assessing evidence clusters..."
        )
        
        descriptions = clusters.get("category_descriptions", {})
        num_categories = len(descriptions)
        
        # (简化逻辑) 核心目标：判断是否存在冲突
        # 如果 LLM 将事实分成了多个类别，就意味着它检测到了事实偏差。
        conflict = num_categories > 1
        
        # 构建评估摘要
        summary_lines = []
        if num_categories == 0:
            summary = "未能从证据中提取有效事实类别。"
        elif num_categories == 1:
            summary = "证据被聚类为 1 个一致的核心事实。"
        else:
            summary = f"警告：证据被聚类为 {num_categories} 个不同的核心事实，可能存在冲突。"
        
        summary_lines.append(summary)
        
        # 附上事实描述
        for fact_id, desc in descriptions.items():
            summary_lines.append(f"- {fact_id}: {desc}")

        final_summary = "\n".join(summary_lines)

        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Cluster evaluation complete (Conflict={}): {}", conflict, summary
        )

        return {"cluster_evaluation": {"summary": final_summary, "conflict": conflict}}

    def _select_top_sources(
        self, evidence_cards: List[EvidenceCard], limit: int = 3
    ) -> List[Dict[str, Any]]:
        if not evidence_cards:
            return []
        tier_weight = {
            "official": 3,
            "news_wire": 2,
            "dynamic_high": 2,
            "priority": 1,
            "other": 0,
        }

        def sort_key(card: EvidenceCard):
            weight = tier_weight.get(card.tier or "", 0)
            date = card.published_at or ""
            return (weight, date)

        sorted_cards = sorted(evidence_cards, key=sort_key, reverse=True)
        top_cards = sorted_cards[:limit]
        sources = []
        for card in top_cards:
            sources.append(
                {
                    "url": card.url,
                    "title": card.title or "No title",
                    "quote": (card.snippet or "")[:200],
                    "tier": card.tier or "unknown",
                }
            )
        return sources

    def _build_diff_summary(
        self,
        evidence_cards: List[EvidenceCard],
        evidence_validation: Dict[str, Any],
    ) -> str:
        metrics = self._compute_evidence_metrics(evidence_cards)
        total = metrics.get("total", 0)
        official = metrics.get("official_count", 0)
        independent = metrics.get("independent_sources", 0)
        high_tier = metrics.get("high_tier_count", 0)

        if total == 0:
            return "未收集到有效证据，建议补充搜索。"

        summary = (
            f"共整理 {total} 条证据，官方来源 {official} 条，高可信来源 {high_tier} 条，独立来源 {independent} 条。"
        )
        issues = evidence_validation.get("issues") or []
        if issues:
            summary += f" 注意：{'; '.join(issues[:2])}"
        elif independent >= 2 or official >= 1:
            summary += " 满足双证据规则。"
        else:
            summary += " 仍需补充独立可信来源。"
        return summary

    def _detect_conflict(
        self,
        evidence_cards: List[EvidenceCard],
        evidence_validation: Dict[str, Any],
        preliminary_verdict: Dict[str, Any],
    ) -> bool:
        if not evidence_cards:
            return False
        verdict_label = preliminary_verdict.get("verdict", "")
        if verdict_label == "disputed":
            return True

        conflict_keywords = [
            "辟谣",
            "澄清",
            "否认",
            "驳斥",
            "dispute",
            "debunk",
            "contradict",
            "clarification",
            "fake",
        ]
        for card in evidence_cards:
            snippet = (card.snippet or "").lower()
            if any(keyword in snippet for keyword in conflict_keywords):
                return True
            if (card.source_type or "").lower() in {"social_seed", "debunk"}:
                return True
            source_step = (card.metadata or {}).get("source_step", "")
            if isinstance(source_step, str) and "reverse" in source_step.lower():
                return True

        issues = evidence_validation.get("issues") or []
        return any("冲突" in issue or "矛盾" in issue for issue in issues)

    def _split_evidence_for_debate(
        self, evidence_cards: List[EvidenceCard]
    ) -> tuple[List[EvidenceCard], List[EvidenceCard]]:
        supporting: List[EvidenceCard] = []
        challenging: List[EvidenceCard] = []
        conflict_keywords = [
            "辟谣",
            "澄清",
            "否认",
            "驳斥",
            "debunk",
            "contradict",
            "fake",
        ]
        for card in evidence_cards:
            snippet = (card.snippet or "").lower()
            tier = (card.tier or "").lower()
            if tier in {"official", "news_wire"}:
                supporting.append(card)
            elif any(keyword in snippet for keyword in conflict_keywords):
                challenging.append(card)
            elif (card.source_type or "").lower() in {"social_seed", "debunk"}:
                challenging.append(card)
            else:
                supporting.append(card)
        return supporting, challenging

    def _update_source_reputation_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """
        [新节点 - 第 3 版修正]
        遍历嵌套的 sources_config，使用卡尔曼滤波更新【原处】的 mean 和 variance 字段。
        """
        thread_id = state["thread_id"]
        logger.bind(component="agent", thread_id=thread_id).info(
            "🧠 Updating source reputation scores (Nested Structure)..."
        )

        # 1. & 2. & 3. (计算 avg_cluster_scores 和 domain_updates - 此部分不变)
        ranked_evidence: List[Dict[str, Any]] = state.get("ranked_evidence", [])
        clusters = state.get("evidence_clusters")
        cards: List[EvidenceCard] = state.get("evidence_cards", [])

        if (
            not ranked_evidence 
            or not clusters 
            or not clusters.get("category_map")
            or not cards
        ):
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Skipping reputation update: Missing required state data."
            )
            return {}

        ranker_scores_by_url = {
            item.get("url"): item.get("score", 0.0) 
            for item in ranked_evidence 
            if item.get("url")
        }

        category_map = clusters.get("category_map", {})
        cluster_score_accumulator: Dict[str, List[float]] = {}

        for card_id, category_id in category_map.items():
            try:
                card_index = int(card_id.split("_")[-1])
                card = cards[card_index]
            except (IndexError, ValueError, TypeError):
                continue
            if not card.url:
                continue
            measurement_score = ranker_scores_by_url.get(card.url, 0.0)
            if category_id not in cluster_score_accumulator:
                cluster_score_accumulator[category_id] = []
            cluster_score_accumulator[category_id].append(measurement_score)

        avg_cluster_scores: Dict[str, float] = {}
        for category_id, scores in cluster_score_accumulator.items():
            avg_cluster_scores[category_id] = sum(scores) / len(scores) if scores else 0.0
                
        domain_updates: Dict[str, List[float]] = {}
        for card_id, category_id in category_map.items():
            if category_id not in avg_cluster_scores:
                continue
            try:
                card_index = int(card_id.split("_")[-1])
                card = cards[card_index]
                domain = card.domain
                if not domain:
                    continue
                measurement = avg_cluster_scores[category_id]
                if domain not in domain_updates:
                    domain_updates[domain] = []
                domain_updates[domain].append(measurement)
            except (IndexError, ValueError, TypeError):
                continue

        # --- 4. (卡尔曼滤波步骤) - 【重大修正】 ---
        # 遍历 self.sources_config (内存), 找到并更新匹配的域名对象
        
        # --- 超参数 ---
        MEASUREMENT_VARIANCE_R = 0.25 
        PROCESS_NOISE_Q = 0.01
        DEFAULT_MEAN = 0.4           
        DEFAULT_VARIANCE = 0.5     
             
        updated_count = 0
        
        print(domain_updates.items())

        # 4a. 遍历所有需要更新的域名 (来自 domain_updates)
        for domain, measurements in domain_updates.items():
            if not measurements:
                continue
            
            domain_found_and_updated = False
            
            # 4b. 遍历 sources_config (例如 'official', 'news_wire'...)
            for category_key, category_data in self.sources_config.items():
                if not isinstance(category_data, dict) or "domains" not in category_data:
                    continue
                
                # 4c. 遍历该类别下的 'domains' 列表
                for domain_obj in category_data["domains"]:
                    source_url_from_json = domain_obj.get("url")
                    # 检查 'reuters.com' 是否在 'www.reuters.com' 中
                    if isinstance(domain_obj, dict) and source_url_from_json and (source_url_from_json in domain):
                        
                        # 4d. 找到了！执行卡尔曼滤波
                        x_k_minus_1 = domain_obj.get("mean", DEFAULT_MEAN)       # 旧均值
                        P_k_minus_1 = domain_obj.get("variance", DEFAULT_VARIANCE) # 旧方差
                        z_k = sum(measurements) / len(measurements) # 测量值

                        P_k_predicted = P_k_minus_1 + PROCESS_NOISE_Q
                        K = P_k_predicted / (P_k_predicted + MEASUREMENT_VARIANCE_R)
                        x_k = x_k_minus_1 + K * (z_k - x_k_minus_1)
                        P_k = (1 - K) * P_k_predicted
                        
                        # 4e. 直接在内存中修改 self.sources_config 的嵌套对象
                        domain_obj["mean"] = round(x_k, 4)
                        domain_obj["variance"] = round(P_k, 4)
                        domain_obj["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                        
                        updated_count += 1
                        domain_found_and_updated = True
                        break # 找到了，跳出内层循环
                
                if domain_found_and_updated:
                    break # 跳出外层循环

        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Corrected nested reputation update complete. Updated {} domain scores.", 
            updated_count
        )
        
        # 我们修改了 self.sources_config, 但节点不需要返回它
        return {}

    def _format_cards_for_prompt(self, cards: List[EvidenceCard], limit: int = 3) -> str:
        if not cards:
            return "- 无"
        lines = []
        for card in cards[:limit]:
            title = card.title or "No title"
            tier = card.tier or "unknown"
            snippet = (card.snippet or "")[:160].replace("\n", " ")
            lines.append(f"- [{tier}] {title}: {snippet}")
        return "\n".join(lines)

    def _run_mini_debate(
        self,
        claim_text: str,
        evidence_cards: List[EvidenceCard],
        current_verdict: Dict[str, Any],
        thread_id: str,
    ) -> Optional[Dict[str, Any]]:
        supporting, challenging = self._split_evidence_for_debate(evidence_cards)
        if not challenging:
            return None

        support_text = self._format_cards_for_prompt(supporting)
        challenge_text = self._format_cards_for_prompt(challenging)

        prompt = get_verdict_debate_prompt(
            claim=claim_text,
            current_verdict=current_verdict.get("verdict", "unverified"),
            current_confidence=current_verdict.get("confidence", 0.0),
            current_summary=current_verdict.get("diff_summary")
            or current_verdict.get("reasoning")
            or "",
            supporting_evidence=support_text,
            challenging_evidence=challenge_text,
        )

        llm = self.llm.with_config(metadata={"thread_id": thread_id})
        try:
            response = llm.invoke(prompt)
            content = getattr(response, "content", "").strip()
            if content.startswith("```"):
                lines = content.splitlines()
                if len(lines) >= 3:
                    content = "\n".join(lines[1:-1])
            data = json.loads(content)
        except Exception as error:  # pragma: no cover - LLM failure
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Mini debate failed to produce structured output: {}", error
            )
            return None

        verdict_label = data.get("verdict", current_verdict.get("verdict", "unverified"))
        confidence = data.get("confidence", current_verdict.get("confidence", 0.0))
        try:
            confidence = max(0.0, min(1.0, float(confidence)))
        except (TypeError, ValueError):
            confidence = current_verdict.get("confidence", 0.0)
        diff_summary = data.get("diff_summary") or current_verdict.get("diff_summary")
        notes = data.get("notes") or []

        updated_sources = current_verdict.get("sources") or self._select_top_sources(
            evidence_cards
        )

        new_verdict = {
            **current_verdict,
            "verdict": verdict_label,
            "confidence": round(confidence, 2),
            "diff_summary": diff_summary,
            "reasoning": diff_summary or current_verdict.get("reasoning", ""),
            "sources": updated_sources,
            "key_sources": current_verdict.get("key_sources") or updated_sources,
            "caveats": current_verdict.get("caveats", []) + notes,
            "conflict_detected": False,
        }

        transcript_entry = {
            "supporting": [asdict(card) for card in supporting[:3]],
            "challenging": [asdict(card) for card in challenging[:3]],
            "result": {
                "verdict": new_verdict["verdict"],
                "confidence": new_verdict["confidence"],
                "notes": notes,
            },
        }

        return {"verdict": new_verdict, "transcript": [transcript_entry]}

    def _format_metric_lines(
        self,
        metrics: Dict[str, Any],
        new_cards: int,
        remaining_steps: int,
        error_count: int,
    ) -> str:
        lines = [
            f"- 总证据: {metrics.get('total', 0)}",
            f"- 新增证据: {new_cards}",
            f"- 官方来源: {metrics.get('official_count', 0)}",
            f"- 剩余计划步数: {remaining_steps}",
            f"- 搜索错误: {error_count}",
        ]
        dynamic_high = metrics.get("dynamic_high_count", 0)
        if dynamic_high:
            lines.insert(3, f"- 动态高可信来源: {dynamic_high}")
        lines.insert(4, f"- 独立高可信来源: {metrics.get('independent_sources', 0)}")
        # 如果有错误，添加详细的错误信息
        error_details = metrics.get('error_details', [])
        if error_details:
            error_lines = ["- 错误详情:"]
            for i, error in enumerate(error_details[:5], 1):  # 最多显示前5个错误
                error_lines.append(f"  [{i}] {error}")
            if len(error_details) > 5:
                error_lines.append(f"  ... 还有 {len(error_details) - 5} 个错误")
            lines.extend(error_lines)
        return "\n".join(lines)

    def _route_after_evaluate(self, state: ClaimVerificationState) -> str:
        action = (state.get("next_action") or "finalize").lower()
        if action not in {"continue", "expand", "finalize"}:
            return "finalize"
        plan_steps = state.get("search_plan_steps", [])
        step_index = state.get("search_step_index", 0)
        if action == "continue" and step_index >= len(plan_steps):
            return "expand"
        return action

    def _evaluate_results_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Evaluate search outcomes and choose next action."""
        thread_id = state["thread_id"]
        evidence_cards = state.get("evidence_cards", [])
        new_cards = state.get("new_evidence_cards", [])
        search_round = state.get("search_round", 0)
        max_rounds = state.get("max_search_rounds", 3)
        plan_steps = state.get("search_plan_steps", [])
        step_index = state.get("search_step_index", 0)
        remaining_steps = max(len(plan_steps) - step_index, 0)
        search_errors = state.get("search_errors", [])

        metrics = self._compute_evidence_metrics(evidence_cards)
        metrics["new_cards"] = len(new_cards)
        metrics["remaining_steps"] = remaining_steps
        metrics["errors"] = len(search_errors)
        metrics["error_details"] = search_errors  # 详细的错误信息列表
        metrics["search_round"] = search_round
        elapsed = time.time() - state.get("started_at", time.time())
        metrics["time_elapsed"] = round(elapsed, 2)
        time_budget = state.get("time_budget_seconds", 30)
        
        # 记录详细的错误信息到日志，方便 debug
        if search_errors:
            logger.bind(component="agent", thread_id=thread_id).warning(
                "搜索过程中发生 %d 个错误:\n%s",
                len(search_errors),
                "\n".join(f"  [{i+1}] {error}" for i, error in enumerate(search_errors))
            )

        # Step 1: 使用LLM评估搜索结果的质量和可用性
        fingerprint = state.get("fingerprint")
        claim_summary = (
            fingerprint.summary()
            if fingerprint and hasattr(fingerprint, "summary")
            else state["claim"].get("claim", "")
        )
        metric_lines = self._format_metric_lines(
            metrics, len(new_cards), remaining_steps, len(search_errors)
        )
        
        # 构建证据摘要和样本
        evidence_summary = self._build_evidence_summary(evidence_cards)
        new_evidence_samples = self._format_new_evidence_samples(new_cards)
        
        # 调用LLM评估结果质量
        quality_evaluation_result = self._evaluate_result_quality(
            claim_summary=claim_summary,
            evidence_summary=evidence_summary,
            metric_lines=metric_lines,
            new_evidence_samples=new_evidence_samples,
            thread_id=thread_id,
        )
        
        logger.bind(component="agent", thread_id=thread_id).info(
            "🤖 质量评估模型返回: %s",
            json.dumps(quality_evaluation_result, ensure_ascii=False),
        )

        logger.bind(component="agent", thread_id=thread_id).info(
            "📋 检索指标详情 total=%d official=%d dynamic_high=%d independent=%d new=%d remain_steps=%d errors=%d elapsed=%.2fs",
            metrics.get("total", 0),
            metrics.get("official_count", 0),
            metrics.get("dynamic_high_count", 0),
            metrics.get("independent_sources", 0),
            len(new_cards),
            remaining_steps,
            len(search_errors),
            metrics.get("time_elapsed", 0.0),
        )

        strengths = quality_evaluation_result.get("strengths") or []
        weaknesses = quality_evaluation_result.get("weaknesses") or []
        follow_up_queries = quality_evaluation_result.get("follow_up_queries") or []
        parameter_tweaks = quality_evaluation_result.get("parameter_tweaks") or []
        logger.bind(component="agent", thread_id=thread_id).info(
            "📝 质量评估详情 usable=%s score=%.2f recommendation=%s official_needed=%s strengths=%s weaknesses=%s follow_up=%s tweaks=%s",
            quality_evaluation_result.get("is_usable", False),
            quality_evaluation_result.get("quality_score", 0.0),
            quality_evaluation_result.get("recommendation", "未知"),
            quality_evaluation_result.get("official_sources_needed", False),
            "; ".join(str(item) for item in strengths[:3]) or "无",
            "; ".join(str(item) for item in weaknesses[:3]) or "无",
            "; ".join(str(item) for item in follow_up_queries[:3]) or "无",
            "; ".join(str(item) for item in parameter_tweaks[:2]) or "无",
        )
        
        logger.bind(component="agent", thread_id=thread_id).info(
            "📊 Result quality evaluation: usable={} score={:.2f}",
            quality_evaluation_result.get("is_usable", False),
            quality_evaluation_result.get("quality_score", 0.0),
        )

        follow_up_queries = quality_evaluation_result.get("follow_up_queries") or []
        if not isinstance(follow_up_queries, list):
            follow_up_queries = []
        follow_up_queries = [
            str(item).strip()
            for item in follow_up_queries
            if isinstance(item, (str, int, float)) and str(item).strip()
        ]

        parameter_tweaks = quality_evaluation_result.get("parameter_tweaks") or []
        if not isinstance(parameter_tweaks, list):
            parameter_tweaks = []
        parameter_tweaks = [
            str(item).strip()
            for item in parameter_tweaks
            if isinstance(item, (str, int, float)) and str(item).strip()
        ]

        official_needed_flag = quality_evaluation_result.get("official_sources_needed")
        official_needed = (
            bool(official_needed_flag)
            if isinstance(official_needed_flag, bool)
            else str(official_needed_flag).strip().lower() in {"true", "yes", "1"}
        )

        # Step 2: 决定下一步行动
        forced_action: Optional[str] = None
        forced_action_reason: str = ""
        if metrics["official_count"] >= 1 or metrics["independent_sources"] >= 2:
            forced_action = "finalize"
            forced_action_reason = "已满足双证据规则（官方来源≥1或独立高可信来源≥2）"
        elif search_round >= max_rounds:
            forced_action = "finalize"
            forced_action_reason = "已达到设定的最大检索轮数"
        elif search_errors and not new_cards:
            forced_action = "expand" if search_round < max_rounds else "finalize"
            forced_action_reason = "检索过程中出现错误且本轮没有新增证据"
        elif len(new_cards) == 0:
            if search_round < max_rounds:
                forced_action = "expand"
                forced_action_reason = "本轮未获得新增证据，尝试改写或扩展查询"
            else:
                forced_action = "finalize"
                forced_action_reason = "连续未获得新增证据且已达到最大轮数"
        elif elapsed > time_budget:
            forced_action = "finalize"
            forced_action_reason = "检索时间超过预算"

        decision_history = state.get("decision_history", [])
        decision_notes = ""

        if forced_action is None:
            history_text = "\n".join(f"- {item}" for item in decision_history[-5:])
            # 格式化质量评估结果用于提示词
            quality_eval_text = self._format_quality_evaluation_for_prompt(quality_evaluation_result)
            prompt = get_search_evaluation_prompt(
                claim_summary=claim_summary,
                metric_lines=metric_lines,
                history=history_text,
                max_rounds=max_rounds,
                current_round=search_round,
                quality_evaluation=quality_eval_text,
            )
            logger.bind(component="agent", thread_id=thread_id).debug(
                "Evaluation prompt: {}", prompt
            )
            decision, decision_notes = self._llm_decide_next_action(prompt, thread_id)
        else:
            decision = forced_action
            decision_notes = forced_action_reason or ""
            logger.bind(component="agent", thread_id=thread_id).info(
                "⚙️ 采用强制动作: %s (原因: %s)",
                decision,
                forced_action_reason or "无",
            )

        if decision == "continue" and remaining_steps == 0:
            decision = "expand"

        updated_history = list(decision_history)
        feedback_entries: List[str] = []
        if official_needed and metrics.get("official_count", 0) == 0:
            feedback_entries.append("feedback:need_official")
        if follow_up_queries:
            feedback_entries.append(
                f"feedback:queries={';'.join(follow_up_queries[:3])}"
            )
        if parameter_tweaks:
            feedback_entries.append(
                f"feedback:tweaks={';'.join(parameter_tweaks[:2])}"
            )
        for entry in feedback_entries:
            if entry not in updated_history:
                updated_history.append(entry)

        history_entry = f"eval:{decision}"
        if decision_notes:
            history_entry += f"({decision_notes[:40]})"
        updated_history.append(history_entry)

        trace_payload = state.get("trace_payload")
        if trace_payload is not None:
            trace_payload["evaluation"] = {
                "decision": decision,
                "notes": decision_notes,
                "metrics": metrics,
                "quality_evaluation": quality_evaluation_result,
                "follow_up_queries": follow_up_queries,
                "parameter_tweaks": parameter_tweaks,
                "official_sources_needed": official_needed,
            }

        # --- 修正后的代码 (第 1106 行) ---
        logger.bind(component="agent", thread_id=thread_id).info(
            "🔄 Evaluation decision={} notes={}", decision, decision_notes
        )

        return {
            "next_action": decision,
            "decision_history": updated_history,
            "evaluation_metrics": metrics,
            "result_quality_evaluation": quality_evaluation_result,
            "trace_payload": trace_payload,
            "new_evidence_cards": new_cards,
            "last_new_evidence_count": len(new_cards),
        }

    def _evaluate_result_quality(
        self,
        claim_summary: str,
        evidence_summary: str,
        metric_lines: str,
        new_evidence_samples: str,
        thread_id: str,
    ) -> Dict[str, Any]:
        """Use LLM to evaluate search result quality and usability."""
        prompt = get_result_quality_evaluation_prompt(
            claim_summary=claim_summary,
            evidence_summary=evidence_summary,
            metric_lines=metric_lines,
            new_evidence_samples=new_evidence_samples,
        )
        
        llm = self.llm.with_config(metadata={"thread_id": thread_id})
        try:
            response = llm.invoke(prompt)
            content = getattr(response, "content", "").strip()
            parsed = self._parse_quality_evaluation_response(content)
            return parsed
        except Exception as error:
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Result quality evaluation LLM fallback due to error: %s", error
            )
            # Fallback: 基于规则的质量评估
            return {
                "is_usable": False,
                "quality_score": 0.5,
                "strengths": [],
                "weaknesses": ["LLM评估失败，使用规则评估"],
                "recommendation": "继续搜索",
                "reasoning": "LLM评估失败，无法准确评估结果质量",
            }

    def _parse_quality_evaluation_response(self, content: str) -> Dict[str, Any]:
        """Parse LLM response for quality evaluation."""
        if content.startswith("```"):
            lines = content.splitlines()
            if len(lines) >= 3:
                content = "\n".join(lines[1:-1])
        try:
            data = json.loads(content)
            return {
                "is_usable": bool(data.get("is_usable", False)),
                "quality_score": float(data.get("quality_score", 0.0)),
                "strengths": list(data.get("strengths", [])),
                "weaknesses": list(data.get("weaknesses", [])),
                "recommendation": str(data.get("recommendation", "继续搜索")),
                "reasoning": str(data.get("reasoning", "")),
            }
        except (json.JSONDecodeError, ValueError, TypeError) as error:
            logger.warning("Failed to parse quality evaluation response: %s", error)
            return {
                "is_usable": False,
                "quality_score": 0.0,
                "strengths": [],
                "weaknesses": ["解析失败"],
                "recommendation": "继续搜索",
                "reasoning": "无法解析LLM响应",
            }

    def _build_evidence_summary(self, evidence_cards: List[EvidenceCard]) -> str:
        """Build a summary of evidence cards."""
        if not evidence_cards:
            return "暂无搜索结果"
        
        total = len(evidence_cards)
        official = sum(1 for card in evidence_cards if (card.tier or "") == "official")
        news_wire = sum(1 for card in evidence_cards if (card.tier or "") == "news_wire")
        dynamic_high = sum(1 for card in evidence_cards if (card.tier or "") == "dynamic_high")
        high_tier = official + news_wire + dynamic_high
        
        summary_lines = [
            f"共收集 {total} 条证据",
            f"- 官方来源: {official} 条",
            f"- 新闻通讯社: {news_wire} 条",
        ]
        if dynamic_high:
            summary_lines.append(f"- 动态可信来源: {dynamic_high} 条")
        summary_lines.append(f"- 高可信来源: {high_tier} 条")
        
        # 添加前3条证据的简要信息
        if evidence_cards:
            summary_lines.append("\n主要证据:")
            for i, card in enumerate(evidence_cards[:3], 1):
                tier = card.tier or "unknown"
                title = (card.title or "No title")[:50]
                summary_lines.append(f"{i}. [{tier}] {title}")
        
        return "\n".join(summary_lines)

    def _format_new_evidence_samples(self, new_cards: List[EvidenceCard]) -> str:
        """Format new evidence cards as samples."""
        if not new_cards:
            return "- 无新增证据"
        
        lines = [f"新增 {len(new_cards)} 条证据:"]
        for i, card in enumerate(new_cards[:3], 1):
            tier = card.tier or "unknown"
            title = (card.title or "No title")[:60]
            snippet = (card.snippet or "")[:100] if card.snippet else ""
            lines.append(f"{i}. [{tier}] {title}")
            if snippet:
                lines.append(f"   {snippet}...")
        
        if len(new_cards) > 3:
            lines.append(f"... 还有 {len(new_cards) - 3} 条证据")
        
        return "\n".join(lines)

    def _format_quality_evaluation_for_prompt(
        self, quality_evaluation: Dict[str, Any]
    ) -> str:
        """Format quality evaluation result for inclusion in prompt."""
        lines = [
            f"- 可用性: {'可用' if quality_evaluation.get('is_usable') else '不可用'}",
            f"- 质量评分: {quality_evaluation.get('quality_score', 0.0):.2f}",
            f"- 建议: {quality_evaluation.get('recommendation', '未知')}",
        ]
        
        strengths = quality_evaluation.get("strengths", [])
        if strengths:
            lines.append(f"- 优势: {', '.join(strengths[:3])}")
        
        weaknesses = quality_evaluation.get("weaknesses", [])
        if weaknesses:
            lines.append(f"- 不足: {', '.join(weaknesses[:3])}")
        
        reasoning = quality_evaluation.get("reasoning", "")
        if reasoning:
            lines.append(f"- 理由: {reasoning[:100]}")

        if "official_sources_needed" in quality_evaluation:
            need_official = quality_evaluation.get("official_sources_needed")
            lines.append(f"- 仍需官方来源: {'是' if need_official else '否'}")

        follow_up = quality_evaluation.get("follow_up_queries") or []
        if isinstance(follow_up, list) and follow_up:
            lines.append(f"- 建议查询: {'; '.join(str(item) for item in follow_up[:3])}")

        parameter_tweaks = quality_evaluation.get("parameter_tweaks") or []
        if isinstance(parameter_tweaks, list) and parameter_tweaks:
            lines.append(
                f"- 参数建议: {'; '.join(str(item) for item in parameter_tweaks[:2])}"
            )
        
        return "\n".join(lines)

    def _llm_decide_next_action(
        self, prompt: str, thread_id: str
    ) -> tuple[str, str]:
        llm = self.llm.with_config(metadata={"thread_id": thread_id})
        try:
            response = llm.invoke(prompt)
            content = getattr(response, "content", "").strip()
            parsed = self._parse_decision_response(content)
            decision = parsed.get("decision", "finalize")
            notes = parsed.get("notes", "")
        except Exception as error:  # pragma: no cover - LLM failures
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Evaluation LLM fallback due to error: %s", error
            )
            decision = "finalize"
            notes = "fallback-finalize"
        if decision not in {"continue", "expand", "finalize"}:
            decision = "finalize"
        return decision, notes

    def _parse_decision_response(self, content: str) -> Dict[str, str]:
        if content.startswith("```"):
            lines = content.splitlines()
            if len(lines) >= 3:
                content = "\n".join(lines[1:-1])
        data = json.loads(content)
        decision = str(data.get("decision", "")).strip().lower()
        notes = str(data.get("notes", "")).strip()
        return {"decision": decision, "notes": notes}

    def _finalize_search_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Finalize search results before validation."""
        aggregated = state.get("aggregated_evidence", [])
        trace = state.get("search_trace")
        plan_steps = state.get("search_plan_steps", [])
        step_index = state.get("search_step_index", 0)
        depth = state.get("depth")
        evidence_cards = state.get("evidence_cards", [])

        remaining_steps = max(len(plan_steps) - step_index, 0)
        early_stop = remaining_steps > 0 and depth != "deep"

        trace_payload = state.get("trace_payload")
        if trace_payload is not None:
            metadata = trace_payload.setdefault("metadata", {})
            metadata.update(
                {
                    "steps_completed": step_index,
                    "planned_steps": len(plan_steps),
                    "early_stop": early_stop,
                    "rounds_executed": state.get("search_round", 0),
                    "remaining_steps": remaining_steps,
                    "errors": state.get("search_errors", []),
                }
            )

        search_result = {
            "evidence": aggregated,
            "trace": trace,
            "early_stop": early_stop,
            "cards": [asdict(card) for card in evidence_cards],
            "metrics": state.get("evaluation_metrics", {}),
        }

        return {
            "search_result": search_result,
            "evidence_list": aggregated,
            "search_trace": trace,
            "trace_payload": trace_payload,
            "evaluation_metrics": state.get("evaluation_metrics", {}),
        }

    def _validate_evidence_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Validate evidence quality and compliance."""
        evidence_list = state.get("evidence_list", state.get("aggregated_evidence", []))
        evidence_cards = state.get("evidence_cards", [])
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
        metrics = self._compute_evidence_metrics(evidence_cards)

        independence_passed = (
            metrics.get("official_count", 0) >= 1
            or metrics.get("independent_sources", 0) >= 2
        )
        validation_issues = list(evidence_validation.get("issues", []))
        if not independence_passed:
            validation_issues.append("未满足双证据规则（缺少独立或官方来源）")

        validation_passed = evidence_validation.get("passed", False) and independence_passed
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 2)
        updated_history = list(state.get("decision_history", []))
        validation_notes = evidence_validation.get("reason", "")

        if validation_passed:
            updated_history.append("validate:pass")
        return {
                "evidence_validation": {**evidence_validation, "issues": validation_issues},
            "trace_payload": merged_payload,
                "validation_outcome": "proceed",
                "validation_notes": validation_notes,
                "retry_count": 0,
                "decision_history": updated_history,
            }

        new_retry_count = retry_count + 1
        outcome = "retry" if new_retry_count <= max_retries else "fail"
        updated_history.append(f"validate:{outcome}")

        updates: Dict[str, Any] = {
            "evidence_validation": {**evidence_validation, "issues": validation_issues},
            "trace_payload": merged_payload,
            "validation_outcome": outcome,
            "validation_notes": validation_notes,
            "retry_count": new_retry_count,
            "decision_history": updated_history,
        }

        if outcome == "fail":
            updates.update(
                {
                    "needs_human_review": True,
                    "preliminary_verdict": {
                        "verdict": "unverified",
                        "confidence": 0.15,
                        "evidence_summary": "未满足双证据规则，建议人工进一步核查。",
                        "key_sources": [],
                        "reasoning": "自动验证流程无法收集到满足独立性要求的证据。",
                        "caveats": validation_issues or ["缺少充分证据"],
                    },
                }
            )

        return updates

    def _route_after_validation(self, state: ClaimVerificationState) -> str:
        outcome = state.get("validation_outcome", "proceed")
        if outcome not in {"proceed", "retry", "fail"}:
            return "proceed"
        return outcome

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
        evidence_cards: List[EvidenceCard] = state.get("evidence_cards", [])
        if not evidence_cards and evidence_list:
            evidence_cards = self._to_evidence_cards(
                evidence_list,
                "legacy",
                set(state.get("dynamic_trusted_domains", []) or []),
            )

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

        top_sources = preliminary_verdict.get("key_sources") or self._select_top_sources(
            evidence_cards
        )
        preliminary_verdict["key_sources"] = top_sources
        preliminary_verdict["sources"] = top_sources
        preliminary_verdict["diff_summary"] = preliminary_verdict.get(
            "diff_summary"
        ) or preliminary_verdict.get("evidence_summary") or self._build_diff_summary(
            evidence_cards, evidence_validation
        )

        conflict_detected = self._detect_conflict(evidence_cards, evidence_validation, preliminary_verdict)
        preliminary_verdict["conflict_detected"] = conflict_detected

        decision_history = list(state.get("decision_history", []))
        debate_transcript = state.get("debate_transcript", [])

        if conflict_detected:
            logger.bind(component="agent", thread_id=thread_id).info(
                "⚠️ Potential conflict detected, invoking mini-debate"
            )
            debate_result = self._run_mini_debate(
                claim_text=claim_text,
                evidence_cards=evidence_cards,
                current_verdict=preliminary_verdict,
                thread_id=thread_id,
            )
            if debate_result:
                preliminary_verdict = debate_result["verdict"]
                debate_transcript = debate_transcript + debate_result.get(
                    "transcript", []
                )
                decision_history.append("debate:applied")
            else:
                decision_history.append("debate:skipped")

        trace_payload = state.get("trace_payload")
        if trace_payload is not None:
            trace_payload["verdict_strategy"] = verdict_strategy

        return {
            "preliminary_verdict": preliminary_verdict,
            "ranked_evidence": ranked_evidence,
            "trace_payload": trace_payload,
            "debate_transcript": debate_transcript,
            "decision_history": decision_history,
            "evidence_cards": evidence_cards,
        }

    def _finalize_verdict_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Validate and finalize the verdict."""
        preliminary_verdict = state.get("preliminary_verdict", {})
        evidence_list = state.get("evidence_list", [])
        evidence_validation = state.get("evidence_validation", {})
        thread_id = state["thread_id"]
        claim_info = state.get("claim", {})

        logger.bind(component="agent", thread_id=thread_id).info(
            "🔒 Validating verdict..."
        )

        needs_human_review = state.get("needs_human_review")
        if needs_human_review:
            verdict_validation = {
                "passed": False,
                "issues": preliminary_verdict.get(
                    "caveats", ["claim flagged as unverifiable"]
                ),
            }
            final_verdict = preliminary_verdict
        else:
            verdict_validation = self.guard.validate_verdict(
                preliminary_verdict, evidence_list, thread_id=thread_id
            )
            final_verdict = self.guard.enforce_minimum_standards(
                preliminary_verdict,
                evidence_validation,
                thread_id=thread_id,
            )

        evidence_cards = state.get("evidence_cards", [])
        sources = (
            final_verdict.get("sources")
            or final_verdict.get("key_sources")
            or self._select_top_sources(evidence_cards)
        )
        final_verdict["sources"] = sources
        final_verdict["key_sources"] = sources
        final_verdict.setdefault(
            "diff_summary",
            final_verdict.get("evidence_summary")
            or final_verdict.get("reasoning")
            or self._build_diff_summary(evidence_cards, evidence_validation),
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

        final_output = {
            "claim": claim_info.get("claim", ""),
            "verdict": final_verdict.get("verdict", "unverified"),
            "confidence": final_verdict.get("confidence", 0.0),
            "sources": sources,
            "explanation": final_verdict.get("diff_summary")
            or final_verdict.get("reasoning")
            or "",
            "debate_transcript": state.get("debate_transcript", []),
        }

        return {
            "final_verdict": final_verdict,
            "trace_payload": merged_payload,
            "final_output": final_output,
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
                source_type=claim_info.get("source_type"),
                num_results=config.get("num_results", 10),
                trace=trace,
                thread_id=thread_id,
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
                thread_id=thread_id,
            )
        if step_name == self.searcher.STEP_SOCIAL:
            return self.searcher.mindspider_social_search(
                claim=claim_text,
                key_elements=key_elements,
                num_results=config.get("num_results", 5),
                trace=trace,
                thread_id=thread_id,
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
        elif step_name == self.searcher.STEP_SOCIAL:
            config["num_results"] = 8 if depth == "deep" else 5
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
            self.searcher.STEP_SOCIAL: "Social Media Scan",
            self.searcher.STEP_REVERSE: "Reverse Verification",
            "exa_search": "Exa Search",
            "bocha_search": "Bocha Search",
            "searx_search": "Meta Search",
            "social_seed": "Social Signal Seed",
            "mindspider_search": "MindSpider Search",
        }
        return mapping.get(step_name, step_name)

    def _calculate_evidence_stats(
        self,
        evidence: List[Dict[str, Any]],
        dynamic_domains: Optional[List[str]] = None,
    ) -> Dict[str, int]:
        """Summarize evidence quality for downstream decisions."""
        return {
            "total": len(evidence),
            "high_tier": self.searcher.count_high_tier_sources(
                evidence, dynamic_domains
            ),
        }

    def _should_use_ranker(
        self,
        evidence_list: List[Dict[str, Any]],
        evidence_stats: Dict[str, Any],
    ) -> bool:
        """Determine whether to invoke ranker + decider pipeline."""
        if not evidence_list:
            return False

        providers = {
            (item.get("search_provider") or "").lower()
            for item in evidence_list
            if isinstance(item.get("search_provider"), str)
        }
        if providers and providers.issubset({"exa", "bocha"}):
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
        Generate verdict directly from semantically ranked web search results.
        
        Exa 和 Bocha 的检索结果已经按语义排序，因此无需 Ranker/Decider。
        本方法根据证据数量与来源等级生成简单裁决，并在缺失官方来源时给出降级提示。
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
        if official_count == 0:
            if news_wire_count > 0:
                caveats.append("未找到官方原始来源，暂以权威媒体报道替代。")
            else:
                caveats.append("未找到官方或权威媒体来源，建议进一步核实。")
        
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
    
    def save_source_scores(self) -> bool:
        """
        [已修正] 将内存中【整个】被修改的 sources_config 持久化保存回 sources.json 文件。
        (此版本假定 self.sources_config 已在节点中被原地修改)
        """
        if not hasattr(self, "sources_config"):
            logger.error("Cannot save scores: sources_config is not initialized.")
            return False
            
        try:
            config_path = self.settings.sources_config_path
            
            # 以 "w" 模式 (写入/覆盖) 打开文件
            # 注意：这依赖于 main.py 中的 Lock 来防止并发写入
            with open(config_path, "w", encoding="utf-8") as f:
                
                # 直接将内存中的整个 config 写回文件
                json.dump(self.sources_config, f, indent=2, ensure_ascii=False)
                
            # 修复了日志格式错误 ( %s -> {} )
            logger.info("Successfully saved updated reputation scores to {}", config_path)
            return True
            
        except Exception as e:
            logger.error("Failed to save reputation scores to {}: {}", config_path, e)
            return False


def create_agent() -> FactCheckAgent:
    """Factory function to create FactCheckAgent"""
    return FactCheckAgent()

