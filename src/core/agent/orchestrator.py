"""Main Agent: Orchestrates the fact-checking workflow."""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Type
from urllib.parse import urlparse

import dateparser
from langgraph.graph import END, START, StateGraph
from loguru import logger

from src.config.prompts import (
    get_result_quality_evaluation_prompt,
    get_source_assessment_prompt,
    get_search_evaluation_prompt,
    get_verdict_debate_prompt,
)
from src.core.models import ClaimFingerprint, EvidenceCard, SearchPlanStep
from src.core.state import ClaimVerificationState

from .config import AgentConfig, AgentDependencies
from .graph_builder import ClaimNodeHandlers, build_claim_graph
from .nodes.initialization import initialize_claim, route_after_initialize
from .nodes.search import SearchNodesMixin
from .nodes.evaluation import EvaluationNodesMixin
from .nodes.validation import ValidationNodesMixin
from .nodes.verdict import VerdictNodesMixin

if TYPE_CHECKING:
    from src.core.searcher import SearchTrace


class FactCheckAgent(
    SearchNodesMixin,
    EvaluationNodesMixin,
    ValidationNodesMixin,
    VerdictNodesMixin,
):
    """Main agent orchestrating the fact-checking workflow."""

    def __init__(self, config: AgentConfig, dependencies: AgentDependencies):
        self._config = config
        self._dependencies = dependencies

        # Configuration data
        self.settings = config.settings
        self.sources_config = config.sources_config
        self.sources_config_path = config.sources_config_path

        # Runtime collaborators
        self._source_repository = dependencies.source_repository
        self.sources_config_path = str(self._source_repository.path)
        self.llm = dependencies.llm

        services = dependencies.services
        self.planner = services.planner
        self.searcher = services.searcher
        self.ranker = services.ranker
        self.decider = services.decider
        self.guard = services.guard
        self.claim_initializer = services.claim_initializer
        self.search_planner = services.search_planner
        self._search_trace_cls: Type = services.search_trace_cls

        # Compile LangGraph for per-claim verification
        self.claim_graph = build_claim_graph(self._create_node_handlers())

    def _create_node_handlers(self) -> ClaimNodeHandlers:
        """Bind workflow node handlers for LangGraph compilation."""
        return ClaimNodeHandlers(
            initialize_claim=lambda state: initialize_claim(self, state),
            route_after_initialize=lambda state: route_after_initialize(self, state),
            plan_search=self._plan_search_node,
            execute_search=self._execute_search_node,
            evaluate_results=self._evaluate_results_node,
            route_after_evaluate=self._route_after_evaluate,
            finalize_search=self._finalize_search_node,
            cluster_evidence=self._cluster_evidence_node,
            evaluate_clusters=self._evaluate_clusters_node,
            validate_evidence=self._validate_evidence_node,
            route_after_validation=self._route_after_validation,
            generate_verdict=self._generate_verdict_node,
            update_source_reputation=self._update_source_reputation_node,
            finalize_verdict=self._finalize_verdict_node,
        )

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

    # LangGraph nodes -----------------------------------------------------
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
            "Running tool={} query='{}' domains={} time_range={} open_mode={}",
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
                "Search plan step '{}' failed: {}", plan_step.tool, error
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
                "Query translation to {} failed: {}", target_language, error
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

        logger.bind(component="agent", thread_id=thread_id).debug(
            "📝 信源评估提示词 (length={}):\n{}",
            len(prompt),
            prompt[:2000] + ("..." if len(prompt) > 2000 else ""),
        )

        llm = self.llm.with_config(metadata={"thread_id": thread_id})
        try:
            response = llm.invoke(prompt)
            content = getattr(response, "content", "").strip()
            
            logger.bind(component="agent", thread_id=thread_id).debug(
                "🤖 信源评估模型返回 (length={}):\n{}",
                len(content),
                content[:2000] + ("..." if len(content) > 2000 else ""),
            )
        except Exception as error:  # pragma: no cover - LLM failures
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Source assessment failed: {}", error
            )
            return {}

        parsed = self._parse_source_assessment_response(content, thread_id=thread_id)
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
                logger.warning("Failed to update sources.json: {}", error)
                return []

        return saved_domains

    def _parse_source_assessment_response(self, content: str, thread_id: Optional[str] = None) -> Dict[str, Any]:
        if not content:
            return {}

        if content.startswith("```"):
            lines = content.splitlines()
            if len(lines) >= 3:
                content = "\n".join(lines[1:-1]).strip()

        try:
            data = json.loads(content)
        except json.JSONDecodeError as error:
            logger.warning("Failed to parse source assessment response: {}", error)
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
        
        logger.bind(component="agent", thread_id=thread_id or "na").debug(
            "📊 信源评估解析详情: trusted_count={}, avoid_count={}, trusted_details={}, avoid_details={}",
            len(trusted_entries),
            len(avoid_entries),
            json.dumps(trusted_entries[:10], ensure_ascii=False, indent=2) if trusted_entries else "[]",
            json.dumps(avoid_entries[:10], ensure_ascii=False, indent=2) if avoid_entries else "[]",
        )
        
        logger.bind(component="agent", thread_id=thread_id or "na").info(
            "🧾 信源评估判定: trusted={} avoid={}",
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
        try:
            self._source_repository.save(self.sources_config)
            return True
        except Exception as e:
            logger.error(
                "Failed to save reputation scores to {}: {}",
                self._source_repository.path,
                e,
            )
            return False
