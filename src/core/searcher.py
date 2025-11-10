"""Enhanced multi-step search strategy for fact checking"""

import json
import re
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from langchain_openai import AzureChatOpenAI
from loguru import logger

from src.config.prompts import get_citation_extractor_prompt
from src.core.domain_selector import DomainSelector
from src.tools.bocha_search import BochaSearchTool
from src.tools.exa_search import ExaSearchTool
from src.tools.mindspider_search import MindSpiderSearchTool
from src.tools.web_fetch import WebFetchTool


class SearchTrace:
    """Record of search process for debugging and transparency."""
    
    def __init__(self):
        self.steps: List[Dict[str, Any]] = []
    
    def add_step(self, step_name: str, query: str, results: Any, metadata: Dict | None = None):
        step = {
            "step": step_name,
            "query": query,
            "timestamp": datetime.now().isoformat(),
            "results_count": len(results) if isinstance(results, list) else 0,
            "metadata": metadata or {},
        }
        self.steps.append(step)
    
    def get_summary(self) -> str:
        summary = f"Search completed in {len(self.steps)} steps:\n"
        for step in self.steps:
            summary += f"- {step['step']}: {step['results_count']} results\n"
        return summary


class EnhancedSearcher:
    """LangGraph-friendly searcher with dynamic planning and domain selection."""

    STEP_WHITELIST = "whitelist_priority"
    STEP_TIMELINE = "timeline_backtrack"
    STEP_OFFICIAL = "official_documents"
    STEP_CROSS_VALIDATION = "cross_validation"
    STEP_REVERSE = "reverse_verification"
    STEP_SOCIAL = "social_media"

    SEARCH_PLANS = {
        "quick": [STEP_WHITELIST, STEP_TIMELINE],
        "standard": [STEP_WHITELIST, STEP_TIMELINE, STEP_OFFICIAL, STEP_CROSS_VALIDATION],
        "deep": [
            STEP_WHITELIST,
            STEP_TIMELINE,
            STEP_OFFICIAL,
            STEP_CROSS_VALIDATION,
            STEP_SOCIAL,
            STEP_REVERSE,
        ],
    }
    
    def __init__(
        self,
        llm: AzureChatOpenAI,
        sources_config: Dict[str, Any],
        *,
        enable_mindspider: bool = False,
    ):
        self.llm = llm
        self.sources_config = sources_config
        self.enable_mindspider = enable_mindspider
        self.exa_tool = ExaSearchTool()
        self.bocha_tool = BochaSearchTool()
        self.fetch_tool = WebFetchTool()
        self.mindspider_tool = MindSpiderSearchTool() if enable_mindspider else None
        self.domain_selector = DomainSelector(llm, sources_config)

        self.all_whitelist_domains = self._extract_all_domains(sources_config)
        self.official_domains = self._extract_domains_by_keys(["official", "tier1_official"])
        self.news_wire_domains = self._extract_domains_by_keys(["news_wire", "tier2_wire"])

        # Backward compatibility with legacy config tiers
        if not self.official_domains:
            self.official_domains = self._extract_domains_by_keys(["tier1_official"])
        if not self.news_wire_domains:
            self.news_wire_domains = self._extract_domains_by_keys(["tier2_wire"])

        if not self.all_whitelist_domains:
            priority = self.official_domains + self.news_wire_domains
            self.all_whitelist_domains = list(dict.fromkeys(priority))

        self.priority_domains = list(
            dict.fromkeys(self.official_domains + self.news_wire_domains)
        )

    def build_search_plan(self, depth: str) -> List[str]:
        return self.SEARCH_PLANS.get(depth, self.SEARCH_PLANS["standard"])
    
    def search(
        self,
        claim: str,
        key_elements: Dict[str, Any],
        depth: str = "standard",
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        logger.bind(component="searcher", thread_id=thread_id).info(
            "🔍 Starting search: claim='{}' depth={}",
            claim[:100],
            depth,
        )
        trace = SearchTrace()
        aggregated_evidence: List[Dict[str, Any]] = []
        plan = self.build_search_plan(depth)
        early_stop = False

        for step_name in plan:
            logger.bind(component="searcher", thread_id=thread_id).info(
                "🔎 Running search step: {}",
                step_name,
            )
            new_evidence = self._run_search_step(
                step_name=step_name,
                claim=claim,
                key_elements=key_elements,
                aggregated_evidence=aggregated_evidence,
                trace=trace,
                thread_id=thread_id,
            )
            logger.bind(component="searcher", thread_id=thread_id).info(
                "✅ Search step completed: {} found {} results",
                step_name,
                len(new_evidence),
            )
            aggregated_evidence = self._merge_evidence_lists(aggregated_evidence, new_evidence)

            if self.has_sufficient_evidence(aggregated_evidence) and step_name != self.STEP_REVERSE:
                early_stop = True
                logger.bind(component="searcher", thread_id=thread_id).info(
                    "⏹️ Early stop triggered: sufficient evidence found"
                )
                break
        
        logger.bind(component="searcher", thread_id=thread_id).info(
            "🏁 Search completed: total_evidence={} early_stop={}",
            len(aggregated_evidence),
            early_stop,
        )
        return {
            "evidence": aggregated_evidence,
            "trace": trace,
            "early_stop": early_stop,
        }

    # ------------------------------------------------------------------ #
    # Public search executors
    # ------------------------------------------------------------------ #
    def whitelist_search(
        self,
        claim: str,
        key_elements: Dict[str, Any],
        *,
        source_type: Optional[str] = None,
        providers_override: Optional[List[str]] = None,
        include_domains: Optional[List[str]] = None,
        time_range: Optional[Dict[str, Optional[str]]] = None,
        num_results: int = 10,
        trace: Optional[SearchTrace] = None,
        thread_id: Optional[str] = None,
        enforce_domain_filter: bool = True,
        dynamic_domains: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        query = claim

        event_time = key_elements.get("event_time", "")
        claim_time = key_elements.get("claim_time", "")
        legacy_time = key_elements.get("time", "")
        inferred_range = time_range or self._extract_time_range(
            event_time or claim_time or legacy_time
        )

        # Allow planner-provided domains to override automatic selection (Exa only)
        dynamic_domains = [
            domain.strip()
            for domain in (dynamic_domains or [])
            if isinstance(domain, str) and domain.strip()
        ]

        selected_domains = include_domains or self._select_domains(
            claim=claim,
            key_elements=key_elements,
            thread_id=thread_id,
            fallback=self.all_whitelist_domains,
            limit=50,
        )
        if dynamic_domains:
            selected_domains = self._merge_domain_lists(dynamic_domains, selected_domains)
        if not selected_domains:
            selected_domains = self.all_whitelist_domains

        if enforce_domain_filter:
            filtered_domains = selected_domains or None
        else:
            filtered_domains = None

        if providers_override:
            providers = [
                provider.lower()
                for provider in providers_override
                if isinstance(provider, str) and provider.strip()
            ]
        else:
            providers = self._determine_search_providers(
                claim=claim,
                key_elements=key_elements,
                source_type=source_type,
            )

        if not providers:
            providers = ["exa"]

        aggregated: List[Dict[str, Any]] = []
        provider_counts: Dict[str, int] = {}
        provider_errors: Dict[str, str] = {}

        for provider in providers:
            try:
                display_query = (
                    query.replace("\n", " ") if isinstance(query, str) else str(query)
                )
                logger.bind(component="searcher", thread_id=thread_id).debug(
                    "🔎 Running whitelist search with provider: {} query='{}'",
                    provider,
                    display_query,
                )
                if provider == "exa":
                    result_text = self.exa_tool._run(
                        query=query,
                        num_results=num_results,
                        include_domains=filtered_domains,
                        start_published_date=inferred_range.get("start")
                        if inferred_range
                        else None,
                        end_published_date=inferred_range.get("end")
                        if inferred_range
                        else None,
                    )
                    if result_text.startswith("Error"):
                        provider_errors[provider] = result_text
                        evidence = []
                        logger.bind(component="searcher", thread_id=thread_id).warning(
                            "⚠️ Exa search error: {}",
                            result_text[:100],
                        )
                    else:
                        evidence = self._parse_search_results(
                            result_text,
                            self.STEP_WHITELIST,
                            provider,
                        )
                        logger.bind(component="searcher", thread_id=thread_id).debug(
                            "✅ Exa search completed: found {} results",
                            len(evidence),
                        )
                elif provider == "bocha":
                    result_text = self.bocha_tool._run(
                        query=query,
                        count=num_results,
                    )
                    if result_text.startswith(("Error", "Bocha search failed", "Bocha Web Search is not configured")):
                        provider_errors[provider] = result_text
                        evidence = []
                        logger.bind(component="searcher", thread_id=thread_id).warning(
                            "⚠️ Bocha search error: {}",
                            result_text[:100],
                        )
                    else:
                        evidence = self._parse_search_results(
                            result_text,
                            self.STEP_WHITELIST,
                            provider,
                        )
                        logger.bind(component="searcher", thread_id=thread_id).debug(
                            "✅ Bocha search completed: found {} results",
                            len(evidence),
                        )
                else:
                    continue

                provider_counts[provider] = len(evidence)
                aggregated = self._merge_evidence_lists(aggregated, evidence)
            except Exception as err:  # pragma: no cover - network errors
                provider_errors[provider] = str(err)
                logger.bind(component="searcher", thread_id=thread_id).error(
                    "❌ Provider {} search exception: {}",
                    provider,
                    str(err),
                )

        if trace:
            trace.add_step(
                "Whitelist Search",
                query,
                aggregated,
                {
                    "providers": providers,
                    "provider_counts": provider_counts,
                    "errors": provider_errors,
                    "domains": f"{len(filtered_domains or [])} filtered domains"
                    if filtered_domains
                    else "all domains",
                    "time_range": time_range,
                    "filter_mode": "strict" if enforce_domain_filter else "open",
                },
            )

        logger.bind(component="searcher", thread_id=thread_id).info(
            "📋 Whitelist search completed: query='{}' providers={} total_results={} provider_counts={} errors={} filter_mode={} dynamic_domains={}",
            query[:80],
            providers,
            len(aggregated),
            provider_counts,
            list(provider_errors.keys()) if provider_errors else [],
            "strict" if enforce_domain_filter else "open",
            dynamic_domains[:5] if dynamic_domains else [],
            )

        return aggregated
    
    def timeline_backtrack_search(
        self,
        claim: str,
        previous_evidence: List[Dict[str, Any]],
        *,
        trace: Optional[SearchTrace] = None,
        thread_id: Optional[str] = None,
        max_articles: int = 3,
    ) -> List[Dict[str, Any]]:
        if not previous_evidence:
            logger.bind(component="searcher", thread_id=thread_id).info(
                "⏰ Timeline backtrack skipped: no previous evidence"
            )
            if trace:
                trace.add_step(
                    "Timeline Backtrack",
                    "No prior evidence to analyze",
                    [],
                    {"earliest_dates": []},
                )
            return []
        
        sorted_evidence = sorted(
            previous_evidence, key=lambda x: x.get("published_date", "9999")
        )
        earliest_articles = sorted_evidence[:max_articles]
        new_evidence: List[Dict[str, Any]] = []
        
        for article in earliest_articles:
            try:
                content = self.fetch_tool._run(article["url"], use_cache=True)
                citation_prompt = get_citation_extractor_prompt(content[:3000])
                llm_for_step = (
                    self.llm.with_config(metadata={"thread_id": thread_id})
                    if thread_id
                    else self.llm
                )
                response = llm_for_step.invoke(citation_prompt)

                try:
                    citations = json.loads(response.content)
                    for org in citations.get("organizations", [])[:3]:
                        domains = self.official_domains or self._select_domains(
                            claim, key_elements={}, thread_id=thread_id, fallback=self.priority_domains
                        )
                        org_results = self.exa_tool._run(
                            query=f"{org} {claim}",
                            num_results=5,
                            include_domains=domains,
                        )
                        evidence = self._parse_search_results(
                            org_results,
                            self.STEP_TIMELINE,
                            "exa",
                        )
                        new_evidence.extend(evidence)
                except json.JSONDecodeError:
                    continue
            except Exception:  # pragma: no cover - network/file errors
                continue
        
        if trace:
            trace.add_step(
                "Timeline Backtrack",
            f"Analyzed {len(earliest_articles)} earliest articles",
            new_evidence,
                {"earliest_dates": [a.get("published_date") for a in earliest_articles]},
        )
        
        logger.bind(component="searcher", thread_id=thread_id).info(
            "⏰ Timeline backtrack completed: analyzed_articles={} found_results={}",
            len(earliest_articles),
            len(new_evidence),
        )
        
        return new_evidence
    
    def official_document_search(
        self,
        claim: str,
        *,
        num_results: int = 5,
        trace: Optional[SearchTrace] = None,
        thread_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = f"{claim} official statement"
        domains = self.official_domains or self._select_domains(
            claim, key_elements={}, thread_id=thread_id, fallback=self.priority_domains
        )
        try:
            result_text = self.exa_tool._run(
                query=query,
                num_results=num_results,
                include_domains=domains,
            )
            evidence = self._parse_search_results(
                result_text,
                self.STEP_OFFICIAL,
                "exa",
            )
            if trace:
                trace.add_step(
                    "Official Document Search",
                query,
                evidence,
                    {"domains": "official_only"},
            )
            logger.bind(component="searcher", thread_id=thread_id).info(
                "📄 Official document search completed: query='{}' found_results={}",
                query[:80],
                len(evidence),
            )
            return evidence
        except Exception as err:  # pragma: no cover
            logger.bind(component="searcher", thread_id=thread_id).warning(
                "⚠️ Official document search failed: query='{}' error={}",
                query[:80],
                str(err),
            )
            if trace:
                trace.add_step(
                    "Official Document Search",
                    query,
                    [],
                    {"error": str(err)},
                )
            return []
    
    def cross_validation_search(
        self,
        claim: str,
        key_elements: Dict[str, Any],
        *,
        include_domains: Optional[List[str]] = None,
        num_results: int = 5,
        max_variations: int = 2,
        trace: Optional[SearchTrace] = None,
        thread_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        variations: List[str] = [claim]
        if key_elements.get("subject") and key_elements.get("value"):
            variations.append(f"{key_elements['subject']} {key_elements['value']}")
        
        event_time = key_elements.get("event_time", "") or key_elements.get("claim_time", "")
        if key_elements.get("subject") and event_time:
            variations.append(f"{key_elements['subject']} {event_time}")

        selected_domains = include_domains or self._select_domains(
            claim=claim,
            key_elements=key_elements,
            thread_id=thread_id,
            fallback=self.all_whitelist_domains,
            limit=50,
        )
        if not selected_domains:
            selected_domains = self.all_whitelist_domains

        all_evidence: List[Dict[str, Any]] = []
        for variant_query in variations[:max_variations]:
            try:
                result_text = self.exa_tool._run(
                    query=variant_query,
                    num_results=num_results,
                    include_domains=selected_domains,
                )
                evidence = self._parse_search_results(
                    result_text,
                    self.STEP_CROSS_VALIDATION,
                    "exa",
                )
                all_evidence.extend(evidence)
            except Exception:
                continue
        
        if trace:
            trace.add_step(
                "Cross Validation",
                f"Tested {min(len(variations), max_variations)} keyword variations",
            all_evidence,
                {"variations": variations[:max_variations]},
        )
        
        logger.bind(component="searcher", thread_id=thread_id).info(
            "🔀 Cross validation search completed: variations_tested={} found_results={}",
            min(len(variations), max_variations),
            len(all_evidence),
        )
        
        return all_evidence

    def mindspider_social_search(
        self,
        claim: str,
        key_elements: Dict[str, Any],
        *,
        platforms: Optional[List[str]] = None,
        num_results: int = 5,
        trace: Optional[SearchTrace] = None,
        thread_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not self.enable_mindspider or not self.mindspider_tool:
            logger.bind(component="mindspider_search", thread_id=thread_id).debug(
                "MindSpider social search disabled; returning empty result"
            )
            if trace:
                trace.add_step(
                    "MindSpider Social Search",
                    claim,
                    [],
                    {
                        "platforms": platforms or [],
                        "results_count": 0,
                        "disabled": True,
                    },
                )
            return []

        logger.bind(component="mindspider_search", thread_id=thread_id).info(
            "Executing MindSpider social search claim='{}' platforms={} num_results={}",
            claim[:80],
            platforms,
            num_results,
        )
        results = self.mindspider_tool.search(
            claim=claim,
            key_elements=key_elements,
            num_results=num_results,
            platforms=platforms,
        )

        if trace:
            trace.add_step(
                "MindSpider Social Search",
                claim,
                results,
                {
                    "platforms": platforms or [],
                    "results_count": len(results),
                },
            )

        return results

    def mindspider_sentiment_search(
        self,
        claim: str,
        key_elements: Dict[str, Any],
        *,
        platforms: Optional[List[str]] = None,
        num_results: int = 5,
        trace: Optional[SearchTrace] = None,
        thread_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Backward compatible alias for legacy planner steps."""
        return self.mindspider_social_search(
            claim=claim,
            key_elements=key_elements,
            platforms=platforms,
            num_results=num_results,
            trace=trace,
            thread_id=thread_id,
        )
    
    def reverse_verification_search(
        self,
        claim: str,
        *,
        include_domains: Optional[List[str]] = None,
        num_results: int = 3,
        trace: Optional[SearchTrace] = None,
        thread_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        debunk_queries = [
            f"{claim[:50]} 辟谣",
            f"{claim[:50]} 澄清",
            f"{claim[:50]} fact check",
            f"{claim[:50]} debunk",
        ]
        
        selected_domains = include_domains or self._select_domains(
            claim=claim,
            key_elements={"source_type": "debunk"},
            thread_id=thread_id,
            fallback=self.all_whitelist_domains,
            limit=50,
        )
        if not selected_domains:
            selected_domains = self.all_whitelist_domains

        all_evidence: List[Dict[str, Any]] = []
        for query in debunk_queries:
            try:
                result_text = self.exa_tool._run(
                    query=query,
                    num_results=num_results,
                    include_domains=selected_domains,
                )
                evidence = self._parse_search_results(
                    result_text,
                    self.STEP_REVERSE,
                    "exa",
                )
                all_evidence.extend(evidence)
            except Exception:
                continue
        
        if trace:
            trace.add_step(
                "Reverse Verification",
            "Searched for debunking/corrections",
            all_evidence,
                {"queries": debunk_queries},
            )
        
        logger.bind(component="searcher", thread_id=thread_id).info(
            "🔄 Reverse verification search completed: queries_tested={} found_results={}",
            len(debunk_queries),
            len(all_evidence),
        )
        
        return all_evidence
    
    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    def _determine_search_providers(
        self,
        claim: str,
        key_elements: Dict[str, Any],
        source_type: Optional[str] = None,
    ) -> List[str]:
        """Select search providers based on language and claim type."""
        normalized_source = (source_type or key_elements.get("source_type") or "").lower()
        is_news_context = normalized_source in {"", "news", "news_wire", "media"}

        domain_categories = key_elements.get("domain_categories")
        region_hints: List[str] = []
        if isinstance(domain_categories, dict):
            regions = domain_categories.get("regions")
            if isinstance(regions, str):
                regions = [regions]
            if isinstance(regions, list):
                region_hints = [
                    str(item).strip().lower()
                    for item in regions
                    if isinstance(item, str) and item.strip()
                ]

        providers: List[str] = []
        has_china = "china" in region_hints
        has_global = "global" in region_hints

        if has_china:
            providers.append("bocha")
            if has_global:
                providers.append("exa")
        else:
            providers.append("exa")

        if not providers:
            providers.append("exa")

        # Preserve order while removing duplicates
        return list(dict.fromkeys(providers))

    def _run_search_step(
        self,
        step_name: str,
        claim: str,
        key_elements: Dict[str, Any],
        aggregated_evidence: List[Dict[str, Any]],
        trace: SearchTrace,
        thread_id: Optional[str],
    ) -> List[Dict[str, Any]]:
        if step_name == self.STEP_WHITELIST:
            return self.whitelist_search(
                claim,
                key_elements,
                source_type=key_elements.get("source_type"),
                num_results=self._dynamic_result_count(
                    base=10,
                    aggregated_evidence=aggregated_evidence,
                ),
                trace=trace,
                thread_id=thread_id,
            )
        if step_name == self.STEP_TIMELINE:
            return self.timeline_backtrack_search(
                claim,
                aggregated_evidence,
                trace=trace,
                thread_id=thread_id,
            )
        if step_name == self.STEP_OFFICIAL:
            return self.official_document_search(
                claim,
                num_results=5 if self.count_high_tier_sources(aggregated_evidence) else 7,
                trace=trace,
                thread_id=thread_id,
            )
        if step_name == self.STEP_CROSS_VALIDATION:
            high_tier = self.count_high_tier_sources(aggregated_evidence)
            return self.cross_validation_search(
                claim,
                key_elements,
                num_results=7 if high_tier < 2 else 4,
                max_variations=3 if high_tier == 0 else 2,
                trace=trace,
                thread_id=thread_id,
            )
        if step_name == self.STEP_SOCIAL:
            return self.mindspider_social_search(
                claim,
                key_elements,
                num_results=5,
                trace=trace,
                thread_id=thread_id,
            )
        if step_name == self.STEP_REVERSE:
            return self.reverse_verification_search(
                claim,
                trace=trace,
                thread_id=thread_id,
            )

        raise ValueError(f"Unknown search step: {step_name}")

    def _dynamic_result_count(
        self,
        base: int,
        aggregated_evidence: List[Dict[str, Any]],
    ) -> int:
        high_tier = self.count_high_tier_sources(aggregated_evidence)
        if high_tier == 0:
            return base + 5
        if high_tier == 1:
            return base + 2
        return base

    def has_sufficient_evidence(self, evidence: List[Dict[str, Any]]) -> bool:
        official_count = 0
        high_tier_count = 0

        for item in evidence:
            url = item.get("url", "")
            if self._matches_domain(url, self.official_domains):
                official_count += 1
                high_tier_count += 1
            elif self._matches_domain(url, self.news_wire_domains):
                high_tier_count += 1

        return official_count >= 1 or high_tier_count >= 2

    def count_high_tier_sources(
        self,
        evidence: List[Dict[str, Any]],
        extra_domains: Optional[List[str]] = None,
    ) -> int:
        total = 0
        priority_domains = (
            self._merge_domain_lists(extra_domains, self.priority_domains)
            if extra_domains
            else self.priority_domains
        )
        for item in evidence:
            url = item.get("url", "")
            if self._matches_domain(url, priority_domains):
                total += 1
        return total

    @staticmethod
    def _merge_domain_lists(
        primary: Optional[List[str]],
        secondary: Optional[List[str]],
    ) -> List[str]:
        merged: List[str] = []
        seen = set()
        for domain in (primary or []) + (secondary or []):
            if not domain:
                continue
            if domain not in seen:
                merged.append(domain)
                seen.add(domain)
        return merged

    @staticmethod
    def _merge_evidence_lists(
        existing: List[Dict[str, Any]],
        new_items: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        if not new_items:
            return existing

        seen_urls = {item.get("url") for item in existing if item.get("url")}
        merged = list(existing)
        for item in new_items:
            url = item.get("url")
            if url and url in seen_urls:
                continue
            merged.append(item)
            if url:
                seen_urls.add(url)
        return merged

    def _select_domains(
        self,
        claim: str,
        key_elements: Dict[str, Any],
        thread_id: Optional[str],
        fallback: List[str],
        limit: int,
    ) -> List[str]:
        try:
            selected = self.domain_selector.select_domains(
                claim=claim,
                key_elements=key_elements,
                max_domains=limit,
                thread_id=thread_id,
            )
        except Exception:
            selected = []

        cleaned = [domain for domain in selected if domain]
        if not cleaned:
            cleaned = fallback or self.priority_domains or self.all_whitelist_domains

        # Preserve order while deduplicating
        deduped = []
        seen = set()
        for domain in cleaned:
            if domain and domain not in seen:
                deduped.append(domain)
                seen.add(domain)
        return deduped[:limit]

    @staticmethod
    def _extract_all_domains(sources_config: Dict[str, Any]) -> List[str]:
        domains: List[str] = []
        for tier_config in sources_config.values():
            for entry in tier_config.get("domains", []):
                domain = entry.get("url") if isinstance(entry, dict) else entry
                if domain:
                    domains.append(domain)
        # Preserve order while removing duplicates
        return list(dict.fromkeys(domains))

    def _extract_domains_by_keys(self, keys: List[str]) -> List[str]:
        domains: List[str] = []
        for key in keys:
            tier = self.sources_config.get(key, {})
            for entry in tier.get("domains", []):
                domain = entry.get("url") if isinstance(entry, dict) else entry
                if domain:
                    domains.append(domain)
        return list(dict.fromkeys(domains))

    @staticmethod
    def _matches_domain(url: str, domains: List[str]) -> bool:
        if not url:
            return False
        return any(domain and domain in url for domain in domains)

    @staticmethod
    def _extract_time_range(time_str: str) -> Dict[str, Optional[str]]:
        if not time_str or time_str == "Unknown":
            end_date = datetime.now()
            start_date = end_date - timedelta(days=90)
            return {"start": start_date.strftime("%Y-%m-%d"), "end": end_date.strftime("%Y-%m-%d")}
        
        import dateparser

        parsed = dateparser.parse(time_str)
        if parsed:
            start_date = parsed - timedelta(days=7)
            end_date = parsed + timedelta(days=7)
            return {"start": start_date.strftime("%Y-%m-%d"), "end": end_date.strftime("%Y-%m-%d")}
        
        return {"start": None, "end": None}
    
    @staticmethod
    def _parse_search_results(
        result_text: str,
        source_step: str,
        provider: str,
    ) -> List[Dict[str, Any]]:
        evidence: List[Dict[str, Any]] = []
        lines = result_text.split("\n")
        current_result: Dict[str, Any] = {}
        
        expected_index = 1
        for line in lines:
            match = re.match(r"^\[(\d+)\]\s", line)
            if match and int(match.group(1)) == expected_index:
                if current_result:
                    current_result["source_step"] = source_step
                    current_result["search_provider"] = provider
                    evidence.append(current_result)
                current_result = {}
                current_result["title"] = line.split("]", 1)[1].strip()
                expected_index += 1
            elif line.startswith("URL:"):
                current_result["url"] = line.replace("URL:", "").strip()
            elif line.startswith("Published:"):
                current_result["published_date"] = line.replace("Published:", "").strip()
            elif line.startswith("Author:"):
                current_result["author"] = line.replace("Author:", "").strip()
            elif line.startswith("Snippet:"):
                current_result["snippet"] = line.replace("Snippet:", "").strip()
        
        if current_result:
            current_result["source_step"] = source_step
            current_result["search_provider"] = provider
            evidence.append(current_result)
        
        return evidence


def create_searcher(
    llm: AzureChatOpenAI,
    sources_config: Dict[str, Any],
    *,
    enable_mindspider: bool = False,
) -> EnhancedSearcher:
    return EnhancedSearcher(
        llm,
        sources_config,
        enable_mindspider=enable_mindspider,
    )

