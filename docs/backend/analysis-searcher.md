# `src/core/searcher.py` Baseline Analysis

## Overview
`EnhancedSearcher` orchestrates the multi-step evidence gathering workflow consumed by `FactCheckAgent`. Responsibilities include:
- Defining the canonical search plans (`quick`, `standard`, `deep`) and the associated step constants.
- Managing tool clients (`ExaSearchTool`, `BochaSearchTool`, `WebFetchTool`, optional `MindSpiderSearchTool`) and maintaining derived whitelists (`official_domains`, `news_wire_domains`, etc).
- Executing search steps sequentially, aggregating and deduplicating evidence, and determining “early stop” conditions.
- Providing dedicated executors for individual strategies (whitelist search, timeline backtrack, official document lookup, cross-validation, reverse verification, social search).
- Normalising/merging results, parsing external tool responses, inferring time ranges, and trimming/annotating evidence payloads.
- Producing a `SearchTrace` object that logs each step for downstream summarisation.

## Key Entry Points
- `search(claim, key_elements, depth, thread_id)` – master workflow selecting plan, iterating steps with `_run_search_step`, computing early stop.
- Public executors used by LangGraph nodes or planner decisions:
  - `whitelist_search`, `timeline_backtrack_search`, `official_document_search`
  - `cross_validation_search`, `reverse_verification_search`, `social_media_search`
- Utility methods exposed for planner assessment:
  - `has_sufficient_evidence`, `summarize_evidence`, `estimate_new_information_gain`.

## Internal Helper Categories

1. **Domain selection & filtering**
   - `_select_domains`, `_merge_domain_lists`, `_extract_all_domains`, `_extract_domains_by_keys`, `_normalize_domain`.
   - Maintains mutable caches (`self.all_whitelist_domains`, `self.priority_domains`).

2. **Tool adapters**
   - `_run_exa_search`, `_parse_search_results`, `_fetch_web_content`, `_extract_urls_from_text`.
   - Hard-coded provider-specific logic (error prefixes, fallback parsing).

3. **Evidence transformation**
   - `_merge_evidence_lists`, `_deduplicate`, `_filter_by_recency`, `_attach_metadata`, `_convert_to_cards`.
   - Many functions mutate evidence dicts in place (adding `source_step`, `score`, etc).

4. **Scoring & heuristics**
   - `_score_domain`, `_score_article_freshness`, `_compute_relevance_weights`.
   - Configurable thresholds embedded as constants.

5. **Timeline & reverse search utilities**
   - `_extract_time_range`, `_format_query_variations`, `_backfill_official_sources`.

6. **MindSpider integration**
   - `_run_mindspider_if_enabled`, `_merge_mindspider_results` (guarded by `enable_mindspider` flag).

## Pain Points Identified
- **Monolithic structure**: Nearly 1k lines, interleaving orchestration, provider logic, and stateful utilities; difficult to modify or test in isolation.
- **Implicit contracts**: Evidence dictionaries gain ad-hoc fields (`source_step`, `metadata`, `score`, `similarity`) with no typed contract.
- **Mixed responsibilities**: Domain selection, tool invocation, evidence scoring, and knowledge-graph integration sit in a single class.
- **Side effects**: Direct logging, mutation of shared `sources_config`, reliance on global constants and environment (tool classes).
- **Duplicated logic**: Similar patterns for provider runtime checks, metadata merging, snippet truncation, etc.
- **Limited test seams**: Few pure functions; heavy reliance on network-bound tool clients makes smoke tests harder without stubs.

## Guardrails for Refactor
- Preserve external interface expected by planning/execution nodes (`search`, individual step methods, `SearchTrace` behaviour) while trimming unused helpers.
- Establish clean seams for tool execution (strategy classes or adapters per provider) and for evidence post-processing (pure utility module).
- Define lightweight data structures (e.g. dataclasses or TypedDicts) for evidence items and domain selection outputs to reduce implicit state coupling.
- Introduce dependency injection for tools and clock/timestamp generation to enable deterministic testing.

This baseline captures the existing shape of `searcher.py` prior to modularisation and will guide upcoming smoke-test design and component extraction.


