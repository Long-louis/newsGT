# Search & Verdict Node Baseline (Pre-Refactor)

## Scope
- `src/core/agent/nodes/search.py`
- `src/core/agent/nodes/verdict.py`

These mixins host the majority of LangGraph node implementations for search execution, evidence clustering, verdict generation, and source reputation updates. They are designed to be mixed into `FactCheckAgent` and directly mutate the shared `ClaimVerificationState`.

## SearchNodesMixin Breakdown

- **Planning**: `_plan_search_node` builds a search plan via `self.search_planner.build_plan`. It mutates `decision_history`, seeds trace payloads, and fabricates a `ClaimFingerprint` when missing.
- **Execution**: `_execute_search_node` drives batches of `SearchPlanStep`s. Key behaviors:
  - Handles “open” EXA search with dynamic domain feedback via `_assess_open_search_results`.
  - Runs remaining steps concurrently using `ThreadPoolExecutor`, with hard-coded timeouts.
  - Aggregates evidence with private helpers on `EnhancedSearcher` (`_merge_evidence_lists`) and on the mixin itself (`_merge_evidence_cards`, `_calculate_evidence_stats`).
  - Tracks dynamic trusted domains, search errors, and trace payload mutation in-place.
- **Clustering**: `_cluster_evidence_node` prompts the LLM to cluster evidence snippets. Contains extensive prompt-building logic and defensive parsing for fenced JSON.
- **Cluster Evaluation**: `_evaluate_clusters_node` infers conflicts from the cluster summaries and emits a simplified `cluster_evaluation`.

### Key Dependencies
- Relies on `self.searcher`, `self._search_trace_cls`, and multiple mixin-private helpers.
- Heavy usage of mutable state keys: `decision_history`, `trace_payload`, `dynamic_trusted_domains`, `source_assessment_notes`.
- Calls into `self.llm` directly for clustering prompt execution.

### Pain Points
- Single 500+ line module, mixing orchestration, IO, prompt templating, and data munging.
- ThreadPool logic embedded alongside trace construction; difficult to test deterministically.
- Dynamic trusted domain logic duplicated with verdict/reputation flows.
- Clustering prompt & parsing logic tightly coupled; hard to reuse or mock.

## VerdictNodesMixin Breakdown

- **Source Selection**: `_select_top_sources`, `_build_diff_summary`, `_format_cards_for_prompt` perform evidence summarisation and snippet formatting.
- **Conflict Handling**: `_detect_conflict` & `_split_evidence_for_debate` inspect snippets and metadata to decide whether to trigger a debate.
- **Mini Debate**: `_run_mini_debate` invokes `get_verdict_debate_prompt`, parses LLM output, and patches the current verdict with debate results.
- **Verdict Assembly**: `_generate_verdict_node` orchestrates ranking, decider invocation, fallback generation, and conflict resolution (including calling `_run_mini_debate`).
- **Reputation Update**: `_update_source_reputation_node` performs a Kalman-style update directly on `self.sources_config`, printing debug output and iterating deeply nested JSON structure.
- **Finalization**: `_finalize_verdict_node` (located in orchestrator) depends on outputs of this mixin; reputation updates feed into `save_source_scores`.

### Key Dependencies
- Uses `self.ranker`, `self.decider`, `self.guard`, and `self.sources_config` directly.
- Hard-coded constants for reputation updates and logging side effects (`print` call remains).
- Interacts with `src/config/prompts.py` and expects specific response schemas from the debate prompt.

### Pain Points
- 600+ line file combining domain reputation math, LLM prompt orchestration, and verdict state shaping.
- Mutates global configuration (`sources_config`) inline without abstraction; low cohesion.
- Several helper methods (`_select_top_sources`, `_build_diff_summary`, etc.) are pure but embedded inside the mixin, limiting reuse/testing.
- Dead/legacy relics: leftover `print(domain_updates.items())`, references to “第 3 版修正”.

## Cross-Cutting Observations

- Both mixins depend on shared helper methods defined elsewhere (`_merge_evidence_cards`, `_calculate_evidence_stats`) leading to tight coupling with `FactCheckAgent`.
- Logging is verbose and often mixes Chinese & emoji markers—consider standardising once modules are split.
- State dictionary keys are used implicitly; no typed contract exists for what each node expects/produces.

## Immediate Refactor Opportunities

1. **Module Decomposition**
   - Extract pure helper utilities (domain scoring, card formatting, clustering prompt builders) into dedicated modules with unit coverage.
   - Move reputation update logic into a repository/service using the new `SourceConfigRepository`.
2. **Interface Isolation**
   - Introduce thin data classes or typed dicts for trace payload entries, dynamic domains, cluster outputs.
   - Wrap LLM interactions in dedicated adapters to stub during tests.
3. **Error Handling**
   - Centralise timeout/exception handling for search steps rather than inlining in `_execute_search_node`.
   - Replace raw `print` statements and ensure failure paths return consistent structures.
4. **State Mutation Discipline**
   - Minimise direct mutation of `self.sources_config`; return structured updates for higher-level orchestration to apply.
   - Clearly document required/produced keys per node prior to refactor (see smoke tests).

## Test Gaps to Address Pre-Refactor

- No direct smoke tests cover clustering JSON parsing or debate fallback—existing e2e relies on live LLM behaviour.
- Reputation update path lacks automated checks, increasing regression risk when pruning logic.
- Search batch execution concurrency isn't exercised deterministically; need fixtures/stubs for planner/searcher to simulate results.

This baseline should guide the upcoming modularisation so incremental refactors can be validated against documented behaviours.


