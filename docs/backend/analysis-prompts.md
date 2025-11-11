# Prompt & Orchestrator Baseline

## `src/config/prompts.py`

### Responsibilities
- Central repository for all LLM prompt templates used throughout the backend, covering planning, search, evaluation, ranking, verdict generation, clustering, and auxiliary tasks (claim enrichment, debunk queries, citation extraction).
- Provides lightweight helper functions (`get_*_prompt`) that format templates with runtime parameters (strings, JSON snippets).

### Structure
- Global string constants grouped by functional area (planner, search plan, evaluation, verdict, source assessment, ranking, etc.). Content mixes Chinese instructions with explicit JSON schemas.
- Multiple templates embed business rules (e.g., double-source policy, time-range constraints) and output validation guidance.
- Helper functions at bottom wrap `str.format` calls to guarantee consistent placeholder population.

### Pain Points
- Single 600+ line module; locating relevant prompt text is cumbersome.
- No documentation or categorisation beyond naming; some prompts share similar placeholders but have duplicated instructions.
- Template logic interleaves presentation and configuration (e.g., mindspider hints, optional sections) using inline string concatenation.
- No testing guard to ensure prompts remain valid JSON or that required placeholders exist.
- Adding new prompts or altering structure risks regressions across the codebase due to implicit coupling with mixins/services.

### Refactor Opportunities
1. Split into submodules (`prompts/planner.py`, `prompts/search.py`, `prompts/evaluation.py`, `prompts/verdict.py`, `prompts/tools.py`).
2. Adopt data classes or small builder functions for dynamic sections (e.g., conditional mindspider notes).
3. Introduce lint/test checks that render prompts with sample data to ensure JSON validity.
4. Centralise shared policy text (double-source rule, time-range guidance) to avoid drift.

## `src/core/agent/orchestrator.py`

### Responsibilities
- Defines `FactCheckAgent`, wiring together settings, LLM, planner/searcher/ranker/decider/guard components, and LangGraph node mixins.
- Builds the claim verification graph via `build_claim_graph` + `ClaimNodeHandlers`, delegating node logic to mixins (`SearchNodesMixin`, `EvaluationNodesMixin`, `ValidationNodesMixin`, `VerdictNodesMixin`).
- Provides shared helper methods consumed by mixins, including domain normalisation, evidence metrics, dynamic domain merging, trace formatting, and request ID generation.
- Manages persistence through `SourceConfigRepository` (`save_source_scores`) and exposes metadata (settings, sources config path).

### Key Sections
- **Initialisation**: loads settings, repository, dependencies bundle; stores references to all service collaborators.
- **Graph assembly**: `_create_node_handlers` binds mixin methods to LangGraph nodes; residual helper methods support node operation.
- **Utility methods**: `_merge_dynamic_domains`, `_calculate_evidence_stats`, `_format_results_for_source_assessment`, `_normalize_domain`, `_merge_evidence_cards`, etc.
- **Persistence**: `save_source_scores` now delegates to repository; still relies on mixing state mutations when nodes update reputation scores.

### Pain Points
- File remains >1k lines even after mixin extraction; houses numerous helper functions unrelated to orchestration.
- Many helpers manipulate complex nested structures (sources config, evidence cards) without encapsulation or typing.
- Mixins still reach into orchestrator for helpers, maintaining tight coupling and limiting reuse/testing.
- Logging and localisation are inconsistent (mix of English/Chinese/emojis).
- Request flow implicitly assumes synchronous operations; thread pools spawn without central management.

### Refactor Opportunities
1. Continue extracting helper domains (domain management, evidence aggregation) into dedicated service modules with tests.
2. Define typed interfaces for mixins to depend on (e.g., `SearchContext`, `EvidenceRepository`) rather than `self`.
3. Reduce `FactCheckAgent` responsibilities to orchestration, delegation, and persistence wiring.
4. Evaluate LangGraph node registration for declarative configuration vs. imperative binding, simplifying `_create_node_handlers`.

This baseline captures the current state prior to modularising prompts and finishing orchestrator cleanup, enabling targeted smoke tests and staged refactors.


