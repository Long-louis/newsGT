# Evaluation Pipeline Baseline (`src/core/agent/nodes/evaluation.py`)

## Responsibilities
- Drive the LangGraph evaluation phase: inspect accumulated evidence, invoke quality assessment prompts, and determine the next workflow action (`continue`, `expand`, or `finalize`).
- Assemble metrics describing current search state (counts, errors, elapsed time) and format them into human/LLM-readable summaries.
- Coordinate LLM interactions for result quality scoring (`get_result_quality_evaluation_prompt`) and for follow-up planning advice (`get_search_evaluation_prompt`).
- Update `ClaimVerificationState` with decision history, trace payloads, and structured evaluation output (quality assessment, feedback hints).

## Primary Entry Points
- `_evaluate_results_node(state)` – Core node executed after search batches. Computes metrics, performs LLM evaluation, applies forced policies (double-source rule, max rounds, time budget), logs details, and returns updated state fragments.
- `_route_after_evaluate(state)` – Interprets `next_action` to choose the following graph branch, accounting for exhausted plan steps.

## Supporting Helpers
- Prompt/LLM helpers:
  - `_evaluate_result_quality`, `_parse_quality_evaluation_response`
  - `_llm_decide_next_action`, `_parse_decision_response`
  - `_format_quality_evaluation_for_prompt`
- Metrics & summaries:
  - `_build_evidence_summary`, `_format_new_evidence_samples`, `_format_metric_lines`
  - `_compute_evidence_metrics` (defined in orchestrator but consumed here)
  - `_format_metric_lines` (recently relocated into this mixin)
- Decision orchestration:
  - `_route_after_validation` (in validation mixin) feeds into this stage; evaluation appends history entries and feedback markers (`feedback:need_official`, etc.).

## State Contract Expectations
- Consumes: `evidence_cards`, `new_evidence_cards`, `search_errors`, `decision_history`, `trace_payload`, `max_search_rounds`, `time_budget_seconds`, `fingerprint`, etc.
- Produces: `next_action`, `decision_history`, `evaluation_metrics`, `result_quality_evaluation`, updated `trace_payload`.
- Mutates logs heavily via `logger.bind(...).info/warning`, mixing Chinese descriptions and emoji.

## Pain Points
- File remains ~500 lines with interwoven concerns (metric calc, prompt formatting, policy rules).
- Strong coupling with `FactCheckAgent` private helpers (`_compute_evidence_metrics`, `_select_top_sources` via verdict mixin) and direct `self.llm` usage.
- Numerous inline policy constants (max retries, forced actions) embedded in `_evaluate_results_node`.
- LLM error handling falls back to coarse defaults but duplicates logic for both quality evaluation and decision prompts.
- `trace_payload` mutation is manual and error-prone; no schema enforcement.

## Refactor Opportunities
1. **Modularise**: Separate pure metric/report builders from LLM adapters to ease testing.
2. **Typed State**: Introduce dataclasses or TypedDicts for evaluation inputs/outputs to reduce reliance on string keys.
3. **Policy Engine**: Externalise forced-action rules for configurability and clarity.
4. **Logging Consistency**: Centralise log formatting (severity, language, emoji use) for easier parsing.
5. **LLM Abstraction**: Wrap quality and decision prompts in injectable services; unit tests can mock return payloads without touching `self.llm`.

This snapshot provides the baseline understanding needed before designing smoke tests and restructuring the evaluation pipeline.


