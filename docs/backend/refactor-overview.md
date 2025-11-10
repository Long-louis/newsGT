# Agent Workflow Overview

This document captures the current responsibilities and interactions inside the
backend agent implementation before refactoring. It is intended to act as a
baseline so that structural changes keep existing behaviour intact.

## Entry Points and Global State

- `src.core.agent.create_agent()` constructs a singleton `FactCheckAgent`.
- Construction eagerly loads configuration via `get_settings()`, sets up
  LangSmith/logging, creates an Azure OpenAI client, and parses
  `settings.sources_config_path` (defaults to `src/config/sources.json`).
- The FastAPI app in `src/api/main.py` stores the agent in a module-level global
  during startup (`lifespan` context). `EchoChamberAgent` is created with the
  same LLM and used on `/api/v1/verify` for deep-depth requests.

## Core Services

The agent directly instantiates and stores several collaborators:

| Service | Source | Purpose |
| ------- | ------ | ------- |
| Planner | `src/core/planner.py` | Claim extraction, prioritisation, search plan hints. |
| Searcher | `src/core/searcher.py` | Executes multi-step search workflow and returns evidence cards. |
| Ranker | `src/core/ranker.py` | Orders evidence prior to verdict. |
| Decider | `src/core/decider.py` | Produces verdicts from ranked evidence. |
| Guard | `src/core/guard.py` | Validates evidence and verdict quality. |
| Claim Initializer | `src/core/claim_initializer.py` | Produces fingerprints and initial state metadata. |
| Search Planner | `src/core/search_plan.py` | Builds `SearchPlanStep` list consumed by `_execute_search_node`. |

Each collaborator depends on the raw LLM client and/or the loaded sources
configuration. No explicit interfaces exist; the agent assumes concrete
implementations.

## LangGraph Workflow

`FactCheckAgent` builds a `StateGraph` for per-claim verification. The nodes
are defined as instance methods in the 2k+ line `agent.py`. The default routing
is:

1. `initialize_claim` → `_initialize_claim_node`  
   - Normalises fingerprints, determines search budget, sets up trace payloads.
2. Conditional route: either skip-to-finalise or continue searching.
3. `plan_search` → `_plan_search_node`  
   - Delegates to `SearchPlanner` for steps, updates history/trace.
4. `execute_search` → `_execute_search_node`  
   - Runs search batches via `EnhancedSearcher`, accumulates evidence/cards.
5. `evaluate_results` → `_evaluate_results_node`  
   - Checks sufficiency, deduplicates evidence, adjusts search loop strategy.
6. `finalize_search` → `_finalize_search_node`  
   - Consolidates evidence statistics and prepares for validation.
7. `cluster_evidence` / `evaluate_clusters`  
   - Optional clustering logic used for mindspider/echo workflow.
8. `validate_evidence` → `_validate_evidence_node`  
   - Uses `Guard` to ensure evidence quality or trigger retries.
9. `generate_verdict` → `_generate_verdict_node`  
   - Ranks evidence, invokes `Decider`, triggers mini-debates if conflicts.
10. `update_source_reputation`  
    - Mutates in-memory reputation scores based on outcomes.
11. `finalize_verdict` → `_finalize_verdict_node` → `END`  
    - Applies guardrails, assembles final response payload, logs summary.

All LangGraph nodes mutate a nested `ClaimVerificationState` dictionary.

## Persistence and Side Effects

- Sources reputation is stored in-memory on the agent and periodically flushed by
  `save_source_scores()`, which rewrites `sources.json`. The FastAPI endpoint
  wraps this call in an `asyncio.Lock`.
- Search traces and decision histories are accumulated on the fly; there is no
  durable storage beyond the final API response.

## Testing Baseline (Pre-refactor)

- `tests/test_e2e.py` exercises agent initialization and several quick searches.
- `tests/test_search_plan.py` covers planner behaviour.
- No dedicated regression asserts exist for the structured API response beyond
  the general cases above, motivating the baseline smoke test added alongside
  this document.

## Known Pain Points

- `src/core/agent.py` hosts orchestration, LangGraph definitions, IO helpers,
  and utility functions in a single class.
- Cross-cutting concerns (configuration IO, reputation updates, trace assembly)
  are interwoven with node logic, making it difficult to remove or replace
  pieces independently.
- Extensive direct mutation of shared state dictionaries increases coupling and
  makes reasoning about dependencies harder.

The upcoming refactor will modularise these responsibilities while ensuring the
public API (`FactCheckAgent.verify`, `create_agent`) remains unchanged and
current tests continue to pass.

