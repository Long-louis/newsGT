"""Search planning, execution, and clustering node mixins."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Dict, List

from loguru import logger

from src.core.models import ClaimFingerprint, EvidenceCard, SearchPlanStep
from src.core.state import ClaimVerificationState


class SearchNodesMixin:
    """Implements the simplified single-round search workflow."""

    _DEFAULT_MAX_STEPS = 4
    _QUICK_MAX_STEPS = 3
    _DEEP_MAX_STEPS = 5

    def _max_steps_for_depth(self, depth: str) -> int:
        normalized = (depth or "standard").lower()
        if normalized == "quick":
            return self._QUICK_MAX_STEPS
        if normalized == "deep":
            return self._DEEP_MAX_STEPS
        return self._DEFAULT_MAX_STEPS

    def _execute_search_node(self, state: ClaimVerificationState) -> Dict[str, Any]:
        """Run a single, fixed search pass and record detailed telemetry."""

        thread_id = state["thread_id"]
        depth = state.get("depth", "standard")
        claim_info = state["claim"]
        fingerprint = state.get("fingerprint")
        if fingerprint is None:
            fingerprint = ClaimFingerprint(text=claim_info.get("claim", ""))

        start_time = time.perf_counter()

        planned_steps: List[SearchPlanStep] = self.search_planner.build_plan(
            fingerprint=fingerprint,
            depth=depth,
            search_round=0,
            decision_history=[],
            thread_id=thread_id,
        )
        max_steps = self._max_steps_for_depth(depth)
        plan_steps = planned_steps[:max_steps]

        trace = self._search_trace_cls()
        trace_payload = {"steps": []} if state.get("return_trace") else None

        aggregated_evidence: List[Dict[str, Any]] = []
        evidence_cards: List[EvidenceCard] = []
        search_errors: List[str] = []
        source_assessment_notes = []
        dynamic_trusted = list(state.get("dynamic_trusted_domains", []))

        logger.bind(component="agent", thread_id=thread_id).info(
            "🧠 Planned single-round search (depth={}, planned_steps={}, max_steps={})",
            depth,
            len(planned_steps),
            max_steps,
        )

        if not plan_steps:
            logger.bind(component="agent", thread_id=thread_id).warning(
                "No search steps produced by planner; continuing with empty evidence"
            )
            duration = round(time.perf_counter() - start_time, 2)
            metadata = {
                "steps_planned": 0,
                "steps_executed": 0,
                "duration_seconds": duration,
                "evidence_total": 0,
                "official_sources": 0,
                "high_tier_sources": 0,
                "errors": [],
            }
            if trace_payload is not None:
                trace_payload["plan"] = []
                trace_payload["search_metrics"] = metadata
            return {
                "aggregated_evidence": aggregated_evidence,
                "evidence_cards": evidence_cards,
                "evidence_list": aggregated_evidence,
                "dynamic_trusted_domains": dynamic_trusted,
                "source_assessment_notes": source_assessment_notes,
                "search_errors": search_errors,
                "trace_payload": trace_payload,
                "search_trace": trace,
                "search_metadata": metadata,
            }

        key_elements = claim_info.get("key_elements", {})
        executed_steps = 0
        dynamic_trusted_set = set(dynamic_trusted)

        if trace_payload is not None:
            trace_payload["plan"] = [
                {
                    "tool": step.tool,
                    "query": step.query,
                    "rationale": step.rationale,
                }
                for step in plan_steps
            ]

        for index, plan_step in enumerate(plan_steps):
            is_open_search = index == 0 and plan_step.tool == "exa_search"
            try:
                evidence, trace_info = self._run_planned_step(
                    plan_step,
                    claim_info,
                    key_elements,
                    fingerprint,
                    depth,
                    thread_id,
                    dynamic_trusted,
                    is_open_search,
                )
            except Exception as error:  # pragma: no cover - network/runtime failure
                trace_info = {
                    "step_label": self._step_label(plan_step.tool),
                    "query": plan_step.query,
                    "results_count": 0,
                    "error": str(error),
                }
                evidence = []

            if is_open_search and evidence:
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
                            "step": self._step_label(plan_step.tool),
                            "assessment": summary_assessment,
                        }
                    )

            step_cards = self._to_evidence_cards(
                evidence,
                plan_step.tool,
                dynamic_trusted_set,
            )

            aggregated_evidence = self.searcher._merge_evidence_lists(
                aggregated_evidence,
                evidence,
            )
            evidence_cards = self._merge_evidence_cards(evidence_cards, step_cards)

            if trace_payload is not None:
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
                trace_payload.setdefault("steps", []).append(step_entry)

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

            executed_steps += 1

        metrics = self._compute_evidence_metrics(evidence_cards)
        duration = round(time.perf_counter() - start_time, 2)
        metadata = {
            "steps_planned": len(planned_steps),
            "steps_executed": executed_steps,
            "duration_seconds": duration,
            "evidence_total": metrics.get("total", 0),
            "official_sources": metrics.get("official_count", 0),
            "high_tier_sources": metrics.get("high_tier_count", 0),
            "errors": search_errors,
        }

        logger.bind(component="agent", thread_id=thread_id).info(
            "🔎 Single-round search finished (executed_steps={} evidence={} official={} duration={}s)",
            executed_steps,
            metrics.get("total", 0),
            metrics.get("official_count", 0),
            duration,
        )

        if search_errors:
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Search encountered {} issues: {}",
                len(search_errors),
                "; ".join(search_errors[:3]),
            )

        if trace_payload is not None:
            trace_payload["search_metrics"] = metadata

        return {
            "aggregated_evidence": aggregated_evidence,
            "evidence_cards": evidence_cards,
            "evidence_list": aggregated_evidence,
            "dynamic_trusted_domains": dynamic_trusted,
            "source_assessment_notes": source_assessment_notes,
            "search_errors": search_errors,
            "trace_payload": trace_payload,
            "search_trace": trace,
            "search_metadata": metadata,
        }

    def _route_after_search(self, state: ClaimVerificationState) -> str:
        """Choose next node after search based on depth configuration."""

        depth = (state.get("depth") or "standard").lower()
        if depth == "deep":
            logger.bind(component="agent", thread_id=state["thread_id"]).info(
                "Routing to cluster step for deep verification"
            )
            return "cluster"

        logger.bind(component="agent", thread_id=state["thread_id"]).info(
            "Routing directly to validation after search"
        )
        return "validate"

    def _cluster_evidence_node(self, state: ClaimVerificationState) -> Dict[str, Any]:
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
            return {
                "evidence_clusters": {"category_map": {}, "category_descriptions": {}}
            }

        logger.bind(component="agent", thread_id=thread_id).info(
            "📊 Clustering {} evidence cards...", len(evidence_cards)
        )

        raw_data_list = []
        for i, card in enumerate(evidence_cards):
            content_parts = []
            title = card.title or ""
            if title.lower() not in ["", "no title", "untitled"]:
                content_parts.append(title.strip())

            if card.extracted_facts:
                facts = [f.strip() for f in card.extracted_facts if f.strip()]
                content_parts.extend(facts)
            else:
                snippet = card.snippet or ""
                if snippet.strip():
                    content_parts.append(snippet.strip()[:250])

            fact_content = " | ".join(content_parts)
            fact_content = fact_content.replace("\n", " ").replace("\r", " ")

            if len(fact_content) < 10:
                continue

            raw_data_list.append(
                {
                    "input_id": f"ID_{i}",
                    "source_url": card.url or "",
                    "fact_content": fact_content,
                }
            )

        if not raw_data_list:
            logger.bind(component="agent", thread_id=thread_id).warning(
                "All evidence cards were filtered out due to low content quality."
            )
            return {
                "evidence_clusters": {"category_map": {}, "category_descriptions": {}}
            }

        raw_data_json_string = json.dumps(raw_data_list, ensure_ascii=False, indent=2)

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

        try:
            response = self.llm.invoke(cluster_prompt)
            content = getattr(response, "content", "{}").strip()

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

            if (
                "category_map" not in clusters
                or "category_descriptions" not in clusters
            ):
                raise ValueError("Missing 'category_map' or 'category_descriptions'")

            logger.bind(component="agent", thread_id=thread_id).info(
                "✓ Clustering complete: Found {} categories.",
                len(clusters.get("category_descriptions", {})),
            )

        except Exception as error:
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Evidence clustering failed to parse: {}. Response snippet: {}",
                error,
                content[:200] if "content" in locals() else "",
            )
            clusters = {"category_map": {}, "category_descriptions": {}}

        return {"evidence_clusters": clusters}
