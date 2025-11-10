"""Search planning, execution, and clustering node mixins."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import json
import re
from typing import Dict, List, Optional, Any

from loguru import logger

from src.core.models import ClaimFingerprint, EvidenceCard, SearchPlanStep
from src.core.state import ClaimVerificationState


class SearchNodesMixin:
    """Implements search planning and execution nodes."""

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

        trace = state.get("search_trace") or self._search_trace_cls()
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
            "🧠 Planned {} search steps", len(plan_steps)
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
            "🚀 Executing search batch ({} total remaining, running {} steps)",
            len(plan_steps) - step_index,
            len(batch_steps),
        )

        aggregated_evidence = state.get("aggregated_evidence", [])
        new_evidence: List[Dict[str, Any]] = []
        new_cards: List[EvidenceCard] = []
        search_errors: List[str] = list(state.get("search_errors", []))
        trace = state.get("search_trace") or self._search_trace_cls()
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
                "✓ Search batch completed (new={}, total={}, high-tier={})",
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
            "✓ Search batch completed (new={}, total={}, high-tier={})",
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
            return {"evidence_clusters": {"category_map": {}, "category_descriptions": {}}}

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
            return {"evidence_clusters": {"category_map": {}, "category_descriptions": {}}}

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

            if "category_map" not in clusters or "category_descriptions" not in clusters:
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

    def _evaluate_clusters_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """
        [新节点] 评估聚类结果，判断证据间是否存在冲突。
        (此版本已修改，以适配新聚类节点的输出)
        """
        thread_id = state["thread_id"]
        clusters = state.get("evidence_clusters")

        if not clusters or not clusters.get("category_descriptions"):
            logger.bind(component="agent", thread_id=thread_id).info(
                "No cluster descriptions found, skipping cluster evaluation."
            )
            return {
                "cluster_evaluation": {"summary": "No clusters to evaluate.", "conflict": False}
            }

        logger.bind(component="agent", thread_id=thread_id).info(
            "Assessing evidence clusters..."
        )

        descriptions = clusters.get("category_descriptions", {})
        num_categories = len(descriptions)

        conflict = num_categories > 1

        summary_lines = []
        if num_categories == 0:
            summary = "未能从证据中提取有效事实类别。"
        elif num_categories == 1:
            summary = "证据被聚类为 1 个一致的核心事实。"
        else:
            summary = f"警告：证据被聚类为 {num_categories} 个不同的核心事实，可能存在冲突。"

        summary_lines.append(summary)

        for fact_id, desc in descriptions.items():
            summary_lines.append(f"- {fact_id}: {desc}")

        final_summary = "\n".join(summary_lines)

        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Cluster evaluation complete (Conflict={}): {}", conflict, summary
        )

        return {"cluster_evaluation": {"summary": final_summary, "conflict": conflict}}

