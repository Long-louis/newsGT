"""Search result evaluation node mixin."""

from __future__ import annotations

import json
import math
import time
from typing import Any, Dict, List, Optional

from dataclasses import asdict

from loguru import logger

from src.config.prompts import (
    get_result_quality_evaluation_prompt,
    get_search_evaluation_prompt,
)
from src.core.models import EvidenceCard
from src.core.state import ClaimVerificationState


class EvaluationNodesMixin:
    """Provides evaluation-related LangGraph nodes."""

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
                "搜索过程中发生 {} 个错误:\n{}",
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
        detailed_evidence = self._format_evidence_details(evidence_cards)
        new_evidence_samples = self._format_new_evidence_samples(new_cards)

        # 调用LLM评估结果质量
        quality_evaluation_result = self._evaluate_result_quality(
            claim_summary=claim_summary,
            evidence_summary=evidence_summary,
            detailed_evidence=detailed_evidence,
            metric_lines=metric_lines,
            new_evidence_samples=new_evidence_samples,
            thread_id=thread_id,
        )

        logger.bind(component="agent", thread_id=thread_id).info(
            "🤖 质量评估模型返回: {}",
            json.dumps(quality_evaluation_result, ensure_ascii=False),
        )

        logger.bind(component="agent", thread_id=thread_id).info(
            "📋 检索指标详情 total={} official={} dynamic_high={} independent={} new={} remain_steps={} errors={} elapsed={:.2f}s",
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
            "📝 质量评估详情 usable={} score={:.2f} recommendation={} official_needed={} strengths={} weaknesses={} follow_up={} tweaks={}",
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
                "⚙️ 采用强制动作: {} (原因: {})",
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
        detailed_evidence: str,
        metric_lines: str,
        new_evidence_samples: str,
        thread_id: str,
    ) -> Dict[str, Any]:
        """Use LLM to evaluate search result quality and usability."""
        prompt = get_result_quality_evaluation_prompt(
            claim_summary=claim_summary,
            evidence_summary=evidence_summary,
            detailed_evidence=detailed_evidence,
            metric_lines=metric_lines,
            new_evidence_samples=new_evidence_samples,
        )

        logger.bind(component="agent", thread_id=thread_id).debug(
            "📝 质量评估提示词 (length={}):\n{}",
            len(prompt),
            prompt[:2000] + ("..." if len(prompt) > 2000 else ""),
        )

        llm = self.llm.with_config(metadata={"thread_id": thread_id})
        try:
            response = llm.invoke(prompt)
            content = getattr(response, "content", "").strip()
            
            logger.bind(component="agent", thread_id=thread_id).debug(
                "🤖 质量评估模型返回 (length={}):\n{}",
                len(content),
                content[:2000] + ("..." if len(content) > 2000 else ""),
            )
            
            parsed = self._parse_quality_evaluation_response(content)
            return parsed
        except Exception as error:
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Result quality evaluation LLM fallback due to error: {}", error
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
            logger.warning("Failed to parse quality evaluation response: {}", error)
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

    def _format_evidence_details(
        self, evidence_cards: List[EvidenceCard], limit: int = 8
    ) -> str:
        """Provide richer evidence details for prompts."""
        if not evidence_cards:
            return "- 暂无详细证据"

        lines: List[str] = []
        for idx, card in enumerate(evidence_cards[:limit], 1):
            tier = card.tier or "unknown"
            title = (card.title or "No title").strip()
            lines.append(f"{idx}. [{tier}] {title[:100]}")
            if card.domain:
                lines.append(f"   来源: {card.domain}")
            if card.published_at:
                lines.append(f"   时间: {card.published_at}")
            snippet = (card.snippet or "").strip()
            if snippet:
                lines.append(f"   摘要: {snippet[:220]}")
            if card.url:
                lines.append(f"   URL: {card.url}")
            lines.append("")

        if len(evidence_cards) > limit:
            lines.append(f"... 还有 {len(evidence_cards) - limit} 条证据未展示")

        return "\n".join(lines).strip()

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
                "Evaluation LLM fallback due to error: {}", error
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