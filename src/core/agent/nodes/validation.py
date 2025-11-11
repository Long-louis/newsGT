"""Validation node mixin."""

from __future__ import annotations

from typing import Any, Dict, List

from loguru import logger

from src.core.models import EvidenceCard
from src.core.state import ClaimVerificationState


class ValidationNodesMixin:
    """Provides rule-based evidence validation."""

    def _validate_evidence_node(self, state: ClaimVerificationState) -> Dict[str, Any]:
        """Apply deterministic quality checks to collected evidence."""

        thread_id = state["thread_id"]
        evidence_cards: List[EvidenceCard] = state.get("evidence_cards", [])
        search_errors = state.get("search_errors", [])

        logger.bind(component="agent", thread_id=thread_id).info(
            "🛡️ Running rule-based evidence validation (items={})",
            len(evidence_cards),
        )

        metrics = self._compute_evidence_metrics(evidence_cards)
        blocking_issues: List[str] = []
        warning_issues: List[str] = []

        if not evidence_cards:
            blocking_issues.append("未检索到任何证据")

        if (
            metrics.get("official_count", 0) < 1
            and metrics.get("independent_sources", 0) < 2
        ):
            blocking_issues.append(
                "未满足双证据规则：需要至少1个官方来源或2个独立高可信来源"
            )

        missing_urls = sum(1 for card in evidence_cards if not card.url)
        if missing_urls:
            blocking_issues.append(f"存在 {missing_urls} 条证据缺少有效链接")

        missing_dates = sum(1 for card in evidence_cards if not card.published_at)
        if missing_dates:
            warning_issues.append(f"有 {missing_dates} 条证据缺少发布时间信息")

        if search_errors:
            warning_issues.append(
                f"检索过程中出现 {len(search_errors)} 个错误: {'; '.join(search_errors[:3])}"
            )

        validation_passed = not blocking_issues
        outcome = "proceed" if validation_passed else "fail"
        validation_notes = (
            "静态规则校验通过"
            if validation_passed
            else "检测到阻塞性问题，建议人工复核"
        )

        validation_result = {
            "passed": validation_passed,
            "issues": blocking_issues,
            "warnings": warning_issues,
            "metrics": metrics,
            "notes": validation_notes,
        }

        trace_payload = state.get("trace_payload")
        if state.get("return_trace"):
            merged_payload = dict(trace_payload or {})
            merged_payload["evidence_validation"] = validation_result
        else:
            merged_payload = trace_payload

        logger.bind(component="agent", thread_id=thread_id).info(
            "✅ Validation {} (issues={}, warnings={})",
            "passed" if validation_passed else "failed",
            len(blocking_issues),
            len(warning_issues),
        )

        if blocking_issues:
            logger.bind(component="agent", thread_id=thread_id).warning(
                "Blocking validation issues: {}",
                "; ".join(blocking_issues),
            )
        if warning_issues:
            logger.bind(component="agent", thread_id=thread_id).debug(
                "Validation warnings: {}",
                "; ".join(warning_issues),
            )

        return {
            "evidence_validation": validation_result,
            "trace_payload": merged_payload,
            "validation_outcome": outcome,
            "validation_notes": validation_notes,
            "needs_human_review": not validation_passed,
        }

    def _route_after_validation(self, state: ClaimVerificationState) -> str:
        outcome = state.get("validation_outcome", "proceed")
        if outcome not in {"proceed", "fail"}:
            return "proceed"
        return outcome
