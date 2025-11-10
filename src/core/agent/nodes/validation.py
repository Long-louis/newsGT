"""Validation node mixin."""

from __future__ import annotations

from typing import Any, Dict

from loguru import logger

from src.core.state import ClaimVerificationState


class ValidationNodesMixin:
    """Provides evidence validation nodes."""

    def _validate_evidence_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        """Validate evidence quality and compliance."""
        evidence_list = state.get("evidence_list", state.get("aggregated_evidence", []))
        evidence_cards = state.get("evidence_cards", [])
        thread_id = state["thread_id"]

        logger.bind(component="agent", thread_id=thread_id).info(
            "🛡️ Validating evidence quality..."
        )
        evidence_validation = self.guard.validate_evidence(
            evidence_list, thread_id=thread_id
        )
        logger.bind(component="agent", thread_id=thread_id).info(
            "✓ Evidence validation: {} (issues={})",
            evidence_validation.get("reason"),
            evidence_validation.get("issues"),
        )

        trace_payload = state.get("trace_payload")
        if state.get("return_trace"):
            merged_payload = dict(trace_payload or {})
            merged_payload["evidence_validation"] = evidence_validation
        else:
            merged_payload = trace_payload
        metrics = self._compute_evidence_metrics(evidence_cards)

        independence_passed = (
            metrics.get("official_count", 0) >= 1
            or metrics.get("independent_sources", 0) >= 2
        )
        validation_issues = list(evidence_validation.get("issues", []))
        if not independence_passed:
            validation_issues.append("未满足双证据规则（缺少独立或官方来源）")

        validation_passed = evidence_validation.get("passed", False) and independence_passed
        retry_count = state.get("retry_count", 0)
        max_retries = state.get("max_retries", 2)
        updated_history = list(state.get("decision_history", []))
        validation_notes = evidence_validation.get("reason", "")

        if validation_passed:
            updated_history.append("validate:pass")
        return {
                "evidence_validation": {**evidence_validation, "issues": validation_issues},
            "trace_payload": merged_payload,
                "validation_outcome": "proceed",
                "validation_notes": validation_notes,
                "retry_count": 0,
                "decision_history": updated_history,
            }

        new_retry_count = retry_count + 1
        outcome = "retry" if new_retry_count <= max_retries else "fail"
        updated_history.append(f"validate:{outcome}")

        updates: Dict[str, Any] = {
            "evidence_validation": {**evidence_validation, "issues": validation_issues},
            "trace_payload": merged_payload,
            "validation_outcome": outcome,
            "validation_notes": validation_notes,
            "retry_count": new_retry_count,
            "decision_history": updated_history,
        }

        if outcome == "fail":
            updates.update(
                {
                    "needs_human_review": True,
                    "preliminary_verdict": {
                        "verdict": "unverified",
                        "confidence": 0.15,
                        "evidence_summary": "未满足双证据规则，建议人工进一步核查。",
                        "key_sources": [],
                        "reasoning": "自动验证流程无法收集到满足独立性要求的证据。",
                        "caveats": validation_issues or ["缺少充分证据"],
                    },
                }
            )

        return updates

    def _route_after_validation(self, state: ClaimVerificationState) -> str:
        outcome = state.get("validation_outcome", "proceed")
        if outcome not in {"proceed", "retry", "fail"}:
            return "proceed"
        return outcome
