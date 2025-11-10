"""Claim initialization helpers for constrained-autonomy fact checking."""

from __future__ import annotations

import json
import time
from typing import Any, Dict, List, Optional

from langchain_openai import AzureChatOpenAI
from loguru import logger

from src.config.prompts import get_claim_element_enrich_prompt
from src.core.models import ClaimFingerprint


class ClaimInitializer:
    """Derives structured fingerprints and search budgets for a claim."""

    def __init__(self, llm: AzureChatOpenAI):
        self.llm = llm

    def initialize(
        self,
        claim_info: Dict[str, Any],
        depth: str,
        thread_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        claim_text = self._safe_str(claim_info.get("claim"))
        key_elements = claim_info.get("key_elements", {}) or {}

        fingerprint = self._build_fingerprint(claim_info)
        decision_events: List[str] = []

        if (
            claim_text
            and self._should_attempt_enrich(key_elements, fingerprint)
        ):
            enriched = self._enrich_key_elements(claim_text, thread_id)
            if enriched:
                key_elements = {**key_elements, **enriched}
                claim_info = {**claim_info, "key_elements": key_elements}
                fingerprint = self._build_fingerprint(
                    {"claim": claim_text, "key_elements": key_elements}
                )
                decision_events.append("init:enriched")
                logger.bind(component="claim_initializer", thread_id=thread_id or "na").info(
                    "关键要素补齐: subject=%s, event_time=%s",
                    key_elements.get("subject") or "未知",
                    key_elements.get("event_time") or key_elements.get("claim_time") or "未知",
                )

        started_at = time.time()

        allow_auto_continue = (
            claim_text
            and (not fingerprint.is_verifiable)
            and fingerprint.issues
            and any("缺少" in issue for issue in fingerprint.issues)
        )
        needs_human_review = not fingerprint.is_verifiable
        if allow_auto_continue:
            fingerprint.is_verifiable = True
            fingerprint.issues = list(
                dict.fromkeys(
                    fingerprint.issues + ["auto-continued-with-missing-elements"]
                )
            )
            needs_human_review = False
            decision_events.append("init:auto_continue")
            logger.bind(component="claim_initializer", thread_id=thread_id or "na").warning(
                "缺少关键要素但允许继续执行 (issues=%s)",
                fingerprint.issues,
            )

        logger.bind(component="claim_initializer", thread_id=thread_id or "na").debug(
            "Fingerprint derived (verifiable=%s, issues=%s)",
            fingerprint.is_verifiable,
            fingerprint.issues,
        )

        state_updates: Dict[str, Any] = {
            "fingerprint": fingerprint,
            "search_round": 0,
            "max_search_rounds": self._max_rounds_for_depth(depth),
            "decision_history": decision_events,
            "retry_count": 0,
            "max_retries": 2,
            "started_at": started_at,
            "time_budget_seconds": self._time_budget_for_depth(depth),
            "last_search_timestamp": started_at,
            "needs_human_review": needs_human_review,
            "aggregated_evidence": [],
            "evidence_cards": [],
            "new_evidence_cards": [],
            "search_errors": [],
            "evaluation_metrics": {},
            "last_new_evidence_count": 0,
        }

        if not fingerprint.is_verifiable:
            state_updates["preliminary_verdict"] = {
                "verdict": "unverified",
                "confidence": 0.2,
                "evidence_summary": "该主张缺少关键要素，建议人工复核。",
                "key_sources": [],
                "reasoning": "初始化流程判定主张不可直接核查，需要人工介入。",
                "caveats": fingerprint.issues or ["claim flagged as unverifiable"],
            }

        return state_updates

    def _build_fingerprint(self, claim_info: Dict[str, Any]) -> ClaimFingerprint:
        claim_text = self._safe_str(claim_info.get("claim"))
        key_elements = claim_info.get("key_elements", {}) or {}

        subject = self._safe_str(key_elements.get("subject"))
        event_type = self._safe_str(
            key_elements.get("event_type") or key_elements.get("action")
        )
        timeframe = self._first_non_empty(
            key_elements.get("event_time"),
            key_elements.get("claim_time"),
            key_elements.get("time"),
        )
        numeric_value = self._safe_str(key_elements.get("value"))
        location = self._safe_str(key_elements.get("location"))

        entities = self._collect_entities(key_elements)
        if not entities and subject:
            entities.append(subject)

        topics = self._collect_topics(claim_info, key_elements)

        critical_gaps = []
        if not claim_text:
            critical_gaps.append("缺少主张文本")
        if not subject:
            critical_gaps.append("缺少主体")
        if not event_type:
            critical_gaps.append("缺少事件描述")
        if not (timeframe or numeric_value or location):
            critical_gaps.append("缺少可验证的时间、数值或地点线索")

        optional_gaps = []
        if not location:
            optional_gaps.append("缺少地点信息")

        issues = critical_gaps + optional_gaps
        is_verifiable = len(critical_gaps) == 0

        modality = "assertive" if event_type else "unknown"

        return ClaimFingerprint(
            text=claim_text,
            entities=entities,
            event_type=event_type or None,
            modality=modality,
            timeframe=timeframe or None,
            numeric_value=numeric_value or None,
            location=location or None,
            topics=topics,
            is_verifiable=is_verifiable,
            issues=issues,
        )

    def _should_attempt_enrich(
        self, key_elements: Dict[str, Any], fingerprint: ClaimFingerprint
    ) -> bool:
        if key_elements and any(self._safe_str(v) for v in key_elements.values()):
            return False
        if not fingerprint.issues:
            return False
        return any("缺少" in issue for issue in fingerprint.issues)

    def _enrich_key_elements(
        self, claim_text: str, thread_id: Optional[str]
    ) -> Dict[str, Any]:
        prompt = get_claim_element_enrich_prompt(claim_text)
        llm = (
            self.llm.with_config(metadata={"thread_id": thread_id})
            if thread_id
            else self.llm
        )
        try:
            response = llm.invoke(prompt)
            raw_content = getattr(response, "content", "").strip()
            payload = self._parse_llm_json(raw_content)
            if isinstance(payload, dict):
                cleaned = {
                    key: self._safe_str(payload.get(key, ""))
                    for key in [
                        "subject",
                        "action",
                        "value",
                        "event_time",
                        "claim_time",
                        "location",
                    ]
                }
                if any(cleaned.values()):
                    return cleaned
        except Exception as error:  # pragma: no cover - 网络/LLM失败
            logger.bind(component="claim_initializer", thread_id=thread_id or "na").warning(
                "关键要素补齐失败: {}", error
            )
        return {}

    def _parse_llm_json(self, content: str) -> Any:
        if content.startswith("```"):
            lines = content.splitlines()
            if len(lines) >= 3:
                content = "\n".join(lines[1:-1])
        return json.loads(content)

    def _collect_entities(self, key_elements: Dict[str, Any]) -> List[str]:
        entities: List[str] = []
        for key in ("entities", "subject", "actor", "organization", "company"):
            value = key_elements.get(key)
            for item in self._listify(value):
                normalized = self._safe_str(item)
                if normalized and normalized not in entities:
                    entities.append(normalized)
        return entities

    def _collect_topics(
        self, claim_info: Dict[str, Any], key_elements: Dict[str, Any]
    ) -> List[str]:
        topics: List[str] = []
        for candidate in self._listify(key_elements.get("topics")):
            normalized = self._safe_str(candidate)
            if normalized and normalized not in topics:
                topics.append(normalized)

        domain_categories = key_elements.get("domain_categories")
        if isinstance(domain_categories, dict):
            for candidate in self._listify(domain_categories.get("topics")):
                normalized = self._safe_str(candidate)
                if normalized and normalized not in topics:
                    topics.append(normalized)

        source_candidates = [
            claim_info.get("source_type"),
            key_elements.get("source_type"),
            key_elements.get("domain"),
        ]
        for candidate in source_candidates:
            normalized = self._safe_str(candidate)
            if normalized and normalized not in topics:
                topics.append(normalized)

        return topics[:3]

    def _listify(self, value: Any) -> List[Any]:
        if value is None:
            return []
        if isinstance(value, list):
            return value
        return [value]

    def _safe_str(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, (int, float)):
            return str(value)
        if isinstance(value, str):
            return value.strip()
        return ""

    def _first_non_empty(self, *values: Any) -> str:
        for value in values:
            text = self._safe_str(value)
            if text:
                return text
        return ""

    def _max_rounds_for_depth(self, depth: str) -> int:
        return {"quick": 2, "standard": 3, "deep": 3}.get(depth, 3)

    def _time_budget_for_depth(self, depth: str) -> int:
        return {"quick": 20, "standard": 30, "deep": 45}.get(depth, 30)


def create_claim_initializer(llm: AzureChatOpenAI) -> ClaimInitializer:
    """Factory function to create ClaimInitializer."""
    return ClaimInitializer(llm)


