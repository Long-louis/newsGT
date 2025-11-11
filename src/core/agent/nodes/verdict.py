"""Verdict generation and reputation update mixin."""

from __future__ import annotations

import time
from collections import Counter
from typing import Any, Dict, List, Optional

from loguru import logger

from src.core.models import EvidenceCard
from src.core.state import ClaimVerificationState


class VerdictNodesMixin:
    """Generates final verdicts and maintains source reputation scores."""

    def _select_top_sources(
        self, evidence_cards: List[EvidenceCard], limit: int = 3
    ) -> List[Dict[str, Any]]:
        if not evidence_cards:
            return []

        tier_weight = {
            "official": 5,
            "news_wire": 4,
            "dynamic_high": 3,
            "priority": 2,
            "other": 1,
        }

        def sort_key(card: EvidenceCard) -> tuple[int, str]:
            weight = tier_weight.get((card.tier or "").lower(), 0)
            date_key = card.published_at or ""
            return (weight, date_key)

        top_cards = sorted(evidence_cards, key=sort_key, reverse=True)[:limit]
        sources: List[Dict[str, Any]] = []
        for card in top_cards:
            sources.append(
                {
                    "url": card.url,
                    "title": card.title or "No title",
                    "quote": (card.snippet or "")[:200],
                    "tier": card.tier or "unknown",
                }
            )
        return sources

    @staticmethod
    def _score_card_for_reputation(card: EvidenceCard) -> float:
        tier_scores = {
            "official": 0.95,
            "news_wire": 0.9,
            "dynamic_high": 0.8,
            "priority": 0.7,
            "other": 0.55,
        }
        return tier_scores.get((card.tier or "").lower(), 0.5)

    def _apply_reputation_measurement(self, domain: str, score: float) -> bool:
        normalized = self._normalize_domain(domain)
        if not normalized:
            return False

        updated = False
        for category_data in self.sources_config.values():
            if not isinstance(category_data, dict):
                continue
            domains = category_data.get("domains")
            if not isinstance(domains, list):
                continue
            for entry in domains:
                if not isinstance(entry, dict):
                    continue
                source_url = entry.get("url") or entry.get("domain")
                entry_normalized = self._normalize_domain(source_url)
                if not entry_normalized:
                    continue
                if (
                    normalized not in entry_normalized
                    and entry_normalized not in normalized
                ):
                    continue

                observations = int(entry.get("observations", 0))
                mean = float(entry.get("mean", 0.5))
                variance = float(entry.get("variance", 0.4))

                new_mean = (mean * observations + score) / (observations + 1)
                entry["mean"] = round(new_mean, 4)
                entry["variance"] = round(max(0.01, variance * 0.9), 4)
                entry["observations"] = observations + 1
                entry["last_updated"] = time.strftime(
                    "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                )
                updated = True
        return updated

    def _update_source_reputation_node(
        self, state: ClaimVerificationState
    ) -> Dict[str, Any]:
        thread_id = state["thread_id"]
        evidence_cards: List[EvidenceCard] = state.get("evidence_cards", [])

        if not evidence_cards:
            logger.bind(component="agent", thread_id=thread_id).info(
                "Skipping reputation update: no evidence cards collected."
            )
            return {}

        domain_scores: Dict[str, List[float]] = {}
        for card in evidence_cards:
            if not card.domain:
                continue
            domain_scores.setdefault(card.domain, []).append(
                self._score_card_for_reputation(card)
            )

        updated_domains = 0
        for domain, scores in domain_scores.items():
            measurement = sum(scores) / len(scores)
            if self._apply_reputation_measurement(domain, measurement):
                updated_domains += 1

        logger.bind(component="agent", thread_id=thread_id).info(
            "� Reputation update summary: domains={}, updated={}",
            len(domain_scores),
            updated_domains,
        )

        return {
            "reputation_updates": {
                "domains_considered": sorted(domain_scores.keys()),
                "domains_updated": updated_domains,
            }
        }

    def _compose_evidence_summary(
        self,
        metrics: Dict[str, Any],
        validation: Dict[str, Any],
        clusters: Optional[Dict[str, Any]],
    ) -> str:
        lines: List[str] = [
            f"共整理 {metrics.get('total', 0)} 条证据，其中官方来源 {metrics.get('official_count', 0)} 条，高可信来源 {metrics.get('high_tier_count', 0)} 条，独立来源 {metrics.get('independent_sources', 0)} 条。"
        ]

        issues = validation.get("issues") or []
        if issues:
            lines.append(f"注意：{'；'.join(issues[:2])}")

        warnings = validation.get("warnings") or []
        if warnings:
            lines.append(f"提示：{'；'.join(warnings[:2])}")

        if clusters and clusters.get("category_descriptions"):
            lines.append(
                f"聚类结果：{len(clusters['category_descriptions'])} 个核心事实主题。"
            )

        return "\n".join(lines)

    def _compose_reasoning_text(
        self, metrics: Dict[str, Any], validation_passed: bool
    ) -> str:
        parts: List[str] = []
        if validation_passed:
            if metrics.get("official_count", 0) >= 1:
                parts.append("存在官方来源直接佐证")
            if metrics.get("independent_sources", 0) >= 2:
                parts.append("多个独立高可信来源相互印证")
            if not parts:
                parts.append("证据数量有限，建议补充更多可靠来源")
        else:
            parts.append("证据未满足完整性约束，需要人工复核")
        return "；".join(parts)

    def _summarize_clusters(
        self,
        clusters: Optional[Dict[str, Any]],
        evidence_cards: List[EvidenceCard],
    ) -> Optional[Dict[str, Any]]:
        if not clusters:
            return None

        category_map = clusters.get("category_map") or {}
        descriptions = clusters.get("category_descriptions") or {}
        if not category_map or not descriptions:
            return None

        counts = Counter(category_map.values())
        categories: List[Dict[str, Any]] = []
        for category_id, description in descriptions.items():
            mapped_ids = [
                input_id for input_id, cid in category_map.items() if cid == category_id
            ]
            sample_sources: List[Dict[str, Any]] = []
            for input_id in mapped_ids[:3]:
                try:
                    index = int(input_id.split("_")[-1])
                except ValueError:
                    continue
                if 0 <= index < len(evidence_cards):
                    card = evidence_cards[index]
                    sample_sources.append(
                        {
                            "url": card.url,
                            "title": card.title or "No title",
                        }
                    )

            categories.append(
                {
                    "id": category_id,
                    "description": description,
                    "evidence_count": counts.get(category_id, 0),
                    "sample_sources": sample_sources,
                }
            )

        if not categories:
            return None

        categories.sort(key=lambda item: item.get("evidence_count", 0), reverse=True)
        return {
            "total_categories": len(categories),
            "categories": categories,
        }

    def _finalize_verdict_node(self, state: ClaimVerificationState) -> Dict[str, Any]:
        thread_id = state["thread_id"]
        claim_text = state.get("claim", {}).get("claim", "")
        evidence_cards: List[EvidenceCard] = state.get("evidence_cards", [])
        validation = state.get("evidence_validation", {}) or {}
        clusters = state.get("evidence_clusters")

        metrics = self._compute_evidence_metrics(evidence_cards)
        validation_passed = bool(validation.get("passed"))
        blocking_issues = validation.get("issues") or []
        warnings = validation.get("warnings") or []
        cluster_summary = self._summarize_clusters(clusters, evidence_cards)

        if not evidence_cards:
            final_verdict = {
                "verdict": "unverified",
                "confidence": 0.2,
                "evidence_summary": "未检索到任何公开证据，推荐人工进一步核查。",
                "key_sources": [],
                "reasoning": "暂无公开证据可供判断。",
                "caveats": ["未检索到任何证据"],
            }
        elif not validation_passed:
            final_verdict = {
                "verdict": "needs_review",
                "confidence": 0.3,
                "evidence_summary": self._compose_evidence_summary(
                    metrics, validation, clusters
                ),
                "key_sources": self._select_top_sources(evidence_cards),
                "reasoning": "证据未通过完整性校验。",
                "caveats": blocking_issues + warnings,
            }
        else:
            if metrics.get("official_count", 0) >= 1:
                verdict_label = "supported"
                confidence = 0.85
            elif metrics.get("independent_sources", 0) >= 2:
                verdict_label = "likely_true"
                confidence = 0.7
            else:
                verdict_label = "unverified"
                confidence = 0.5

            final_verdict = {
                "verdict": verdict_label,
                "confidence": confidence,
                "evidence_summary": self._compose_evidence_summary(
                    metrics, validation, clusters
                ),
                "key_sources": self._select_top_sources(evidence_cards),
                "reasoning": self._compose_reasoning_text(
                    metrics, validation_passed=True
                ),
                "caveats": warnings,
            }

        final_verdict["verdict"] = final_verdict.get("verdict", "unverified")
        final_verdict["confidence"] = round(
            float(final_verdict.get("confidence", 0.0)), 2
        )
        final_verdict.setdefault(
            "evidence_summary",
            self._compose_evidence_summary(metrics, validation, clusters),
        )
        final_verdict.setdefault(
            "key_sources", self._select_top_sources(evidence_cards)
        )
        final_verdict.setdefault(
            "reasoning",
            self._compose_reasoning_text(metrics, validation_passed),
        )

        # Attach structured metadata required by downstream consumers.
        final_verdict["evidence_metrics"] = metrics
        final_verdict["validation"] = {
            "passed": validation_passed,
            "issues": blocking_issues,
            "warnings": warnings,
            "notes": validation.get("notes"),
        }
        if cluster_summary:
            final_verdict["cluster_summary"] = cluster_summary

        existing_caveats = list(final_verdict.get("caveats", []))
        additional_caveats = [
            issue
            for issue in (blocking_issues + warnings)
            if issue not in existing_caveats
        ]
        if additional_caveats:
            final_verdict["caveats"] = existing_caveats + additional_caveats
        else:
            final_verdict["caveats"] = existing_caveats

        trace_payload = state.get("trace_payload")
        if state.get("return_trace"):
            merged_payload = dict(trace_payload or {})
            merged_payload["verdict"] = final_verdict
            merged_payload["verdict_metrics"] = metrics
            if cluster_summary:
                merged_payload["cluster_summary"] = cluster_summary
        else:
            merged_payload = trace_payload

        logger.bind(component="agent", thread_id=thread_id).info(
            "⚖️ Final verdict for claim '{}': {} (confidence={:.2f}, evidence={}, validation_passed={}, clusters={})",
            claim_text[:120],
            final_verdict.get("verdict", "unverified"),
            float(final_verdict.get("confidence", 0.0)),
            metrics.get("total", 0),
            validation_passed,
            (cluster_summary or {}).get("total_categories", 0)
            if cluster_summary
            else 0,
        )

        return {
            "final_verdict": final_verdict,
            "trace_payload": merged_payload,
            "verdict_metrics": metrics,
        }
