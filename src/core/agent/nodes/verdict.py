"""Verdict generation and reputation update mixin."""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Set

from loguru import logger

from src.config.prompts import get_verdict_debate_prompt
from src.core.models import EvidenceCard
from src.core.state import ClaimVerificationState


class VerdictNodesMixin:
    """Provides verdict-related LangGraph nodes."""

    def _select_top_sources(
            self, evidence_cards: List[EvidenceCard], limit: int = 3
        ) -> List[Dict[str, Any]]:
            if not evidence_cards:
                return []
            tier_weight = {
                "official": 3,
                "news_wire": 2,
                "dynamic_high": 2,
                "priority": 1,
                "other": 0,
            }

            def sort_key(card: EvidenceCard):
                weight = tier_weight.get(card.tier or "", 0)
                date = card.published_at or ""
                return (weight, date)

            sorted_cards = sorted(evidence_cards, key=sort_key, reverse=True)
            top_cards = sorted_cards[:limit]
            sources = []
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

    def _build_diff_summary(
            self,
            evidence_cards: List[EvidenceCard],
            evidence_validation: Dict[str, Any],
        ) -> str:
            metrics = self._compute_evidence_metrics(evidence_cards)
            total = metrics.get("total", 0)
            official = metrics.get("official_count", 0)
            independent = metrics.get("independent_sources", 0)
            high_tier = metrics.get("high_tier_count", 0)

            if total == 0:
                return "未收集到有效证据，建议补充搜索。"

            summary = (
                f"共整理 {total} 条证据，官方来源 {official} 条，高可信来源 {high_tier} 条，独立来源 {independent} 条。"
            )
            issues = evidence_validation.get("issues") or []
            if issues:
                summary += f" 注意：{'; '.join(issues[:2])}"
            elif independent >= 2 or official >= 1:
                summary += " 满足双证据规则。"
            else:
                summary += " 仍需补充独立可信来源。"
            return summary

    def _detect_conflict(
            self,
            evidence_cards: List[EvidenceCard],
            evidence_validation: Dict[str, Any],
            preliminary_verdict: Dict[str, Any],
        ) -> bool:
            if not evidence_cards:
                return False
            verdict_label = preliminary_verdict.get("verdict", "")
            if verdict_label == "disputed":
                return True

            conflict_keywords = [
                "辟谣",
                "澄清",
                "否认",
                "驳斥",
                "dispute",
                "debunk",
                "contradict",
                "clarification",
                "fake",
            ]
            for card in evidence_cards:
                snippet = (card.snippet or "").lower()
                if any(keyword in snippet for keyword in conflict_keywords):
                    return True
                if (card.source_type or "").lower() in {"social_seed", "debunk"}:
                    return True
                source_step = (card.metadata or {}).get("source_step", "")
                if isinstance(source_step, str) and "reverse" in source_step.lower():
                    return True

            issues = evidence_validation.get("issues") or []
            return any("冲突" in issue or "矛盾" in issue for issue in issues)

    def _split_evidence_for_debate(
            self, evidence_cards: List[EvidenceCard]
        ) -> tuple[List[EvidenceCard], List[EvidenceCard]]:
            supporting: List[EvidenceCard] = []
            challenging: List[EvidenceCard] = []
            conflict_keywords = [
                "辟谣",
                "澄清",
                "否认",
                "驳斥",
                "debunk",
                "contradict",
                "fake",
            ]
            for card in evidence_cards:
                snippet = (card.snippet or "").lower()
                tier = (card.tier or "").lower()
                if tier in {"official", "news_wire"}:
                    supporting.append(card)
                elif any(keyword in snippet for keyword in conflict_keywords):
                    challenging.append(card)
                elif (card.source_type or "").lower() in {"social_seed", "debunk"}:
                    challenging.append(card)
                else:
                    supporting.append(card)
            return supporting, challenging

    def _update_source_reputation_node(
            self, state: ClaimVerificationState
        ) -> Dict[str, Any]:
            """
            [新节点 - 第 3 版修正]
            遍历嵌套的 sources_config，使用卡尔曼滤波更新【原处】的 mean 和 variance 字段。
            """
            thread_id = state["thread_id"]
            logger.bind(component="agent", thread_id=thread_id).info(
                "🧠 Updating source reputation scores (Nested Structure)..."
            )

            # 1. & 2. & 3. (计算 avg_cluster_scores 和 domain_updates - 此部分不变)
            ranked_evidence: List[Dict[str, Any]] = state.get("ranked_evidence", [])
            clusters = state.get("evidence_clusters")
            cards: List[EvidenceCard] = state.get("evidence_cards", [])

            if (
                not ranked_evidence 
                or not clusters 
                or not clusters.get("category_map")
                or not cards
            ):
                logger.bind(component="agent", thread_id=thread_id).warning(
                    "Skipping reputation update: Missing required state data."
                )
                return {}

            ranker_scores_by_url = {
                item.get("url"): item.get("score", 0.0) 
                for item in ranked_evidence 
                if item.get("url")
            }

            category_map = clusters.get("category_map", {})
            cluster_score_accumulator: Dict[str, List[float]] = {}

            for card_id, category_id in category_map.items():
                try:
                    card_index = int(card_id.split("_")[-1])
                    card = cards[card_index]
                except (IndexError, ValueError, TypeError):
                    continue
                if not card.url:
                    continue
                measurement_score = ranker_scores_by_url.get(card.url, 0.0)
                if category_id not in cluster_score_accumulator:
                    cluster_score_accumulator[category_id] = []
                cluster_score_accumulator[category_id].append(measurement_score)

            avg_cluster_scores: Dict[str, float] = {}
            for category_id, scores in cluster_score_accumulator.items():
                avg_cluster_scores[category_id] = sum(scores) / len(scores) if scores else 0.0

            domain_updates: Dict[str, List[float]] = {}
            for card_id, category_id in category_map.items():
                if category_id not in avg_cluster_scores:
                    continue
                try:
                    card_index = int(card_id.split("_")[-1])
                    card = cards[card_index]
                    domain = card.domain
                    if not domain:
                        continue
                    measurement = avg_cluster_scores[category_id]
                    if domain not in domain_updates:
                        domain_updates[domain] = []
                    domain_updates[domain].append(measurement)
                except (IndexError, ValueError, TypeError):
                    continue

            # --- 4. (卡尔曼滤波步骤) - 【重大修正】 ---
            # 遍历 self.sources_config (内存), 找到并更新匹配的域名对象

            # --- 超参数 ---
            MEASUREMENT_VARIANCE_R = 0.25 
            PROCESS_NOISE_Q = 0.01
            DEFAULT_MEAN = 0.4           
            DEFAULT_VARIANCE = 0.5     

            updated_count = 0

            print(domain_updates.items())

            # 4a. 遍历所有需要更新的域名 (来自 domain_updates)
            for domain, measurements in domain_updates.items():
                if not measurements:
                    continue

                domain_found_and_updated = False

                # 4b. 遍历 sources_config (例如 'official', 'news_wire'...)
                for category_key, category_data in self.sources_config.items():
                    if not isinstance(category_data, dict) or "domains" not in category_data:
                        continue

                    # 4c. 遍历该类别下的 'domains' 列表
                    for domain_obj in category_data["domains"]:
                        source_url_from_json = domain_obj.get("url")
                        # 检查 'reuters.com' 是否在 'www.reuters.com' 中
                        if isinstance(domain_obj, dict) and source_url_from_json and (source_url_from_json in domain):

                            # 4d. 找到了！执行卡尔曼滤波
                            x_k_minus_1 = domain_obj.get("mean", DEFAULT_MEAN)       # 旧均值
                            P_k_minus_1 = domain_obj.get("variance", DEFAULT_VARIANCE) # 旧方差
                            z_k = sum(measurements) / len(measurements) # 测量值

                            P_k_predicted = P_k_minus_1 + PROCESS_NOISE_Q
                            K = P_k_predicted / (P_k_predicted + MEASUREMENT_VARIANCE_R)
                            x_k = x_k_minus_1 + K * (z_k - x_k_minus_1)
                            P_k = (1 - K) * P_k_predicted

                            # 4e. 直接在内存中修改 self.sources_config 的嵌套对象
                            domain_obj["mean"] = round(x_k, 4)
                            domain_obj["variance"] = round(P_k, 4)
                            domain_obj["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

                            updated_count += 1
                            domain_found_and_updated = True
                            break # 找到了，跳出内层循环

                    if domain_found_and_updated:
                        break # 跳出外层循环

            logger.bind(component="agent", thread_id=thread_id).info(
                "✓ Corrected nested reputation update complete. Updated {} domain scores.", 
                updated_count
            )

            # 我们修改了 self.sources_config, 但节点不需要返回它
            return {}

    def _format_cards_for_prompt(self, cards: List[EvidenceCard], limit: int = 3) -> str:
            if not cards:
                return "- 无"
            lines = []
            for card in cards[:limit]:
                title = card.title or "No title"
                tier = card.tier or "unknown"
                snippet = (card.snippet or "")[:160].replace("\n", " ")
                lines.append(f"- [{tier}] {title}: {snippet}")
            return "\n".join(lines)

    def _run_mini_debate(
            self,
            claim_text: str,
            evidence_cards: List[EvidenceCard],
            current_verdict: Dict[str, Any],
            thread_id: str,
        ) -> Optional[Dict[str, Any]]:
            supporting, challenging = self._split_evidence_for_debate(evidence_cards)
            if not challenging:
                return None

            support_text = self._format_cards_for_prompt(supporting)
            challenge_text = self._format_cards_for_prompt(challenging)

            prompt = get_verdict_debate_prompt(
                claim=claim_text,
                current_verdict=current_verdict.get("verdict", "unverified"),
                current_confidence=current_verdict.get("confidence", 0.0),
                current_summary=current_verdict.get("diff_summary")
                or current_verdict.get("reasoning")
                or "",
                supporting_evidence=support_text,
                challenging_evidence=challenge_text,
            )

            llm = self.llm.with_config(metadata={"thread_id": thread_id})
            try:
                response = llm.invoke(prompt)
                content = getattr(response, "content", "").strip()
                if content.startswith("```"):
                    lines = content.splitlines()
                    if len(lines) >= 3:
                        content = "\n".join(lines[1:-1])
                data = json.loads(content)
            except Exception as error:  # pragma: no cover - LLM failure
                logger.bind(component="agent", thread_id=thread_id).warning(
                    "Mini debate failed to produce structured output: {}", error
                )
                return None

            verdict_label = data.get("verdict", current_verdict.get("verdict", "unverified"))
            confidence = data.get("confidence", current_verdict.get("confidence", 0.0))
            try:
                confidence = max(0.0, min(1.0, float(confidence)))
            except (TypeError, ValueError):
                confidence = current_verdict.get("confidence", 0.0)
            diff_summary = data.get("diff_summary") or current_verdict.get("diff_summary")
            notes = data.get("notes") or []

            updated_sources = current_verdict.get("sources") or self._select_top_sources(
                evidence_cards
            )

            new_verdict = {
                **current_verdict,
                "verdict": verdict_label,
                "confidence": round(confidence, 2),
                "diff_summary": diff_summary,
                "reasoning": diff_summary or current_verdict.get("reasoning", ""),
                "sources": updated_sources,
                "key_sources": current_verdict.get("key_sources") or updated_sources,
                "caveats": current_verdict.get("caveats", []) + notes,
                "conflict_detected": False,
            }

            transcript_entry = {
                "supporting": [asdict(card) for card in supporting[:3]],
                "challenging": [asdict(card) for card in challenging[:3]],
                "result": {
                    "verdict": new_verdict["verdict"],
                    "confidence": new_verdict["confidence"],
                    "notes": notes,
                },
            }

            return {"verdict": new_verdict, "transcript": [transcript_entry]}

    def _generate_verdict_node(
            self, state: ClaimVerificationState
        ) -> Dict[str, Any]:
            """Generate preliminary verdict from evidence."""
            claim_info = state["claim"]
            claim_text = claim_info["claim"]
            evidence_list = state.get("evidence_list", [])
            evidence_validation = state.get("evidence_validation", {})
            thread_id = state["thread_id"]
            search_trace = state.get("search_trace")
            evidence_cards: List[EvidenceCard] = state.get("evidence_cards", [])
            if not evidence_cards and evidence_list:
                evidence_cards = self._to_evidence_cards(
                    evidence_list,
                    "legacy",
                    set(state.get("dynamic_trusted_domains", []) or []),
                )

            logger.bind(component="agent", thread_id=thread_id).info(
                "⚖️ Generating verdict from evidence..."
            )
            search_summary = ""
            if search_trace and hasattr(search_trace, "get_summary"):
                search_summary = search_trace.get_summary()

            ranked_evidence: List[Dict[str, Any]] = []
            verdict_strategy = "direct_weighted"

            if self._should_use_ranker(
                evidence_list, state.get("evidence_stats", {})
            ):
                ranked_evidence = self.ranker.rank_evidence(
                    claim=claim_text,
                    key_elements=claim_info.get("key_elements", {}),
                    evidence_list=evidence_list,
                    thread_id=thread_id,
                )
                if ranked_evidence:
                    verdict_strategy = "ranker_decider"
                    preliminary_verdict = self.decider.decide(
                        claim=claim_text,
                        top_evidence=ranked_evidence,
                        search_trace=search_summary,
                        thread_id=thread_id,
                    )
                else:
                    preliminary_verdict = self._generate_verdict_from_exa_results(
                        claim=claim_text,
                        evidence_list=evidence_list,
                        evidence_validation=evidence_validation,
                        search_trace=search_summary,
                        thread_id=thread_id,
                    )
            else:
                preliminary_verdict = self._generate_verdict_from_exa_results(
                    claim=claim_text,
                    evidence_list=evidence_list,
                    evidence_validation=evidence_validation,
                    search_trace=search_summary,
                    thread_id=thread_id,
                )

            top_sources = preliminary_verdict.get("key_sources") or self._select_top_sources(
                evidence_cards
            )
            preliminary_verdict["key_sources"] = top_sources
            preliminary_verdict["sources"] = top_sources
            preliminary_verdict["diff_summary"] = preliminary_verdict.get(
                "diff_summary"
            ) or preliminary_verdict.get("evidence_summary") or self._build_diff_summary(
                evidence_cards, evidence_validation
            )

            conflict_detected = self._detect_conflict(evidence_cards, evidence_validation, preliminary_verdict)
            preliminary_verdict["conflict_detected"] = conflict_detected

            decision_history = list(state.get("decision_history", []))
            debate_transcript = state.get("debate_transcript", [])

            if conflict_detected:
                logger.bind(component="agent", thread_id=thread_id).info(
                    "⚠️ Potential conflict detected, invoking mini-debate"
                )
                debate_result = self._run_mini_debate(
                    claim_text=claim_text,
                    evidence_cards=evidence_cards,
                    current_verdict=preliminary_verdict,
                    thread_id=thread_id,
                )
                if debate_result:
                    preliminary_verdict = debate_result["verdict"]
                    debate_transcript = debate_transcript + debate_result.get(
                        "transcript", []
                    )
                    decision_history.append("debate:applied")
                else:
                    decision_history.append("debate:skipped")

            trace_payload = state.get("trace_payload")
            if trace_payload is not None:
                trace_payload["verdict_strategy"] = verdict_strategy

            return {
                "preliminary_verdict": preliminary_verdict,
                "ranked_evidence": ranked_evidence,
                "trace_payload": trace_payload,
                "debate_transcript": debate_transcript,
                "decision_history": decision_history,
                "evidence_cards": evidence_cards,
            }

    def _finalize_verdict_node(
            self, state: ClaimVerificationState
        ) -> Dict[str, Any]:
            """Validate and finalize the verdict."""
            preliminary_verdict = state.get("preliminary_verdict", {})
            evidence_list = state.get("evidence_list", [])
            evidence_validation = state.get("evidence_validation", {})
            thread_id = state["thread_id"]
            claim_info = state.get("claim", {})

            logger.bind(component="agent", thread_id=thread_id).info(
                "🔒 Validating verdict..."
            )

            needs_human_review = state.get("needs_human_review")
            if needs_human_review:
                verdict_validation = {
                    "passed": False,
                    "issues": preliminary_verdict.get(
                        "caveats", ["claim flagged as unverifiable"]
                    ),
                }
                final_verdict = preliminary_verdict
            else:
                verdict_validation = self.guard.validate_verdict(
                    preliminary_verdict, evidence_list, thread_id=thread_id
                )
                final_verdict = self.guard.enforce_minimum_standards(
                    preliminary_verdict,
                    evidence_validation,
                    thread_id=thread_id,
                )

            evidence_cards = state.get("evidence_cards", [])
            sources = (
                final_verdict.get("sources")
                or final_verdict.get("key_sources")
                or self._select_top_sources(evidence_cards)
            )
            final_verdict["sources"] = sources
            final_verdict["key_sources"] = sources
            final_verdict.setdefault(
                "diff_summary",
                final_verdict.get("evidence_summary")
                or final_verdict.get("reasoning")
                or self._build_diff_summary(evidence_cards, evidence_validation),
            )

            logger.bind(component="agent", thread_id=thread_id).info(
                "✓ Verdict: {} (confidence={:.2f})",
                final_verdict.get("verdict"),
                final_verdict.get("confidence", 0.0),
            )
            logger.bind(component="agent", thread_id=thread_id).debug(
                "Verdict details: {}", final_verdict
            )

            trace_payload = state.get("trace_payload")
            if state.get("return_trace"):
                merged_payload = dict(trace_payload or {})
                merged_payload["verdict_validation"] = verdict_validation
            else:
                merged_payload = trace_payload

            final_output = {
                "claim": claim_info.get("claim", ""),
                "verdict": final_verdict.get("verdict", "unverified"),
                "confidence": final_verdict.get("confidence", 0.0),
                "sources": sources,
                "explanation": final_verdict.get("diff_summary")
                or final_verdict.get("reasoning")
                or "",
                "debate_transcript": state.get("debate_transcript", []),
            }

            return {
                "final_verdict": final_verdict,
                "trace_payload": merged_payload,
                "final_output": final_output,
            }

    def _should_use_ranker(
            self,
            evidence_list: List[Dict[str, Any]],
            evidence_stats: Dict[str, Any],
        ) -> bool:
            """Determine whether to invoke ranker + decider pipeline."""
            if not evidence_list:
                return False

            providers = {
                (item.get("search_provider") or "").lower()
                for item in evidence_list
                if isinstance(item.get("search_provider"), str)
            }
            if providers and providers.issubset({"exa", "bocha"}):
                return False

            high_tier = evidence_stats.get("high_tier", 0) if evidence_stats else 0
            return len(evidence_list) >= 5 or high_tier >= 3

    def _generate_verdict_from_exa_results(
            self,
            claim: str,
            evidence_list: List[Dict[str, Any]],
            evidence_validation: Dict[str, Any],
            search_trace: str,
            thread_id: str
        ) -> Dict[str, Any]:
            """
            Generate verdict directly from semantically ranked web search results.

            Exa 和 Bocha 的检索结果已经按语义排序，因此无需 Ranker/Decider。
            本方法根据证据数量与来源等级生成简单裁决，并在缺失官方来源时给出降级提示。
            """
            if not evidence_list:
                return {
                    "verdict": "unverified",
                    "confidence": 0.0,
                    "evidence_summary": "未找到相关证据",
                    "key_sources": [],
                    "reasoning": "未找到任何相关证据来验证此主张",
                    "caveats": ["未找到任何证据来源"]
                }

            # Count sources by tier
            official_count = 0
            news_wire_count = 0
            other_count = 0

            # Get domains from sources_config (supports new dict format)
            official_domains = []
            official_config = self.sources_config.get("official", {}).get("domains", [])
            for domain in official_config:
                if isinstance(domain, dict):
                    official_domains.append(domain.get("url", ""))
                elif isinstance(domain, str):
                    official_domains.append(domain)

            news_wire_domains = []
            news_wire_config = self.sources_config.get("news_wire", {}).get("domains", [])
            for domain in news_wire_config:
                if isinstance(domain, dict):
                    news_wire_domains.append(domain.get("url", ""))
                elif isinstance(domain, str):
                    news_wire_domains.append(domain)

            key_sources = []
            for evidence in evidence_list[:5]:  # Top 5 from Exa (already ranked)
                url = evidence.get("url", "")
                tier = "other"

                # Determine tier
                for domain in official_domains:
                    if domain in url:
                        tier = "official"
                        official_count += 1
                        break
                else:
                    for domain in news_wire_domains:
                        if domain in url:
                            tier = "news_wire"
                            news_wire_count += 1
                            break
                    else:
                        other_count += 1

                key_sources.append({
                    "url": url,
                    "title": evidence.get("title", "No title"),
                    "quote": evidence.get("snippet", "")[:200] if evidence.get("snippet") else "",
                    "tier": tier
                })

            # Determine verdict based on evidence quality
            high_tier_count = official_count + news_wire_count
            total_count = len(evidence_list)

            # Verdict logic:
            # - Supported: ≥2 official/news_wire sources OR 1 official source
            # - Unverified: <2 high-tier sources, but has some evidence
            # - Contradicted: Need to check for debunking (future enhancement)
            # - Disputed: Need to check for conflicting evidence (future enhancement)

            if official_count >= 1 or high_tier_count >= 2:
                verdict = "supported"
                confidence = min(0.9, 0.5 + (high_tier_count * 0.15) + (official_count * 0.1))
                evidence_summary = f"找到{high_tier_count}个高可信度来源（official: {official_count}, news_wire: {news_wire_count}）"
                reasoning = f"找到{high_tier_count}个高可信度来源支持此主张，其中{official_count}个为官方来源"
            elif total_count >= 3:
                verdict = "unverified"
                confidence = 0.4
                evidence_summary = f"找到{total_count}个来源，但高可信度来源不足"
                reasoning = f"找到{total_count}个相关来源，但高可信度来源（official/news_wire）不足，无法充分验证"
            else:
                verdict = "unverified"
                confidence = 0.2
                evidence_summary = f"仅找到{total_count}个来源"
                reasoning = f"仅找到{total_count}个相关来源，证据不足"

            # Add caveats based on validation issues
            caveats = []
            if evidence_validation.get("issues"):
                caveats.extend(evidence_validation["issues"])
            if official_count == 0:
                if news_wire_count > 0:
                    caveats.append("未找到官方原始来源，暂以权威媒体报道替代。")
                else:
                    caveats.append("未找到官方或权威媒体来源，建议进一步核实。")

            return {
                "verdict": verdict,
                "confidence": round(confidence, 2),
                "evidence_summary": evidence_summary,
                "key_sources": key_sources[:3],  # Top 3 sources
                "reasoning": reasoning,
                "caveats": caveats
            }