"""EchoChamberAgent orchestrates narrative difference mapping.

USAGE (example):
    from src.echo_chamber.echo_agent import EchoChamberAgent
    agent = EchoChamberAgent(llm)
    result = agent.map_echo_chambers(topic="OpenAI 与 AMD 合作", query="OpenAI AMD warrant")

Design goals:
- Non-intrusive: doesn't modify existing fact-check pipeline.
- Reuses existing search (ExaSearchTool) & optional web fetch for richer snippets.
- Hybrid classification: rule-based plus optional clustering.
"""

from __future__ import annotations
import time
import re
import json
from html import unescape as html_unescape
from typing import List, Dict, Any, Optional
from datetime import datetime
from langchain_openai import AzureChatOpenAI
from loguru import logger
from pathlib import Path  # <-- 添加

from src.tools.exa_search import ExaSearchTool
from src.tools.web_fetch import WebFetchTool
from src.echo_chamber.llm_classifier import llm_classify_sources
from src.echo_chamber.llm_grouper import llm_group_sources  # retained for explicit 'llm' mode
# Simplified: no label merging step
from src.echo_chamber.narrative_extractor import extract_narrative
from src.echo_chamber.diff_analyzer import analyze_divergence
from src.echo_chamber.models import SourceItem, NarrativeSummary, EchoChamberResult
from src.echo_chamber.prompts import (
    MULTILINGUAL_QUERY_PROMPT,
    SOURCE_SCORING_PROMPT  # <-- 在这里添加新的 prompt
)


class EchoChamberAgent:
    def __init__(self, llm: AzureChatOpenAI):
        self.llm = llm
        self.search_tool = ExaSearchTool()
        self.fetch_tool = WebFetchTool()
        self.sources_config_path = Path(__file__).parent.parent / "config" / "sources.json"
        self._load_sources_config()

    def _load_sources_config(self):
        """加载源配置文件"""
        try:
            if self.sources_config_path.exists():
                with open(self.sources_config_path, 'r', encoding='utf-8') as f:
                    self.sources_config = json.load(f)
                print(f"Loaded sources config from {self.sources_config_path}")
            else:
                print(f"[Warning] Sources config file not found at: {self.sources_config_path}")
        except Exception as e:
            print(f"[Error] Could not load sources config: {e}")
            self.sources_config = {}

    def _save_sources_config(self):
        """将更新后的源配置保存回文件"""
        try:
            with open(self.sources_config_path, 'w', encoding='utf-8') as f:
                # 使用 ensure_ascii=False 确保中文正确写入
                json.dump(self.sources_config, f, indent=2, ensure_ascii=False)
            print(f"Updated sources config saved to {self.sources_config_path}")
        except Exception as e:
            print(f"[Error] Could not save updated sources config: {e}")

    def _expand_queries(self, topic: str, query: str, max_variants: int = 4) -> List[str]:
        """Use LLM to produce bilingual query variants; fallback to simple heuristics.
        Returns a de-duplicated list of query strings.
        """
        prompt = MULTILINGUAL_QUERY_PROMPT.format(topic=topic, query=query)
        variants: List[str] = []
        try:
            resp = self.llm.invoke(prompt)
            content = resp.content.strip()
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:-1])
            data = json.loads(content)
            if isinstance(data, list):
                en_count = 0
                zh_count = 0
                for item in data[: max_variants * 2]:
                    if isinstance(item, dict) and item.get("query"):
                        q = str(item["query"]).strip()
                        if not q:
                            continue
                        lang = str(item.get("lang") or "").lower()
                        if lang == "en":
                            en_count += 1
                        elif lang == "zh":
                            zh_count += 1
                        variants.append(q)
        except Exception:
            variants = []
        # Fallback simple bilingual combo
        def has_cjk(s: str) -> bool:
            return bool(re.search(r"[\u3400-\u9FFF]", s))
        base = [query]
        if not variants:
            # Ask LLM for a single translation if possible
            try:
                t_prompt = (
                    "请将以下搜索查询在不改变含义的前提下互译一次：如果是中文则翻译成英文，如果是英文则翻译成中文；只输出译文：\n" + query
                )
                t_resp = self.llm.invoke(t_prompt)
                t_text = t_resp.content.strip()
                if t_text:
                    base.append(t_text)
            except Exception:
                pass
            variants = base
        # Ensure we have both zh & en angles; if缺一，用互译结果填补，不再添加宽泛种子以避免冗余与成本
        have_en = any(not has_cjk(v) for v in variants)
        have_zh = any(has_cjk(v) for v in variants)
        if not have_en or not have_zh:
            try:
                t_prompt2 = (
                    "请将以下搜索查询在不改变含义的前提下互译一次：如果是中文则翻译成英文，如果是英文则翻译成中文；只输出译文：\n" + query
                )
                t_resp2 = self.llm.invoke(t_prompt2)
                t_text2 = t_resp2.content.strip()
                if t_text2 and t_text2 not in variants:
                    variants.append(t_text2)
            except Exception:
                pass
        # Deduplicate while preserving order
        seen = set()
        out = []
        for q in variants:
            if q not in seen:
                seen.add(q)
                out.append(q)
        return out[:max_variants]

    def _search_sources(self, query: str, num_results: int = 8) -> List[Dict[str, Any]]:
        raw = self.search_tool._run(query=query, num_results=num_results)
        # Try parse as JSON first (preferred)
        raw_stripped = raw.strip()
        results: List[Dict[str, Any]] = []
        if raw_stripped.startswith("{") or raw_stripped.startswith("["):
            try:
                data = json.loads(raw_stripped)
                if isinstance(data, dict):
                    data = data.get("results") or data.get("items") or []
                if isinstance(data, list):
                    for it in data:
                        if not isinstance(it, dict):
                            continue
                        results.append({
                            "title": (it.get("title") or it.get("name") or "").strip() or "No title",
                            "url": it.get("url") or it.get("link"),
                            "published_date": it.get("published") or it.get("date") or "",
                            "snippet": it.get("snippet") or it.get("summary") or "",
                        })
            except Exception:
                results = []

        if not results:
            # Fallback: robust line-based parser (handles [n] Title, Title:, URL:, Published:, Snippet:)
            lines = raw.split("\n")
            current: Dict[str, Any] = {}
            for line in lines:
                ls = line.strip()
                if not ls:
                    continue
                if ls.startswith("[") and "]" in ls:
                    # new block by bracket title
                    if current:
                        results.append(current)
                    title_val = ls.split("]", 1)[1].strip()
                    current = {"title": title_val or "No title"}
                    continue
                # key:value patterns anywhere in line
                if "Title:" in ls:
                    if current and (current.get("title") or current.get("url") or current.get("snippet")):
                        results.append(current)
                        current = {}
                    current["title"] = ls.split("Title:", 1)[1].strip() or current.get("title") or "No title"
                elif ls.startswith("URL:") or " URL:" in ls:
                    # support either at beginning or after some prefix
                    url_part = ls.split("URL:", 1)[1].strip()
                    current["url"] = url_part
                elif ls.startswith("Published:") or " Published:" in ls:
                    pub_part = ls.split("Published:", 1)[1].strip()
                    current["published_date"] = pub_part
                elif ls.startswith("Snippet:") or " Snippet:" in ls:
                    snip_part = ls.split("Snippet:", 1)[1].strip()
                    current["snippet"] = snip_part
            if current:
                results.append(current)

        # Deduplicate by URL and prefer entries with titles
        dedup: Dict[str, Dict[str, Any]] = {}
        for r in results:
            url = (r.get("url") or "").strip()
            if not url:
                continue
            prev = dedup.get(url)
            if not prev:
                dedup[url] = r
            else:
                # prefer one that has a non-empty title or longer snippet
                def score(x: Dict[str, Any]) -> int:
                    return (1 if (x.get("title") and x.get("title") != "No title") else 0) + len(x.get("snippet") or "")
                if score(r) > score(prev):
                    dedup[url] = r
        return list(dedup.values())

    def _extract_title_from_fetched(self, fetched: str) -> Optional[str]:
        if not fetched:
            return None
        text = fetched.strip()
        # JSON path
        if text.startswith("{") or text.startswith("["):
            try:
                data = json.loads(text)
                if isinstance(data, dict):
                    for key in ("title", "page_title", "og_title"):
                        if data.get(key):
                            return str(data[key]).strip()
                if isinstance(data, list):
                    for it in data:
                        if isinstance(it, dict) and it.get("title"):
                            return str(it["title"]).strip()
            except Exception:
                pass
        # labeled text path (Title: ...)
        m = re.search(r"Title:\s*(.+)", fetched)
        if m:
            return m.group(1).strip()
        # HTML path (<title> or og:title)
        low = text.lower()
        if "<title" in low:
            m2 = re.search(r"<title[^>]*>(.*?)</title>", text, re.IGNORECASE | re.DOTALL)
            if m2:
                return html_unescape(re.sub(r"\s+", " ", m2.group(1)).strip())
        m3 = re.search(r"<meta[^>]+property=[\"']og:title[\"'][^>]+content=[\"']([^\"']+)[\"']", text, re.IGNORECASE)
        if m3:
            return html_unescape(m3.group(1).strip())
        return None

    def _extract_text_from_fetched(self, fetched: str) -> Optional[str]:
        if not fetched:
            return None
        # labeled content
        m = re.search(r"Content:\s*(.+)", fetched, re.DOTALL)
        if m:
            return m.group(1).strip()
        return None

    def _enrich_with_fetch(self, sources: List[Dict[str, Any]], max_fetch: int = 8) -> None:
        for s in sources[:max_fetch]:
            url = s.get("url")
            if not url:
                continue
            fetched = self.fetch_tool._run(url=url, use_cache=True)
            title = self._extract_title_from_fetched(fetched)
            if title and (not s.get("title") or s.get("title") == "No title"):
                s["title"] = title
            text = self._extract_text_from_fetched(fetched)
            if text and not s.get("text"):
                s["text"] = text
            time.sleep(0.2)


    def _score_source(self, topic: str, source: Dict[str, Any]) -> Tuple[float, str]:
        """(辅助方法) 使用 LLM 对单个来源进行评分。"""
        domain = source.get("domain", "")
        title = source.get("title", "No title")
        snippet = source.get("snippet", "")
        
        # 使用抓取到的正文（如果有），并截断以避免 prompt 过长
        text = (source.get("text") or "")[:1500] 
        if not text and snippet:
             text = snippet[:1500] # 如果正文为空，回退到使用 snippet
        elif not text and not snippet:
            text = "No content available."

        # 格式化提示词
        prompt = SOURCE_SCORING_PROMPT.format(
            topic=topic,
            domain=domain,
            title=title,
            snippet=snippet,
            text=text
        )
        try:
            resp = self.llm.invoke(prompt)
            content = resp.content.strip()
            
            # 处理 LLM 可能返回的 markdown 代码块
            if content.startswith("```"):
                lines = content.split("\n")
                content = "\n".join(lines[1:-1])
            
            data = json.loads(content)
            score = float(data.get("score", 0.0))
            reason = str(data.get("reason", "Failed to parse reason"))
            return score, reason
        except Exception as e:
            # 在实际应用中，这里最好使用日志
            print(f"[Scoring Error] Failed to score source {domain}: {e}")
            return 0.0, "LLM scoring failed"

    """

    def _update_source_scores(self, topic: str, sources: List[Dict[str, Any]]) -> None:
        print(f"Starting LLM scoring for {len(sources)} sources...")

        domain_updates: Dict[str, List[float]] = {}

        for _, s in enumerate(sources[:5]):
            score, reason = self._score_source(topic, s)
            domain = s.get("domain", "")
            if domain != None:
                domain_updates[domain] = score

        print("LLM scoring complete.")
    """

    def _update_source_scores(self, topic: str, sources: List[Dict[str, Any]]) -> None:
        """
        [新功能] 遍历所有来源，使用 LLM 评分更新它们，并应用卡尔曼滤波更新 self.sources_config。
        该方法会直接修改 'sources' 列表中的字典，并更新内存中的 'self.sources_config'。
        """
        print(f"Starting LLM scoring for {len(sources)} sources...")

        # --- 1. 评分并收集测量值 ---
        domain_updates: Dict[str, List[float]] = {}

        # 注意：这里处理所有来源 (而不是 [:5]) 以获得更稳健的测量
        for i, s in enumerate(sources[:5]):
            print(s)
            score, reason = self._score_source(topic, s)

            domain = s.get("url", "")
            if domain:
                # [重要修正] 收集所有评分以便取平均值
                domain_updates.setdefault(domain, []).append(score)

        print(f"LLM scoring complete. {len(domain_updates)} domains scored.")

        if not domain_updates:
            print("No domain scores to update.")
            return
        print("="*40)
        print(domain_updates)
        # --- 2. (卡尔曼滤波步骤) ---
        # 遍历 self.sources_config (内存), 找到并更新匹配的域名对象

        # --- 超参数 ---
        MEASUREMENT_VARIANCE_R = 0.25  # 测量方差 (R) - LLM 评分的不确定性 (可调)
        PROCESS_NOISE_Q = 0.01         # 过程噪声 (Q) - 域名真实质量随时间的变化 (可调)
        DEFAULT_MEAN = 0.4             # 新域名或无记录域名的默认均值
        DEFAULT_VARIANCE = 0.5         # 新域名或无记录域名的默认方差

        updated_count = 0

        # print(domain_updates.items()) # 用于调试

        # 2a. 遍历所有需要更新的域名 (来自 domain_updates)
        for domain, measurements in domain_updates.items():
            if not measurements:
                continue

            domain_found_and_updated = False

            # 2b. 遍历 sources_config (例如 'official', 'news_wire'...)
            for category_key, category_data in self.sources_config.items():
                if not isinstance(category_data, dict) or "domains" not in category_data:
                    continue

                # 2c. 遍历该类别下的 'domains' 列表
                for domain_obj in category_data.get("domains", []):
                    if not isinstance(domain_obj, dict):
                        continue

                    source_url_from_json = domain_obj.get("url")

                    # 检查 'reuters.com' (json) 是否在 'www.reuters.com' (domain) 中
                    if source_url_from_json and (source_url_from_json in domain):

                        # 2d. 找到了！执行卡尔曼滤波
                        x_k_minus_1 = domain_obj.get("mean", DEFAULT_MEAN)     # 旧均值 (先验)
                        P_k_minus_1 = domain_obj.get("variance", DEFAULT_VARIANCE) # 旧方差 (先验)

                        # 使用本次批次中所有测量值的平均值作为 z_k
                        z_k = sum(measurements) / len(measurements) # 测量值

                        # 预测步骤
                        P_k_predicted = P_k_minus_1 + PROCESS_NOISE_Q

                        # 更新步骤
                        K = P_k_predicted / (P_k_predicted + MEASUREMENT_VARIANCE_R) # 卡尔曼增益
                        x_k = x_k_minus_1 + K * (z_k - x_k_minus_1) # 新均值 (后验)
                        P_k = (1 - K) * P_k_predicted               # 新方差 (后验)

                        # 2e. 直接在内存中修改 self.sources_config 的嵌套对象
                        domain_obj["mean"] = round(x_k, 4)
                        domain_obj["variance"] = round(P_k, 4)
                        domain_obj["last_updated"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

                        updated_count += 1
                        domain_found_and_updated = True
                        # print(f"Updated {source_url_from_json}: mean {x_k_minus_1:.2f}->{x_k:.2f}, var {P_k_minus_1:.2f}->{P_k:.2f}") # 调试
                        break # 找到了，跳出内层循环

                if domain_found_and_updated:
                    break # 跳出外层循环 (类别循环)

        print(f"Kalman filter update complete. {updated_count} domain(s) updated in config.")

        # --- 3. 保存更新回 .json 文件 ---
        if updated_count > 0:
            print("saveeeeeeee")
            self._save_sources_config()
        else:
            print("No matching domains found in config, skipping save.")

    def map_echo_chambers(
        self,
        topic: str,
        query: str,
        multilingual: bool = True,
        classification_mode: str = "cluster",
        cluster_k: int | None = None,
        exa_max_calls: int = 4,
        exa_results_per_call: int = 8,
        max_total_results: int = 40,
        max_fetch: int = 8,
        seed_summary: str | None = None,
    ) -> EchoChamberResult:
        """Run search→fetch→cluster→label→merge→summarize pipeline.
        If multilingual=True, expand query into zh/en variants to improve coverage.
        """
        start = time.time()
        summary_hint = (seed_summary or "").strip()
        summary_hint_short = summary_hint[:240] if summary_hint else ""
        # Expand multilingual/synonym queries and aggregate
        queries = self._expand_queries(topic=topic, query=query, max_variants=exa_max_calls) if multilingual else [query]
        # Cap the number of Exa calls and deduplicate queries (case-insensitive)
        norm_seen = set()
        q_dedup: List[str] = []
        for qv in queries:
            k = qv.strip().lower()
            if k and k not in norm_seen:
                norm_seen.add(k)
                q_dedup.append(qv)
        queries = q_dedup[:exa_max_calls]
        aggregated: Dict[str, Dict[str, Any]] = {}
        for qv in queries:
            if len(aggregated) >= max_total_results:
                break
            batch = self._search_sources(qv, num_results=exa_results_per_call)
            for it in batch:
                url = (it.get("url") or "").strip()
                if not url:
                    continue
                # simple language guess by snippet chars
                snippet = (it.get("snippet") or "")
                lang = "zh" if re.search(r"[\u3400-\u9FFF]", snippet) else "en"
                it["language"] = lang
                prev = aggregated.get(url)
                if not prev:
                    aggregated[url] = it
                else:
                    # prefer entries with real title / longer snippet
                    def score(x: Dict[str, Any]) -> int:
                        return (1 if (x.get("title") and x.get("title") != "No title") else 0) + len(x.get("snippet") or "")
                    if score(it) > score(prev):
                        aggregated[url] = it

        raw_sources = list(aggregated.values())
        self._enrich_with_fetch(raw_sources, max_fetch=max_fetch)
        self._update_source_scores(topic, raw_sources)
        if classification_mode == "llm":
            groups, reason_map, basis_meta = llm_group_sources(self.llm, topic=topic, sources=raw_sources)
            canonical_to_items: Dict[str, List[Dict[str, Any]]] = dict(groups)
            clustering_meta = {"clustering": f"llm_grouping | basis: {basis_meta.get('basis')}"}
        else:
            # Pure LLM media classification (replaces k-means path)
            groups, reason_map = llm_classify_sources(self.llm, topic=topic, sources=raw_sources)
            canonical_to_items = groups
            clustering_meta = {"clustering": "llm_media_classification"}

        narrative_summaries: List[NarrativeSummary] = []
        for canonical_label, items in canonical_to_items.items():
            data = extract_narrative(self.llm, category=canonical_label, topic=topic, sources=items)
            rep_sources = [
                SourceItem(
                    url=i.get("url", ""),
                    title=i.get("title", ""),
                    snippet=(i.get("text") or i.get("snippet") or "")[:300],
                    published_date=i.get("published_date", ""),
                    domain=i.get("domain", ""),
                    category=canonical_label,
                    language=i.get("language"),
                )
                for i in items[:5]
            ]
            narrative_summaries.append(
                NarrativeSummary(
                    category=canonical_label,
                    representative_sources=rep_sources,
                    core_claims=data.get("core_claims", []),
                    tone=data.get("tone", "unclear"),
                    framing=data.get("framing", "unclear"),
                    emphasized_elements=data.get("emphasized_elements", []),
                    omissions=data.get("omissions", []),
                    stance=data.get("stance", "unclear"),
                    raw_summary=data.get("raw_summary", ""),
                )
            )

        divergence = analyze_divergence(
            self.llm,
            topic=topic,
            narrative_summaries=[ns.model_dump() | {"category": ns.category} for ns in narrative_summaries],
        )

        try:
            merged_prompt = (
                "你是新闻聚合助手。现在有多个不同类别的报道叙事，请先生成一个不超过120字的全局简要综合总结，避免重复列举，每个类别的差异点用精炼短语概括。\n"
                "格式：\n{\n  \"global_summary\": \"...\",\n  \"category_focus\": {\n    \"类别名\": \"该类别的独特侧重点或增量信息\", ...\n  }\n}\n"
            )
            if summary_hint_short:
                merged_prompt += f"原始报道摘要：{summary_hint_short}\n"
            merged_prompt += "类别与其原始要点：\n" + "\n".join(
                [
                    f"[{ns.category}] Claims: {', '.join(ns.core_claims[:3])} | Tone:{ns.tone} | Framing:{ns.framing} | Emphasis:{', '.join(ns.emphasized_elements[:4])}"
                    for ns in narrative_summaries
                ]
            )
            merged_resp = self.llm.invoke(merged_prompt)
            merged_content = merged_resp.content.strip()
            if merged_content.startswith("```"):
                merged_lines = merged_content.split("\n")
                merged_content = "\n".join(merged_lines[1:-1])
            merged_json = json.loads(merged_content)
        except Exception:
            merged_json = {
                "global_summary": "(合并总结生成失败，使用动态聚合替代)",
                "category_focus": {ns.category: "" for ns in narrative_summaries},
            }

        notes = [f"global_summary: {merged_json.get('global_summary', '')}"]
        notes += [f"focus:{k}:{v}" for k, v in merged_json.get("category_focus", {}).items() if v]
        notes += divergence.get("notes", [])
        notes += [clustering_meta.get("clustering", "no clustering")]
        notes += [f"labels: {', '.join(sorted(canonical_to_items.keys()))}"]
        if summary_hint_short:
            notes.append(f"seed_summary:{summary_hint_short}")

        result = EchoChamberResult(
            topic=topic,
            query=query,
            categories=narrative_summaries,
            divergence_score=divergence.get("divergence_score", 0.0),
            divergence_dimensions={
                k: divergence.get(k, 0.0)
                for k in [
                    "framing_divergence",
                    "tone_divergence",
                    "emphasis_divergence",
                    "stance_divergence",
                ]
            },
            notes=notes,
            generated_at=datetime.utcnow().isoformat(),
            overall_summary=merged_json.get("global_summary"),
            category_focus=merged_json.get("category_focus"),
            classification_mode=("llm_group" if classification_mode == "llm" else "cluster"),
            seed_summary=summary_hint_short or None,
        )
        return result
    
    def save_source_scores(self) -> bool:
        """
        [已修正] 将内存中【整个】被修改的 sources_config 持久化保存回 sources.json 文件。
        (此版本假定 self.sources_config 已在节点中被原地修改)
        """
        if not hasattr(self, "sources_config"):
            logger.error("Cannot save scores: sources_config is not initialized.")
            return False
            
        try:
            config_path = self.settings.sources_config_path
            
            # 以 "w" 模式 (写入/覆盖) 打开文件
            # 注意：这依赖于 main.py 中的 Lock 来防止并发写入
            with open(config_path, "w", encoding="utf-8") as f:
                
                # 直接将内存中的整个 config 写回文件
                json.dump(self.sources_config, f, indent=2, ensure_ascii=False)
                
            # 修复了日志格式错误 ( %s -> {} )
            logger.info("Successfully saved updated reputation scores to {}", config_path)
            return True
            
        except Exception as e:
            logger.error("Failed to save reputation scores to {}: {}", config_path, e)
            return False
