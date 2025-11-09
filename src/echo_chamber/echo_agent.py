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

from src.tools.exa_search import ExaSearchTool
from src.tools.web_fetch import WebFetchTool
from src.echo_chamber.llm_classifier import llm_classify_sources
from src.echo_chamber.llm_grouper import llm_group_sources  # retained for explicit 'llm' mode
# Simplified: no label merging step
from src.echo_chamber.narrative_extractor import extract_narrative
from src.echo_chamber.diff_analyzer import analyze_divergence
from src.echo_chamber.models import SourceItem, NarrativeSummary, EchoChamberResult
from src.echo_chamber.prompts import MULTILINGUAL_QUERY_PROMPT


class EchoChamberAgent:
    def __init__(self, llm: AzureChatOpenAI):
        self.llm = llm
        self.search_tool = ExaSearchTool()
        self.fetch_tool = WebFetchTool()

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
