from __future__ import annotations
from typing import List, Dict, Any, Tuple
import json
import re

from langchain_openai import AzureChatOpenAI
from .prompts import MEDIA_CLASSIFICATION_PROMPT, MEDIA_LABEL_REFINEMENT_PROMPT


def _fmt_source_line(idx: int, it: Dict[str, Any]) -> str:
    domain = (it.get("domain") or "").strip()
    title = (it.get("title") or "No title").strip()
    snippet = (it.get("text") or it.get("snippet") or "").strip()
    snippet = re.sub(r"\s+", " ", snippet)[:200]
    return f"{idx}. {domain} | {title} | {snippet}"


def llm_classify_sources(
    llm: AzureChatOpenAI,
    topic: str,
    sources: List[Dict[str, Any]],
    min_groups: int = 2,
    max_groups: int = 8,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, str]]:
    """Classify sources purely via LLM into media-type-based labels with optional region/attribute prefixes.

    Returns (label_to_items, reason_map).
    """
    if not sources:
        return {"综合媒体": []}, {"综合媒体": "空输入"}

    lines = [_fmt_source_line(i + 1, s) for i, s in enumerate(sources)]
    prompt = MEDIA_CLASSIFICATION_PROMPT.format(sources_block="\n".join(lines))

    try:
        resp = llm.invoke(prompt)
        content = resp.content.strip()
        if content.startswith("```"):
            parts = content.split("\n")
            content = "\n".join(parts[1:-1])
        data = json.loads(content)
        raw_groups = data.get("groups", []) if isinstance(data, dict) else []
    except Exception:
        raw_groups = []

    # Fallback: merge all into single if no parse
    if not raw_groups:
        return {"综合媒体": sources}, {"综合媒体": "解析失败，单组回退"}

    label_to_items: Dict[str, List[Dict[str, Any]]] = {}
    reason_map: Dict[str, str] = {}
    for g in raw_groups[:max_groups]:
        if not isinstance(g, dict):
            continue
        label = str(g.get("label") or "未命名").strip()
        reason = str(g.get("reason") or "").strip()
        members = g.get("members") or []
        items: List[Dict[str, Any]] = []
        for m in members:
            if isinstance(m, int) and 1 <= m <= len(sources):
                items.append(sources[m - 1])
        if items:
            label_to_items.setdefault(label, []).extend(items)
            if reason:
                reason_map[label] = reason
    if not label_to_items:
        return {"综合媒体": sources}, {"综合媒体": "成员为空，单组回退"}

    # Refinement: ensure unique labels by LLM
    # Build conflict groups
    counts: Dict[str, int] = {}
    for lb in label_to_items:
        counts[lb] = counts.get(lb, 0) + 1
    dup_labels = [lb for lb, c in counts.items() if c > 0]
    if len(dup_labels) != len(set(dup_labels)):
        dup_labels = list({lb for lb in label_to_items.keys()})
    # Even if unique, we can skip refinement
    if len(label_to_items) > len(set(label_to_items.keys())):
        dup_labels = list(label_to_items.keys())

    # Only refine if duplicates by exact string exist
    seen = set()
    exact_dups = {}
    for lb in label_to_items.keys():
        if lb in seen:
            exact_dups.setdefault(lb, []).append(lb)
        else:
            seen.add(lb)
    if exact_dups:
        sections = []
        idx = 1
        for lb, _ in exact_dups.items():
            items = label_to_items.get(lb, [])
            # Simple region/language distribution for context
            region_counts: Dict[str, int] = {}
            lang_counts: Dict[str, int] = {}
            for s in items:
                rg = s.get("region") or ""
                if rg:
                    region_counts[rg] = region_counts.get(rg, 0) + 1
                lg = s.get("language") or "unknown"
                lang_counts[lg] = lang_counts.get(lg, 0) + 1
            def fmt(d: Dict[str, int]) -> str:
                return ", ".join([f"{k}:{v}" for k, v in sorted(d.items(), key=lambda x: -x[1])][:6])
            lines2 = [f"[label: {lb}] 地区分布: {fmt(region_counts)} | 语言分布: {fmt(lang_counts)}"]
            # Sample members
            for s in items[:6]:
                lines2.append(_fmt_source_line(idx, s))
                idx += 1
            sections.append("\n".join(lines2))
        ref_prompt = MEDIA_LABEL_REFINEMENT_PROMPT.format(groups_block="\n\n".join(sections))
        try:
            ref_resp = llm.invoke(ref_prompt)
            ref_content = ref_resp.content.strip()
            if ref_content.startswith("```"):
                parts = ref_content.split("\n")
                ref_content = "\n".join(parts[1:-1])
            arr = json.loads(ref_content)
            if isinstance(arr, list):
                mapping = {}
                for obj in arr:
                    old = (obj.get("old") or "").strip()
                    new = (obj.get("new") or "").strip()
                    if old and new:
                        mapping[old] = new
                if mapping:
                    label_to_items = {mapping.get(lb, lb): items for lb, items in label_to_items.items()}
                    # Merge reasons if label changed
                    reason_map = {mapping.get(lb, lb): reason for lb, reason in reason_map.items()}
        except Exception:
            pass

    return label_to_items, reason_map
