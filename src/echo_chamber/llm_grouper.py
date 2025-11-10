from __future__ import annotations
from typing import List, Dict, Any, Tuple
import json
import re

from langchain_openai import AzureChatOpenAI
from .prompts import LLM_GROUPING_PROMPT


def _fmt_source_line(idx: int, it: Dict[str, Any]) -> str:
    domain = (it.get("domain") or "").strip()
    title = (it.get("title") or "No title").strip()
    snippet = (it.get("text") or it.get("snippet") or "").strip()
    snippet = re.sub(r"\s+", " ", snippet)[:180]
    return f"{idx}. {domain} | {title} | {snippet}"


def llm_group_sources(
    llm: AzureChatOpenAI,
    topic: str,
    sources: List[Dict[str, Any]],
    max_groups: int = 6,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, str], Dict[str, Any]]:
    """Ask LLM to partition sources into 2-6 groups; returns:
    - groups: label -> list of source dicts
    - reasons: label -> rationale
    - meta: {"basis": str}
    """
    # Build sources block with 1-based indices
    lines = [_fmt_source_line(i + 1, s) for i, s in enumerate(sources)]
    prompt = LLM_GROUPING_PROMPT.format(sources_block="\n".join(lines))

    try:
        resp = llm.invoke(prompt)
        content = resp.content.strip()
        if content.startswith("```"):
            parts = content.split("\n")
            content = "\n".join(parts[1:-1])
        data = json.loads(content)
        raw_groups = data.get("groups", []) if isinstance(data, dict) else []
        basis = data.get("basis") if isinstance(data, dict) else None
    except Exception:
        raw_groups = []
        basis = None

    # Fallback: single group if parsing failed
    if not raw_groups:
        label = "综合媒体"
        return {label: sources}, {label: "解析失败，回退为单组"}, {"basis": basis or "fallback"}

    label_to_items: Dict[str, List[Dict[str, Any]]] = {}
    label_to_reason: Dict[str, str] = {}
    for g in raw_groups[:max_groups]:
        if not isinstance(g, dict):
            continue
        label = str(g.get("label") or "未命名").strip()
        rationale = str(g.get("rationale") or "").strip()
        members = g.get("members") or []
        items: List[Dict[str, Any]] = []
        for m in members:
            if isinstance(m, int) and 1 <= m <= len(sources):
                items.append(sources[m - 1])
        if items:
            label_to_items.setdefault(label, []).extend(items)
            if rationale:
                label_to_reason[label] = rationale
    # If everything filtered out, fallback to single group
    if not label_to_items:
        label = "综合媒体"
        return {label: sources}, {label: "成员为空，回退为单组"}, {"basis": basis or "fallback"}

    return label_to_items, label_to_reason, {"basis": basis or "unspecified"}
