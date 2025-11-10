"""LLM-based labeling for clusters.

Given grouped sources by cluster key, ask the LLM to propose a short Chinese
label for each cluster based on domains and titles.
"""

from __future__ import annotations
from typing import Dict, List, Any, Tuple
import json

from src.echo_chamber.prompts import (
    CLUSTER_LABEL_PROMPT,
    DUPLICATE_LABEL_DISAMBIGUATION_PROMPT,
    FORCE_LABEL_PROMPT,
    CONFLICT_LABEL_REFINEMENT_PROMPT,
)
import re


def _escape_braces(text: str) -> str:
    """Escape curly braces for safe str.format in prompts."""
    return text.replace("{", "{{").replace("}", "}}")


def _guess_media_type(domain: str, title: str) -> str:
    d = (domain or "").lower()
    t = (title or "").lower()
    if any(k in d for k in ["gov.", ".gov", ".go.", "gouv."]):
        return "政府官媒"
    if any(k in d for k in [".edu", ".ac."]):
        return "学术/科研"
    if any(k in d+t for k in ["reuters", "apnews", "bloomberg", "xinhuanet", "news.cn", "afp"]):
        return "通讯社"
    if any(k in d+t for k in ["cnbc", "marketwatch", "forbes", "fortune", "yahoo finance", "investing", "barrons", "wall street"]):
        return "财经媒体"
    if any(k in d+t for k in ["techcrunch", "theverge", "wired", "arstechnica", "anandtech", "tomshardware"]):
        return "科技媒体"
    if any(k in d for k in ["court.", "judiciary", "supremecourt", "justice", "sec.gov", "fda.gov", "cdc.gov"]):
        return "司法/监管"
    if any(k in d for k in ["weibo", "twitter", "x.com", "reddit", "tieba", "zhihu"]):
        return "论坛社区"
    return "综合媒体"


def _build_sources_block(items: List[Dict[str, Any]], max_items: int = 8) -> str:
    lines = []
    for s in items[:max_items]:
        domain = s.get("domain", "")
        title = s.get("title", "")
        if not title:
            title = (s.get("text") or s.get("snippet") or "")[:80]
        guess = _guess_media_type(domain, title)
        lines.append(f"- {domain} | {title[:120]} | {guess}")
    return "\n".join(lines)


def _infer_region(items: List[Dict[str, Any]]) -> str:
    """Heuristic region guess from domains and titles as a fallback.

    Returns one of common short regions: 中国/美国/英国/欧洲/北美/亚太/日本/韩国/日韩/东南亚/港台/两岸三地/中东/非洲/拉美/全球
    """
    tld_map = {
        ".cn": "中国", ".gov.cn": "中国", ".com.cn": "中国", ".org.cn": "中国",
        ".tw": "港台", ".hk": "港台",
        ".sg": "东南亚", ".my": "东南亚", ".id": "东南亚", ".th": "东南亚", ".vn": "东南亚", ".ph": "东南亚",
        ".jp": "日本", ".kr": "韩国",
        ".uk": "英国", ".co.uk": "英国",
        ".eu": "欧洲", ".de": "欧洲", ".fr": "欧洲", ".it": "欧洲", ".es": "欧洲", ".nl": "欧洲",
        ".us": "美国", ".gov": "美国",
        ".ca": "北美", ".mx": "拉美",
        ".au": "亚太", ".nz": "亚太",
        ".ae": "中东", ".sa": "中东", ".tr": "中东", ".il": "中东",
        ".za": "非洲",
        ".br": "拉美", ".ar": "拉美", ".cl": "拉美", ".pe": "拉美",
    }

    scores: Dict[str, int] = {}
    def add(region: str, w: int = 1):
        if not region:
            return
        scores[region] = scores.get(region, 0) + w

    for s in items:
        domain = (s.get("domain") or "").lower()
        title = (s.get("title") or s.get("text") or s.get("snippet") or "")
        # TLD based
        for tld, region in tld_map.items():
            if domain.endswith(tld):
                add(region, 3)
        # Language signals
        if re.search(r"[\u4e00-\u9fff]", title):
            add("两岸三地", 2)
        if re.search(r"[\u3040-\u30ff]", title):
            add("日本", 2)
        if re.search(r"[\uac00-\ud7af]", title):
            add("韩国", 2)
        # Known brands
        if any(k in domain for k in ["whitehouse.gov", "census.gov", "bls.gov", ".gov"]):
            add("美国", 2)
        if any(k in domain for k in ["gov.cn", "fmprc.gov.cn", "mfa.gov.cn", "gov.cn"]):
            add("中国", 2)

    if not scores:
        return "全球"
    # Pick max; if tie prefer base order
    ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    top = ordered[0][0]
    return top


def _build_disambig_groups_block(base_label: str, dup_keys: List[str], clusters: Dict[str, List[Dict[str, Any]]], max_members: int = 6) -> str:
    sections = []
    for key in dup_keys:
        items = clusters.get(key, [])
        region_guess = _infer_region(items)
        # gather region + language distribution
        region_counts: Dict[str, int] = {}
        lang_counts: Dict[str, int] = {}
        for s in items:
            d = (s.get("domain") or "").lower()
            tld_region = _infer_region([s])  # reuse; single-item call cheap
            region_counts[tld_region] = region_counts.get(tld_region, 0) + 1
            lang = s.get("language") or "unknown"
            lang_counts[lang] = lang_counts.get(lang, 0) + 1
        def fmt_dist(dct: Dict[str, int]) -> str:
            total = sum(dct.values()) or 1
            parts = [f"{k}:{v}" for k, v in sorted(dct.items(), key=lambda x: -x[1])]
            return ", ".join(parts[:6])
        lines = [
            f"[key: {key}] 基础类别: {base_label}",
            f"候选主地区: {region_guess}",
            f"地区分布: {fmt_dist(region_counts)}", 
            f"语言分布: {fmt_dist(lang_counts)}",
        ]
        for s in items[:max_members]:
            domain = s.get("domain", "")
            title = s.get("title") or (s.get("text") or s.get("snippet") or "")
            title = title[:120]
            lines.append(f"- {domain} | {title}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _dominant_media_guess(items: List[Dict[str, Any]]) -> str:
    bucket: Dict[str, int] = {}
    for s in items:
        d = s.get("domain", "")
        t = s.get("title") or (s.get("text") or s.get("snippet") or "")
        g = _guess_media_type(d, t)
        bucket[g] = bucket.get(g, 0) + 1
    if not bucket:
        return "综合媒体"
    return max(bucket.items(), key=lambda x: x[1])[0]


def _build_force_groups_block(dup_keys: List[str], clusters: Dict[str, List[Dict[str, Any]]], max_members: int = 6) -> str:
    sections = []
    for key in dup_keys:
        items = clusters.get(key, [])
        region = _infer_region(items)
        mtype = _dominant_media_guess(items)
        lines = [f"[key: {key}] 预估: {region}{mtype}"]
        for s in items[:max_members]:
            domain = s.get("domain", "")
            title = s.get("title") or (s.get("text") or s.get("snippet") or "")
            lines.append(f"- {domain} | {title[:120]}")
        sections.append("\n".join(lines))
    return "\n\n".join(sections)


def _force_label_via_llm(llm, key: str, items: List[Dict[str, Any]]) -> Tuple[str, str]:
    try:
        block = _escape_braces(_build_force_groups_block([key], {key: items}))
        prompt = FORCE_LABEL_PROMPT.format(groups_block=block)
        resp = llm.invoke(prompt)
        content = resp.content.strip()
        if content.startswith("```"):
            parts = content.split("\n")
            content = "\n".join(parts[1:-1])
        arr = json.loads(content)
        if isinstance(arr, list) and arr:
            obj = arr[0]
            label = (obj.get("label") or "").strip()
            reason = (obj.get("reason") or "").strip()
            return label, reason
    except Exception:
        pass
    return "", ""


def label_clusters(llm, topic: str, clusters: Dict[str, List[Dict[str, Any]]]) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Return mapping from cluster key to human-friendly label and reasons.

    If parsing fails, fall back to the original cluster key.
    """
    label_map: Dict[str, str] = {}
    reason_map: Dict[str, str] = {}
    for key, items in clusters.items():
        prompt = CLUSTER_LABEL_PROMPT.format(
            sources_block=_escape_braces(_build_sources_block(items))
        )
        try:
            resp = llm.invoke(prompt)
            content = resp.content.strip()
            if content.startswith("```"):
                parts = content.split("\n")
                content = "\n".join(parts[1:-1])
            data = json.loads(content)
            label = (data.get("label") or "").strip()
            reason = (data.get("reason") or "").strip()
            if not label:
                label = key
            label_map[key] = label
            reason_map[key] = reason
        except Exception:
            label_map[key] = key
            reason_map[key] = ""

    # Pass 1.5: repair any placeholder labels (cluster_*) via LLM forced prompt, else heuristic
    for key, label in list(label_map.items()):
        if not label or label.startswith("cluster_"):
            items = clusters.get(key, [])
            new_label, new_reason = _force_label_via_llm(llm, key, items)
            if new_label:
                label_map[key] = new_label
                if new_reason:
                    reason_map[key] = new_reason
            else:
                region = _infer_region(items)
                mtype = _dominant_media_guess(items)
                label_map[key] = f"{region}{mtype}"
                if not reason_map.get(key):
                    reason_map[key] = "LLM命名失败，使用地区+类型启发式"
    # Second pass: disambiguate duplicate base labels with region-qualified prefixes via LLM
    base_to_keys: Dict[str, List[str]] = {}
    for k, lb in label_map.items():
        base_to_keys.setdefault(lb, []).append(k)

    for base_label, dup_keys in base_to_keys.items():
        if len(dup_keys) <= 1:
            continue
        try:
            groups_block = _escape_braces(_build_disambig_groups_block(base_label, dup_keys, clusters))
            prompt = DUPLICATE_LABEL_DISAMBIGUATION_PROMPT.format(
                base_label=_escape_braces(base_label),
                groups_block=groups_block,
            )
            resp = llm.invoke(prompt)
            content = resp.content.strip()
            if content.startswith("```"):
                parts = content.split("\n")
                content = "\n".join(parts[1:-1])
            arr = json.loads(content)
            if isinstance(arr, list):
                for obj in arr:
                    key = str(obj.get("key", "")).strip()
                    refined = (obj.get("label") or "").strip()
                    reason = (obj.get("reason") or "").strip()
                    if key in dup_keys and refined:
                        label_map[key] = refined
                        if reason:
                            reason_map[key] = reason
        except Exception:
            # Fallback: Apply heuristic region prefix
            for key in dup_keys:
                items = clusters.get(key, [])
                region = _infer_region(items)
                # region fallback only if region distribution is dominant (>=50%) else use 跨区域 prefix
                region_counts: Dict[str, int] = {}
                for s in items:
                    rg = _infer_region([s])
                    region_counts[rg] = region_counts.get(rg, 0) + 1
                total = sum(region_counts.values()) or 1
                r_sorted = sorted(region_counts.items(), key=lambda x: -x[1])
                if r_sorted and r_sorted[0][1] / total >= 0.5:
                    label_map[key] = f"{r_sorted[0][0]}{base_label}"
                elif len(r_sorted) <= 3:
                    multi = "、".join([r[0] for r in r_sorted])
                    label_map[key] = f"{multi}{base_label}"
                else:
                    label_map[key] = f"跨区域{base_label}"

    # Pass 3: if duplicates still remain, request a more open qualifier refinement
    base_to_keys = {}
    for k, lb in label_map.items():
        base_to_keys.setdefault(lb, []).append(k)
    for base_label, dup_keys in base_to_keys.items():
        if len(dup_keys) <= 1:
            continue
        try:
            # Build comparative groups with current labels and samples
            sections = []
            for key in dup_keys:
                items = clusters.get(key, [])
                region_guess = _infer_region(items)
                mtype = _dominant_media_guess(items)
                # compute distribution context again
                region_counts: Dict[str, int] = {}
                lang_counts: Dict[str, int] = {}
                for s in items:
                    rg = _infer_region([s])
                    region_counts[rg] = region_counts.get(rg, 0) + 1
                    lg = s.get("language") or "unknown"
                    lang_counts[lg] = lang_counts.get(lg, 0) + 1
                def fmt_dist(dct: Dict[str, int]) -> str:
                    parts = [f"{k}:{v}" for k, v in sorted(dct.items(), key=lambda x: -x[1])]
                    return ", ".join(parts[:6])
                lines = [
                    f"[key: {key}] 当前标签: {label_map[key]} | 预估主: {region_guess}{mtype}",
                    f"地区分布: {fmt_dist(region_counts)}",
                    f"语言分布: {fmt_dist(lang_counts)}",
                ]
                for s in items[:6]:
                    domain = s.get("domain", "")
                    title = s.get("title") or (s.get("text") or s.get("snippet") or "")
                    lines.append(f"- {domain} | {title[:120]}")
                sections.append("\n".join(lines))
            groups_block = _escape_braces("\n\n".join(sections))
            prompt = CONFLICT_LABEL_REFINEMENT_PROMPT.format(groups_block=groups_block)
            resp = llm.invoke(prompt)
            content = resp.content.strip()
            if content.startswith("```"):
                parts = content.split("\n")
                content = "\n".join(parts[1:-1])
            arr = json.loads(content)
            if isinstance(arr, list):
                for obj in arr:
                    key = str(obj.get("key", "")).strip()
                    refined = (obj.get("label") or "").strip()
                    reason = (obj.get("reason") or "").strip()
                    if key in dup_keys and refined:
                        label_map[key] = refined
                        if reason:
                            reason_map[key] = reason
        except Exception:
            # Fallback: simple language-based qualifier
            for key in dup_keys:
                items = clusters.get(key, [])
                titles = " ".join((s.get("title") or s.get("text") or s.get("snippet") or "") for s in items)
                if re.search(r"[\u4e00-\u9fff]", titles) and not re.search(r"[A-Za-z]", titles):
                    qual = "中文"
                elif re.search(r"[A-Za-z]", titles) and not re.search(r"[\u4e00-\u9fff]", titles):
                    qual = "英文"
                else:
                    qual = "多语"
                label_map[key] = f"{qual}{base_label}"

    # Final safeguard: if still duplicates remain, add numbered suffixes
    seen: Dict[str, int] = {}
    final_map: Dict[str, str] = {}
    for key, label in label_map.items():
        cnt = seen.get(label, 0) + 1
        seen[label] = cnt
        if cnt == 1:
            final_map[key] = label
        else:
            final_map[key] = f"{label}（{cnt}）"
    return final_map, reason_map
