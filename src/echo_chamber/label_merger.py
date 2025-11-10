"""LLM-based merging of semantically similar human-readable labels.

Takes initial labels and sample sources per label, and asks the LLM to
produce a mapping from each input label to a canonical merged label.
"""

from __future__ import annotations
from typing import Dict, List, Any
import json

from src.echo_chamber.prompts import MERGE_LABELS_PROMPT
import re


def _build_label_blocks(label_to_items: Dict[str, List[Dict[str, Any]]], max_items: int = 6) -> str:
    blocks = []
    for label, items in label_to_items.items():
        lines = []
        for s in items[:max_items]:
            domain = s.get("domain", "")
            title = s.get("title") or (s.get("text") or s.get("snippet") or "")[:80]
            lines.append(f"  - {domain} | {title[:120]}")
        block = f"[标签] {label}\n" + "\n".join(lines)
        blocks.append(block)
    return "\n\n".join(blocks)


def _escape_braces(text: str) -> str:
    # Guard against accidental format braces in source titles
    return re.sub(r"{", "{{", re.sub(r"}", "}}", text))


def merge_labels(llm, label_to_items: Dict[str, List[Dict[str, Any]]]) -> Dict[str, str]:
    """Return mapping from original label -> canonical merged label using LLM.

    If parsing fails, fall back to identity mapping.
    """
    safe_blocks = _escape_braces(_build_label_blocks(label_to_items))
    prompt = MERGE_LABELS_PROMPT.format(label_blocks=safe_blocks)
    try:
        resp = llm.invoke(prompt)
        content = resp.content.strip()
        if content.startswith("```"):
            lines = content.split("\n")
            content = "\n".join(lines[1:-1])
        mapping = json.loads(content)
        if isinstance(mapping, dict):
            # ensure all keys preserved
            for k in list(label_to_items.keys()):
                mapping.setdefault(k, k)
            return mapping
    except Exception:
        pass
    return {k: k for k in label_to_items.keys()}
