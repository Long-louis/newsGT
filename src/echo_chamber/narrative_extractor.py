"""LLM-guided narrative extraction per category."""

import json
from typing import List, Dict, Any
from datetime import datetime
from src.echo_chamber.prompts import NARRATIVE_EXTRACTION_PROMPT


def build_sources_block(sources: List[Dict[str, Any]], max_len: int = 6) -> str:
    block = []
    for s in sources[:max_len]:
        piece = f"Title: {s.get('title','')}\nDomain: {s.get('domain','')}\nCategory: {s.get('category','')}\nSnippet: {(s.get('text') or s.get('snippet',''))[:300]}\n---"
        block.append(piece)
    return "\n".join(block)


def extract_narrative(llm, category: str, topic: str, sources: List[Dict[str, Any]]):
    prompt = NARRATIVE_EXTRACTION_PROMPT.format(
        category=category,
        topic=topic,
        sources_block=build_sources_block(sources)
    )
    resp = llm.invoke(prompt)
    content = resp.content.strip()
    if content.startswith("```"):
        lines = content.split("\n")
        content = "\n".join(lines[1:-1])
    try:
        data = json.loads(content)
    except Exception:
        # fallback minimal structure
        data = {
            "core_claims": [],
            "tone": "unclear",
            "framing": "unclear",
            "emphasized_elements": [],
            "omissions": [],
            "stance": "unclear",
            "raw_summary": content[:400],
        }
    data["_extracted_at"] = datetime.utcnow().isoformat()
    return data
