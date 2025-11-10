"""LLM-based divergence analysis across category narratives."""

import json
from typing import List, Dict, Any
from src.echo_chamber.prompts import COMPARISON_PROMPT


def build_narratives_block(narratives: List[Dict[str, Any]]) -> str:
    parts = []
    for n in narratives:
        parts.append(
            f"Category: {n.get('category')}\nTone: {n.get('tone')}\nFraming: {n.get('framing')}\nStance: {n.get('stance')}\nEmphasis: {', '.join(n.get('emphasized_elements', []))}\nClaims: {', '.join(n.get('core_claims', []))}\n---"
        )
    return "\n".join(parts)


def analyze_divergence(llm, topic: str, narrative_summaries: List[Dict[str, Any]]) -> Dict[str, Any]:
    prompt = COMPARISON_PROMPT.format(
        topic=topic,
        narratives_block=build_narratives_block(narrative_summaries)
    )
    resp = llm.invoke(prompt)
    content = resp.content.strip()
    if content.startswith("```"):
        lines = content.split("\n")
        content = "\n".join(lines[1:-1])
    try:
        data = json.loads(content)
    except Exception:
        data = {
            "framing_divergence": 0.0,
            "tone_divergence": 0.0,
            "emphasis_divergence": 0.0,
            "stance_divergence": 0.0,
            "divergence_score": 0.0,
            "notes": ["Failed to parse comparison JSON"],
        }
    return data
