from dataclasses import dataclass

import pytest

from src.core.models import ClaimFingerprint
from src.core.search_plan import SearchPlanner


@dataclass
class DummyResponse:
    content: str


class DummyLLM:
    def __init__(self, content: str | None = None, raise_error: bool = False):
        self._content = content
        self._raise_error = raise_error

    def invoke(self, prompt: str):
        if self._raise_error:
            raise RuntimeError("llm failure")
        return DummyResponse(self._content or "[]")

    def with_config(self, metadata=None):
        return self


@pytest.fixture
def fingerprint() -> ClaimFingerprint:
    return ClaimFingerprint(
        text="某公司宣布在2024年第二季度盈利增长20%",
        entities=["某公司"],
        event_type="盈利增长",
        timeframe="2024Q2",
        numeric_value="20%",
        topics=["finance"],
    )


def test_search_planner_parses_llm_plan(fingerprint: ClaimFingerprint):
    llm_payload = (
        '[{"tool":"exa_search","query":"某公司 盈利增长 20%","rationale":"验证盈利公告"},'
        '{"tool":"searx_search","query":"某公司 财报 2024","rationale":"查找财报明细","parameters":{"time_range":{"start":"2024-01-01","end":"2024-06-30"}}}]'
    )
    planner = SearchPlanner(DummyLLM(content=llm_payload))
    plan = planner.build_plan(
        fingerprint=fingerprint,
        depth="standard",
        search_round=0,
        decision_history=[],
    )

    assert len(plan) == 2
    assert plan[0].tool == "exa_search"
    assert plan[0].query == "某公司 盈利增长 20%"
    assert plan[0].parameters == {}
    assert plan[1].tool == "searx_search"
    assert plan[1].parameters.get("time_range") == {
        "start": "2024-01-01",
        "end": "2024-06-30",
    }


def test_search_planner_uses_fallback_on_error(fingerprint: ClaimFingerprint):
    planner = SearchPlanner(DummyLLM(raise_error=True))
    plan = planner.build_plan(
        fingerprint=fingerprint,
        depth="standard",
        search_round=1,
        decision_history=["plan:previous"],
    )

    assert len(plan) >= 1
    assert plan[0].tool == "exa_search"
    assert plan[0].query.startswith(fingerprint.text)
