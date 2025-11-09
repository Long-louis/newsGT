from dataclasses import dataclass

from src.core.claim_initializer import ClaimInitializer


@dataclass
class DummyResponse:
    content: str


class DummyLLM:
    def __init__(self, content: str | None = None, raise_error: bool = False):
        self._content = content
        self._raise_error = raise_error

    def invoke(self, prompt: str):
        if self._raise_error:
            raise RuntimeError("simulated-llm-error")
        if self._content is None:
            raise NotImplementedError
        return DummyResponse(self._content)

    def with_config(self, metadata=None):
        return self


def test_claim_initializer_marks_unverifiable_when_missing_elements():
    initializer = ClaimInitializer(DummyLLM())
    claim_info = {
        "claim": "",
        "key_elements": {
            "subject": "",
            "action": "",
            "event_time": "",
            "value": "",
        },
    }

    result = initializer.initialize(claim_info, depth="quick")
    assert result["needs_human_review"] is True
    assert result["preliminary_verdict"]["verdict"] == "unverified"


def test_claim_initializer_sets_search_budgets():
    initializer = ClaimInitializer(DummyLLM())
    claim_info = {
        "claim": "某公司在2024年第二季度盈利增长20%",
        "key_elements": {
            "subject": "某公司",
            "action": "盈利增长",
            "event_time": "2024年第二季度",
            "value": "20%",
        },
    }

    result = initializer.initialize(claim_info, depth="standard")
    assert result["needs_human_review"] is False
    assert result["max_search_rounds"] == 3
    assert result["search_round"] == 0
    assert result["aggregated_evidence"] == []
    assert result["search_errors"] == []


def test_claim_initializer_allows_location_when_time_missing():
    initializer = ClaimInitializer(DummyLLM())
    claim_info = {
        "claim": "世界卫生组织总部位于瑞士日内瓦",
        "key_elements": {
            "subject": "世界卫生组织",
            "action": "总部位于",
            "location": "瑞士日内瓦",
            "event_time": "",
            "value": "",
        },
    }

    result = initializer.initialize(claim_info, depth="standard")
    assert result["needs_human_review"] is False
    assert "fingerprint" in result


def test_claim_initializer_enriches_missing_elements():
    llm = DummyLLM(
        content='{"subject": "匈牙利", "action": "获得制裁豁免", "event_time": "2024年", "claim_time": "", "value": "", "location": ""}'
    )
    initializer = ClaimInitializer(llm)
    claim_info = {
        "claim": "川普给予匈牙利一年俄罗斯石油制裁豁免期",
        "key_elements": {},
    }

    result = initializer.initialize(claim_info, depth="standard", thread_id="test")
    assert result["needs_human_review"] is False
    assert "init:enriched" in result["decision_history"]
    fingerprint = result["fingerprint"]
    assert fingerprint.is_verifiable is True
    assert "匈牙利" in fingerprint.summary()


def test_claim_initializer_auto_continue_when_enrich_fails():
    llm = DummyLLM(raise_error=True)
    initializer = ClaimInitializer(llm)
    claim_info = {
        "claim": "川普给予匈牙利一年俄罗斯石油制裁豁免期",
        "key_elements": {},
    }

    result = initializer.initialize(claim_info, depth="standard", thread_id="test")
    assert result["needs_human_review"] is False
    assert "init:auto_continue" in result["decision_history"]
    fingerprint = result["fingerprint"]
    assert fingerprint.is_verifiable is True
