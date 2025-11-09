from src.core.claim_initializer import ClaimInitializer
from src.core.models import ClaimFingerprint


class DummyLLM:
    def invoke(self, prompt: str):
        raise NotImplementedError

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
