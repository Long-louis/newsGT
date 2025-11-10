"""Baseline smoke tests for the current verification workflow."""

import pytest

from src.core.agent import create_agent


@pytest.fixture(scope="module")
def agent():
    """Provide a shared agent instance for smoke tests."""
    return create_agent()


@pytest.fixture(scope="module")
def quick_result(agent):
    """Run a representative verification once to anchor expectations."""
    text = "世界卫生组织总部位于瑞士日内瓦，这一事实广为报道。"
    return agent.verify(
        input_text=text,
        depth="quick",
        return_trace=True,
    )


def test_verify_result_shape(quick_result):
    """Ensure verify returns the expected top-level payload."""
    assert isinstance(quick_result, dict)
    assert quick_result["request_id"]
    assert isinstance(quick_result["processing_time"], float)
    assert 0.0 <= quick_result["overall_credibility"] <= 1.0
    assert isinstance(quick_result["claims"], list)
    assert isinstance(quick_result["search_trace"], list)


def test_verify_metadata_contract(quick_result):
    """Validate metadata wiring stays consistent."""
    metadata = quick_result["metadata"]
    assert metadata["depth"] == "quick"
    assert metadata["claims_analyzed"] == len(quick_result["claims"])
    assert metadata["thread_id"] == quick_result["thread_id"]
    assert "timestamp" in metadata


def test_verify_claim_fields(quick_result):
    """Check each claim contains the agreed-upon fields."""
    assert quick_result["claims"], "Expected at least one claim in baseline result"
    claim = quick_result["claims"][0]
    for field in ("claim", "verdict", "confidence"):
        assert field in claim
    assert 0.0 <= claim["confidence"] <= 1.0
    if "key_sources" in claim:
        assert isinstance(claim["key_sources"], list)


def test_verify_trace_payload(quick_result):
    """Ensure trace aggregation still produces structured data."""
    traces = quick_result["search_trace"]
    for trace in traces:
        assert "claim_index" in trace
        assert "trace" in trace
        payload = trace["trace"]
        assert isinstance(payload, dict)
        assert "steps" in payload

