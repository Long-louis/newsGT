"""End-to-end integration tests for fact-checking agent"""

import pytest
from src.core.agent import create_agent
from tests.test_cases import ALL_TEST_CASES, TRUE_NEWS_CASES


@pytest.fixture(scope="module")
def agent():
    """Create agent instance for testing"""
    return create_agent()


def test_agent_initialization(agent):
    """Test that agent can be initialized successfully"""
    assert agent is not None
    assert hasattr(agent, 'verify')
    assert hasattr(agent, 'search_planner')
    assert hasattr(agent, '_source_repository')
    assert str(agent._source_repository.path) == agent.sources_config_path


def test_agent_verify_basic(agent):
    """Test basic verify functionality with a simple claim"""
    test_text = "世界卫生组织（WHO）总部位于瑞士日内瓦"
    
    result = agent.verify(
        input_text=test_text,
        depth="quick",
        return_trace=False
    )
    
    # Verify result structure
    assert "claims" in result
    assert "overall_credibility" in result
    assert "processing_time" in result
    assert isinstance(result["claims"], list)
    assert len(result["claims"]) > 0
    
    # Verify claim structure
    claim = result["claims"][0]
    assert "claim" in claim
    assert "verdict" in claim
    assert "confidence" in claim
    assert claim["verdict"] in ["supported", "contradicted", "unverified", "disputed"]


def test_agent_verify_with_trace(agent):
    """Test verify with trace enabled"""
    test_text = "2024年1月，特斯拉宣布其第四季度交付量达到48.45万辆电动汽车"
    
    result = agent.verify(
        input_text=test_text,
        depth="quick",
        return_trace=True
    )
    
    assert "claims" in result
    assert "search_trace" in result
    # search_trace can be empty list if no trace was generated
    assert isinstance(result["search_trace"], list)


def test_agent_handles_opinion_statements(agent):
    """Test that agent correctly handles opinion statements"""
    test_text = "我认为电动汽车是未来的发展方向"
    
    result = agent.verify(
        input_text=test_text,
        depth="quick",
        return_trace=False
    )
    
    # Opinion statements may return empty claims or mark as unverifiable
    assert "claims" in result
    # Either no claims found, or claims marked as unverifiable
    if len(result["claims"]) > 0:
        for claim in result["claims"]:
            # Opinion statements should not be marked as supported
            assert claim["verdict"] != "supported"


@pytest.mark.parametrize("test_case", TRUE_NEWS_CASES[:2])  # Test first 2 true news cases
def test_agent_with_test_cases(agent, test_case):
    """Test agent with predefined test cases"""
    result = agent.verify(
        input_text=test_case["text"],
        depth="quick",
        return_trace=False
    )
    
    assert "claims" in result
    assert len(result["claims"]) > 0
    
    # Verify each claim has required fields
    for claim in result["claims"]:
        assert "claim" in claim
        assert "verdict" in claim
        assert "confidence" in claim
        assert 0 <= claim["confidence"] <= 1


def test_search_planner_integration(agent):
    """Test that search planner is properly integrated"""
    from src.core.models import ClaimFingerprint
    
    fingerprint = ClaimFingerprint(
        text="测试主张",
        entities=["测试实体"],
        event_type="测试事件",
    )
    
    plan = agent.search_planner.build_plan(
        fingerprint=fingerprint,
        depth="quick",
        search_round=0,
        decision_history=[],
    )
    
    assert isinstance(plan, list)
    assert len(plan) > 0
    assert hasattr(plan[0], 'tool')
    assert hasattr(plan[0], 'query')
    assert hasattr(plan[0], 'rationale')

