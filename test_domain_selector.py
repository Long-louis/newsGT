"""Test file for DomainSelector module"""

import json
from unittest.mock import Mock, MagicMock, patch
from langchain_openai import AzureChatOpenAI
from src.core.domain_selector import DomainSelector, create_domain_selector


def test_domain_selector_initialization():
    """Test DomainSelector initialization"""
    # Mock LLM
    llm = Mock(spec=AzureChatOpenAI)
    
    # Mock sources config
    sources_config = {
        "academic_top": {
            "score": 1.0,
            "domains": [
                {
                    "url": "nature.com",
                    "categories": ["science", "academic"]
                }
            ]
        },
        "official": {
            "score": 0.9,
            "domains": [
                {
                    "url": "gov.cn",
                    "categories": ["official", "government"]
                }
            ]
        }
    }
    
    selector = DomainSelector(llm, sources_config)
    
    assert selector.llm == llm
    assert selector.sources_config == sources_config
    assert "science" in selector.category_to_domains
    assert "official" in selector.category_to_domains


def test_category_mapping():
    """Test category to domain mapping"""
    llm = Mock(spec=AzureChatOpenAI)
    
    sources_config = {
        "academic_top": {
            "score": 1.0,
            "domains": [
                {
                    "url": "nature.com",
                    "categories": ["science", "academic"]
                },
                {
                    "url": "science.org",
                    "categories": ["science"]
                }
            ]
        }
    }
    
    selector = DomainSelector(llm, sources_config)
    
    # Check that science category maps to both domains
    assert "nature.com" in selector.category_to_domains["science"]
    assert "science.org" in selector.category_to_domains["science"]
    assert "nature.com" in selector.category_to_domains["academic"]


def test_domain_to_tier_mapping():
    """Test domain to tier mapping"""
    llm = Mock(spec=AzureChatOpenAI)
    
    sources_config = {
        "academic_top": {
            "score": 1.0,
            "domains": [
                {
                    "url": "nature.com",
                    "categories": ["science"]
                }
            ]
        },
        "official": {
            "score": 0.9,
            "domains": [
                {
                    "url": "gov.cn",
                    "categories": ["official"]
                }
            ]
        }
    }
    
    selector = DomainSelector(llm, sources_config)
    
    assert "nature.com" in selector.domain_to_tier
    assert "gov.cn" in selector.domain_to_tier
    
    tier_name, tier_score, tier_index = selector.domain_to_tier["nature.com"]
    assert tier_name == "academic_top"
    assert tier_score == 1.0


def test_llm_recommend_categories():
    """Test LLM category recommendation"""
    llm = Mock(spec=AzureChatOpenAI)
    
    # Mock LLM response
    mock_response = Mock()
    mock_response.content = json.dumps({
        "categories": ["science", "academic"],
        "reasoning": "Test reasoning"
    })
    llm.invoke.return_value = mock_response
    
    sources_config = {
        "academic_top": {
            "score": 1.0,
            "domains": [
                {
                    "url": "nature.com",
                    "categories": ["science", "academic"]
                }
            ]
        }
    }
    
    selector = DomainSelector(llm, sources_config)
    
    claim = "Test claim about science"
    key_elements = {"source_type": "academic"}
    
    with patch('src.config.prompts.get_domain_selector_prompt') as mock_prompt:
        mock_prompt.return_value = "Test prompt"
        
        categories = selector._llm_recommend_categories(claim, key_elements)
        
        assert categories == ["science", "academic"]
        llm.invoke.assert_called_once()


def test_select_domains():
    """Test domain selection flow"""
    llm = Mock(spec=AzureChatOpenAI)
    
    # Mock LLM response
    mock_response = Mock()
    mock_response.content = json.dumps({
        "categories": ["science", "academic"],
        "reasoning": "Test reasoning"
    })
    llm.invoke.return_value = mock_response
    
    sources_config = {
        "academic_top": {
            "score": 1.0,
            "domains": [
                {
                    "url": "nature.com",
                    "categories": ["science", "academic"]
                },
                {
                    "url": "science.org",
                    "categories": ["science"]
                }
            ]
        },
        "official": {
            "score": 0.9,
            "domains": [
                {
                    "url": "gov.cn",
                    "categories": ["official"]
                }
            ]
        }
    }
    
    selector = DomainSelector(llm, sources_config)
    
    claim = "Test claim about science"
    key_elements = {"source_type": "academic"}
    
    with patch('src.config.prompts.get_domain_selector_prompt') as mock_prompt:
        mock_prompt.return_value = "Test prompt"
        
        domains = selector.select_domains(claim, key_elements, max_domains=5)
        
        # Should return domains sorted by tier
        assert len(domains) > 0
        assert "nature.com" in domains or "science.org" in domains


def test_fallback_categories():
    """Test fallback category inference"""
    llm = Mock(spec=AzureChatOpenAI)
    sources_config = {
        "official": {
            "score": 0.9,
            "domains": [
                {
                    "url": "gov.cn",
                    "categories": ["official"]
                }
            ]
        }
    }
    
    selector = DomainSelector(llm, sources_config)
    
    # Test official source type
    key_elements = {"source_type": "official"}
    categories = selector._fallback_categories(key_elements)
    assert "official" in categories
    
    # Test financial source type
    key_elements = {"source_type": "financial"}
    categories = selector._fallback_categories(key_elements)
    assert "finance" in categories or "official" in categories


def test_fallback_domains():
    """Test fallback domain selection"""
    llm = Mock(spec=AzureChatOpenAI)
    
    sources_config = {
        "academic_top": {
            "score": 1.0,
            "domains": [
                {
                    "url": "nature.com",
                    "categories": ["science"]
                }
            ]
        },
        "official": {
            "score": 0.9,
            "domains": [
                {
                    "url": "gov.cn",
                    "categories": ["official"]
                }
            ]
        },
        "news_wire": {
            "score": 0.8,
            "domains": [
                {
                    "url": "xinhuanet.com",
                    "categories": ["news"]
                }
            ]
        }
    }
    
    selector = DomainSelector(llm, sources_config)
    fallback_domains = selector._fallback_domains()
    
    assert len(fallback_domains) > 0
    assert "nature.com" in fallback_domains
    assert "gov.cn" in fallback_domains


def test_sort_by_tier():
    """Test domain sorting by tier priority"""
    llm = Mock(spec=AzureChatOpenAI)
    
    sources_config = {
        "academic_top": {
            "score": 1.0,
            "domains": [
                {
                    "url": "nature.com",
                    "categories": ["science"]
                }
            ]
        },
        "official": {
            "score": 0.9,
            "domains": [
                {
                    "url": "gov.cn",
                    "categories": ["official"]
                }
            ]
        },
        "mainstream": {
            "score": 0.7,
            "domains": [
                {
                    "url": "example.com",
                    "categories": ["news"]
                }
            ]
        }
    }
    
    selector = DomainSelector(llm, sources_config)
    
    # Test sorting
    domains = ["example.com", "nature.com", "gov.cn"]
    sorted_domains = selector._sort_by_tier(domains)
    
    # academic_top should come first
    assert sorted_domains[0] == "nature.com"
    # official should come before mainstream
    assert sorted_domains.index("gov.cn") < sorted_domains.index("example.com")


def test_create_domain_selector():
    """Test factory function"""
    llm = Mock(spec=AzureChatOpenAI)
    sources_config = {
        "official": {
            "score": 0.9,
            "domains": [
                {
                    "url": "gov.cn",
                    "categories": ["official"]
                }
            ]
        }
    }
    
    selector = create_domain_selector(llm, sources_config)
    
    assert isinstance(selector, DomainSelector)
    assert selector.llm == llm
    assert selector.sources_config == sources_config


def test_json_parsing_with_markdown():
    """Test JSON parsing when LLM returns markdown code block"""
    llm = Mock(spec=AzureChatOpenAI)
    
    # Mock response with markdown code block
    mock_response = Mock()
    mock_response.content = "```json\n" + json.dumps({
        "categories": ["science"],
        "reasoning": "Test"
    }) + "\n```"
    llm.invoke.return_value = mock_response
    
    sources_config = {
        "academic_top": {
            "score": 1.0,
            "domains": [
                {
                    "url": "nature.com",
                    "categories": ["science"]
                }
            ]
        }
    }
    
    selector = DomainSelector(llm, sources_config)
    
    with patch('src.config.prompts.get_domain_selector_prompt') as mock_prompt:
        mock_prompt.return_value = "Test prompt"
        
        categories = selector._llm_recommend_categories("test", {})
        assert categories == ["science"]


if __name__ == "__main__":
    # Run basic tests
    print("Running DomainSelector tests...")
    
    try:
        test_domain_selector_initialization()
        print("✓ Initialization test passed")
        
        test_category_mapping()
        print("✓ Category mapping test passed")
        
        test_domain_to_tier_mapping()
        print("✓ Domain to tier mapping test passed")
        
        test_fallback_categories()
        print("✓ Fallback categories test passed")
        
        test_fallback_domains()
        print("✓ Fallback domains test passed")
        
        test_sort_by_tier()
        print("✓ Sort by tier test passed")
        
        test_create_domain_selector()
        print("✓ Factory function test passed")
        
        print("\n✅ All basic tests passed!")
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()

