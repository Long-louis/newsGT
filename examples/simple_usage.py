"""Simple usage example for the fact-checking agent"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.core.agent import create_agent


def example_1_simple_fact():
    """Example 1: Verify a simple factual claim"""
    print("=" * 80)
    print("Example 1: Simple Fact Verification")
    print("=" * 80)
    
    agent = create_agent()
    
    text = "美国宇航局（NASA）成立于1958年7月29日"
    
    print(f"\nInput: {text}")
    print("\nProcessing...")
    
    result = agent.verify(
        input_text=text,
        depth="quick"
    )
    
    print(f"\n✓ Overall Credibility: {result['overall_credibility']:.2f}")
    
    for claim in result['claims']:
        print(f"\nClaim: {claim['claim']}")
        print(f"Verdict: {claim['verdict']}")
        print(f"Confidence: {claim['confidence']:.2f}")
        print(f"Sources: {len(claim['key_sources'])}")


def example_2_company_news():
    """Example 2: Verify company financial news"""
    print("\n" + "=" * 80)
    print("Example 2: Company Financial News")
    print("=" * 80)
    
    agent = create_agent()
    
    text = """
    特斯拉公司发布2023年第四季度财报，显示营收为251.7亿美元，
    同比增长3%。全年交付量达到180.8万辆电动汽车。
    """
    
    print(f"\nInput: {text}")
    print("\nProcessing...")
    
    result = agent.verify(
        input_text=text,
        depth="standard"
    )
    
    print(f"\n✓ Overall Credibility: {result['overall_credibility']:.2f}")
    print(f"✓ Claims Analyzed: {len(result['claims'])}")
    
    for i, claim in enumerate(result['claims'], 1):
        print(f"\n[Claim {i}]")
        print(f"Text: {claim['claim'][:80]}...")
        print(f"Verdict: {claim['verdict']}")
        print(f"Confidence: {claim['confidence']:.2f}")
        
        if claim['key_sources']:
            print(f"\nTop Source:")
            source = claim['key_sources'][0]
            print(f"  - {source['title']}")
            print(f"  - {source['url']}")
            print(f"  - Tier: {source['tier']}")


def example_3_mixed_claims():
    """Example 3: Text with multiple claims of different verifiability"""
    print("\n" + "=" * 80)
    print("Example 3: Mixed Claims")
    print("=" * 80)
    
    agent = create_agent()
    
    text = """
    根据世界卫生组织的数据，全球每年约有1500万人死于心血管疾病。
    专家认为，通过改善生活方式可以预防大多数心血管疾病。
    预计到2030年，这一数字可能会增加到2300万人。
    """
    
    print(f"\nInput: {text}")
    print("\nProcessing...")
    
    result = agent.verify(
        input_text=text,
        depth="standard"
    )
    
    print(f"\n✓ Overall Credibility: {result['overall_credibility']:.2f}")
    
    for i, claim in enumerate(result['claims'], 1):
        print(f"\n[Claim {i}]")
        print(f"Text: {claim['claim'][:100]}...")
        print(f"Verdict: {claim['verdict']}")
        print(f"Reasoning: {claim['reasoning'][:100]}...")


def main():
    """Run all examples"""
    print("\n🚀 Fact-Checking Agent - Usage Examples\n")
    print("Note: Make sure you have configured .env with required API keys\n")
    
    try:
        # Run examples
        example_1_simple_fact()
        
        input("\nPress Enter to continue to Example 2...")
        example_2_company_news()
        
        input("\nPress Enter to continue to Example 3...")
        example_3_mixed_claims()
        
        print("\n" + "=" * 80)
        print("✓ All examples completed!")
        print("=" * 80)
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        print("\nMake sure:")
        print("1. You have created .env file with required API keys")
        print("2. All dependencies are installed (uv sync)")
        print("3. You are running from the project root directory")


if __name__ == "__main__":
    main()

