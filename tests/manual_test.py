"""Manual testing script for fact-checking agent"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.core.agent import create_agent
from tests.test_cases import ALL_TEST_CASES


def test_single_case(agent, test_case):
    """Test a single case"""
    print(f"\n{'='*80}")
    print(f"Test Case: {test_case['id']}")
    print(f"Description: {test_case['description']}")
    print(f"{'='*80}")
    print(f"\nInput Text:\n{test_case['text']}")
    print(f"\nExpected Verdict: {test_case.get('expected_verdict', 'N/A')}")
    print(f"\n{'─'*80}")
    
    try:
        result = agent.verify(
            input_text=test_case['text'],
            depth="quick",  # Use quick for testing
            return_trace=True
        )
        
        print(f"\n✓ Processing completed in {result['processing_time']:.2f}s")
        print(f"  Overall Credibility: {result['overall_credibility']:.2f}")
        print(f"  Claims Found: {len(result['claims'])}")
        
        for i, claim in enumerate(result['claims'], 1):
            print(f"\n  Claim {i}:")
            print(f"    Text: {claim['claim'][:100]}...")
            print(f"    Verdict: {claim['verdict']}")
            print(f"    Confidence: {claim['confidence']:.2f}")
            print(f"    Evidence: {len(claim['key_sources'])} sources")
            
            if claim['key_sources']:
                print(f"    Top Source: {claim['key_sources'][0]['title'][:60]}")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main testing function"""
    print("🚀 Initializing Fact Check Agent...")
    
    try:
        agent = create_agent()
        print("✓ Agent initialized successfully\n")
    except Exception as e:
        print(f"✗ Failed to initialize agent: {e}")
        return
    
    # Select test cases
    print("Available test categories:")
    print("  1. True news (verifiable facts)")
    print("  2. False news (fabricated claims)")
    print("  3. Unverifiable claims")
    print("  4. Opinion statements")
    print("  5. Complex mixed claims")
    print("  6. All test cases")
    
    choice = input("\nSelect category (1-6) or press Enter for quick test: ").strip()
    
    if not choice:
        # Quick test with one case
        test_case = ALL_TEST_CASES[0]
        test_single_case(agent, test_case)
        return
    
    if choice == "6":
        test_cases = ALL_TEST_CASES
    else:
        category_map = {
            "1": [c for c in ALL_TEST_CASES if c['id'].startswith('true_')],
            "2": [c for c in ALL_TEST_CASES if c['id'].startswith('false_')],
            "3": [c for c in ALL_TEST_CASES if c['id'].startswith('unverifiable_')],
            "4": [c for c in ALL_TEST_CASES if c['id'].startswith('opinion_')],
            "5": [c for c in ALL_TEST_CASES if c['id'].startswith('complex_')],
        }
        test_cases = category_map.get(choice, [])
    
    if not test_cases:
        print("No test cases selected")
        return
    
    # Run tests
    print(f"\n🧪 Running {len(test_cases)} test case(s)...")
    
    success_count = 0
    for test_case in test_cases:
        if test_single_case(agent, test_case):
            success_count += 1
        
        if len(test_cases) > 1:
            input("\nPress Enter to continue to next test...")
    
    print(f"\n{'='*80}")
    print(f"Summary: {success_count}/{len(test_cases)} tests completed successfully")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()

