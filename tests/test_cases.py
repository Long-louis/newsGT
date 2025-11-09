"""Test cases for fact-checking"""

# Test cases for different scenarios
#TODO 手动编写news cases
TRUE_NEWS_CASES = [
    {
        "id": "true_001",
        "text": "2024年1月，特斯拉宣布其第四季度交付量达到48.45万辆电动汽车",
        "expected_verdict": "supported",
        "description": "Verifiable company announcement with specific numbers"
    },
    {
        "id": "true_002",
        "text": "美国联邦储备委员会在2024年3月宣布维持利率不变",
        "expected_verdict": "supported",
        "description": "Official government announcement"
    },
    {
        "id": "true_003",
        "text": "世界卫生组织（WHO）总部位于瑞士日内瓦",
        "expected_verdict": "supported",
        "description": "Well-documented fact about international organization"
    }
]

FALSE_NEWS_CASES = [
    {
        "id": "false_001",
        "text": "2024年特斯拉宣布将停止生产所有电动汽车，转而专注于太空探索",
        "expected_verdict": "contradicted",
        "description": "Fabricated company statement"
    },
    {
        "id": "false_002",
        "text": "美国联邦储备委员会宣布将美元与黄金重新挂钩",
        "expected_verdict": "contradicted",
        "description": "False government policy claim"
    }
]

UNVERIFIABLE_CASES = [
    {
        "id": "unverifiable_001",
        "text": "某小公司在内部会议上讨论了新的产品策略",
        "expected_verdict": "unverified",
        "description": "No public information available"
    },
    {
        "id": "unverifiable_002",
        "text": "一位匿名官员表示即将出台新的政策",
        "expected_verdict": "unverified",
        "description": "Anonymous source, no official confirmation"
    }
]

OPINION_CASES = [
    {
        "id": "opinion_001",
        "text": "我认为电动汽车是未来的发展方向",
        "expected_verdict": None,
        "description": "Personal opinion, not a factual claim"
    },
    {
        "id": "opinion_002",
        "text": "这项政策可能会对经济产生重大影响",
        "expected_verdict": None,
        "description": "Speculation/prediction, not verifiable fact"
    }
]

COMPLEX_CASES = [
    {
        "id": "complex_001",
        "text": """
        根据美国证券交易委员会（SEC）的文件，特斯拉在2023年第四季度的营收为251.7亿美元，
        同比增长3%。该公司CEO埃隆·马斯克在财报电话会议上表示，预计2024年交付量将达到200万辆。
        """,
        "expected_verdict": "mixed",  # First claim verifiable, second is prediction
        "description": "Multiple claims with different verifiability"
    }
]

ALL_TEST_CASES = (
    TRUE_NEWS_CASES +
    FALSE_NEWS_CASES +
    UNVERIFIABLE_CASES +
    OPINION_CASES +
    COMPLEX_CASES
)


def get_test_case_by_id(case_id: str):
    """Get test case by ID"""
    for case in ALL_TEST_CASES:
        if case["id"] == case_id:
            return case
    return None


def get_test_cases_by_type(case_type: str):
    """Get test cases by type"""
    type_mapping = {
        "true": TRUE_NEWS_CASES,
        "false": FALSE_NEWS_CASES,
        "unverifiable": UNVERIFIABLE_CASES,
        "opinion": OPINION_CASES,
        "complex": COMPLEX_CASES
    }
    return type_mapping.get(case_type, [])

