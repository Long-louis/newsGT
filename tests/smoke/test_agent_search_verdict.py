import json
from types import SimpleNamespace, MethodType

import pytest

from src.core.agent.orchestrator import FactCheckAgent
from src.core.models import ClaimFingerprint, EvidenceCard, SearchPlanStep


class StubTrace:
    def __init__(self) -> None:
        self.steps = []

    def add_step(self, step_name, query, results, metadata=None):
        self.steps.append(
            {
                "step": step_name,
                "query": query,
                "results": results,
                "metadata": metadata or {},
            }
        )

    def get_summary(self) -> str:
        return f"{len(self.steps)} steps recorded"


class StubLLM:
    def __init__(self):
        self._responses = {
            "事实核查与新闻聚类分析师": '{"category_map": {"ID_0": "Fact_A"}, "category_descriptions": {"Fact_A": "示例聚类"}}',
            "信源分类专家": '{"trusted_domains": [], "avoid_domains": []}',
        }

    def with_config(self, metadata=None):
        return self

    def invoke(self, prompt: str):
        for key, value in self._responses.items():
            if key in prompt:
                return SimpleNamespace(content=value)
        return SimpleNamespace(content="{}")


class StubSearchPlanner:
    def build_plan(self, **kwargs):
        return [
            SearchPlanStep(tool="exa_search", query="Example query", rationale="collect evidence"),
            SearchPlanStep(tool="bocha_search", query="备用查询", rationale="补充线索"),
        ]


class StubRanker:
    def rank_evidence(self, **kwargs):
        return [
            {
                "url": "https://official.example/report",
                "score": 0.92,
                "title": "Official Report",
                "tier": "official",
            }
        ]


class StubDecider:
    def decide(self, **kwargs):
        return {
            "verdict": "supported",
            "confidence": 0.85,
            "key_sources": [
                {
                    "url": "https://official.example/report",
                    "title": "Official Report",
                    "quote": "Key statement",
                    "tier": "official",
                }
            ],
            "reasoning": "Sufficient high-tier evidence",
            "caveats": [],
        }


class StubGuard:
    def validate_evidence(self, evidence_list, thread_id=None):
        return {"passed": True, "issues": []}

    def validate_verdict(self, preliminary_verdict, evidence_list, thread_id=None):
        return {"passed": True, "issues": []}

    def enforce_minimum_standards(self, preliminary_verdict, evidence_validation, thread_id=None):
        return preliminary_verdict


class StubSearcher:
    STEP_WHITELIST = "whitelist_priority"
    STEP_TIMELINE = "timeline_backtrack"
    STEP_OFFICIAL = "official_documents"
    STEP_CROSS_VALIDATION = "cross_validation"
    STEP_SOCIAL = "social_media"
    STEP_REVERSE = "reverse_verification"

    def __init__(self):
        self.official_domains = ["official.example"]
        self.news_wire_domains = []
        self.priority_domains = ["official.example"]

    @staticmethod
    def _merge_evidence_lists(existing, new):
        return (existing or []) + (new or [])

    @staticmethod
    def has_sufficient_evidence(evidence):
        return bool(evidence)

    @staticmethod
    def count_high_tier_sources(evidence, dynamic_domains=None):
        return len(evidence or [])

    @staticmethod
    def count_official_sources(evidence):
        return sum(1 for item in evidence if "official" in (item.get("domain", "") or ""))

    @staticmethod
    def count_independent_sources(evidence):
        domains = {item.get("domain") for item in evidence if item.get("domain")}
        return len(domains)


def make_agent(tmp_path):
    agent = FactCheckAgent.__new__(FactCheckAgent)

    agent.settings = SimpleNamespace(enable_mindspider=False)
    agent.sources_config = {
        "official": {"domains": [{"url": "official.example"}], "name": "Official"},
        "news_wire": {"domains": [], "name": "Wire"},
        "mainstream": {"domains": [], "name": "Mainstream"},
    }
    sources_path = tmp_path / "sources.json"
    sources_path.write_text(json.dumps(agent.sources_config), encoding="utf-8")
    agent.sources_config_path = str(sources_path)
    agent._source_repository = SimpleNamespace(path=sources_path, save=lambda config: None)

    agent.llm = StubLLM()
    agent.search_planner = StubSearchPlanner()
    agent.planner = SimpleNamespace()
    agent.searcher = StubSearcher()
    agent.ranker = StubRanker()
    agent.decider = StubDecider()
    agent.guard = StubGuard()
    agent.claim_initializer = SimpleNamespace()
    agent._search_trace_cls = StubTrace
    agent._config = SimpleNamespace()
    agent._dependencies = SimpleNamespace()

    def stub_run_planned_step(
        self,
        plan_step,
        claim_info,
        key_elements,
        fingerprint,
        depth,
        thread_id,
        dynamic_domains,
        is_open,
    ):
        evidence = [
            {
                "url": "https://official.example/article",
                "title": "Official Article",
                "snippet": "Evidence supporting the claim.",
                "domain": "official.example",
            }
        ]
        trace_info = {
            "step_label": plan_step.tool,
            "query": plan_step.query,
            "results_count": len(evidence),
        }
        return evidence, trace_info

    agent._run_planned_step = MethodType(stub_run_planned_step, agent)
    agent._assess_open_search_results = MethodType(lambda self, *args, **kwargs: {}, agent)
    agent._integrate_trusted_domains = MethodType(lambda self, entries: [], agent)

    return agent


def test_plan_and_execute_search_nodes(tmp_path):
    agent = make_agent(tmp_path)
    fingerprint = ClaimFingerprint(text="Example claim")
    base_state = {
        "claim": {"claim": "Example claim"},
        "fingerprint": fingerprint,
        "depth": "quick",
        "search_round": 0,
        "decision_history": [],
        "return_trace": True,
        "thread_id": "thread-1",
    }

    planned = agent._plan_search_node(base_state)
    assert planned["search_plan_steps"], "Planner should return search plan steps"

    execution_state = {**base_state, **planned}
    execution_result = agent._execute_search_node(execution_state)
    assert execution_result["new_evidence_cards"], "Execution should yield evidence cards"
    assert execution_result["search_round"] == 1

    cluster_state = {
        "thread_id": "thread-1",
        "evidence_cards": execution_result["evidence_cards"],
    }
    clusters = agent._cluster_evidence_node(cluster_state)
    assert "evidence_clusters" in clusters
    evaluation = agent._evaluate_clusters_node({**cluster_state, **clusters})
    assert "cluster_evaluation" in evaluation


def test_verdict_nodes_generate_and_finalize(tmp_path):
    agent = make_agent(tmp_path)

    evidence_card = EvidenceCard(
        url="https://official.example/article",
        domain="official.example",
        title="Official Article",
        tier="official",
        snippet="Key facts reported by official source.",
    )

    preliminary_state = {
        "claim": {"claim": "Government announced new policy", "key_elements": {}},
        "evidence_list": [
            {
                "url": evidence_card.url,
                "title": evidence_card.title,
                "snippet": evidence_card.snippet,
                "tier": evidence_card.tier,
            }
        ],
        "evidence_cards": [evidence_card],
        "evidence_validation": {"issues": []},
        "evidence_stats": {"total": 1},
        "search_trace": SimpleNamespace(get_summary=lambda: "1 step recorded"),
        "decision_history": [],
        "dynamic_trusted_domains": ["official.example"],
        "thread_id": "thread-2",
    }

    verdict_result = agent._generate_verdict_node(preliminary_state)
    preliminary_verdict = verdict_result["preliminary_verdict"]
    assert preliminary_verdict["verdict"] == "supported"

    reputation_state = {
        "ranked_evidence": agent.ranker.rank_evidence(),
        "evidence_clusters": {
            "category_map": {"card_0": "Fact_A"},
            "category_descriptions": {"Fact_A": "Official confirmation"},
        },
        "evidence_cards": [evidence_card],
        "thread_id": "thread-2",
    }
    reputation_update = agent._update_source_reputation_node(reputation_state)
    assert reputation_update == {}

    finalize_state = {
        **preliminary_state,
        **verdict_result,
        "preliminary_verdict": preliminary_verdict,
        "trace_payload": verdict_result.get("trace_payload"),
        "return_trace": True,
    }
    final_result = agent._finalize_verdict_node(finalize_state)
    final_output = final_result["final_output"]
    assert final_output["verdict"] == "supported"
    assert final_output["sources"]

