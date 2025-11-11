import json
from types import MethodType, SimpleNamespace

from src.core.agent.orchestrator import FactCheckAgent
from src.core.models import SearchPlanStep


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
    def __init__(self) -> None:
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


class StubPlanner:
    def extract_claims(self, text, thread_id=None):
        return [{"claim": text, "key_elements": {}}]

    def prioritize_claims(self, claims):
        return claims


class StubSearchPlanner:
    def build_plan(self, **kwargs):
        return [
            SearchPlanStep(
                tool="exa_search",
                query="Example query",
                rationale="collect evidence",
            ),
            SearchPlanStep(
                tool="bocha_search",
                query="备用查询",
                rationale="补充线索",
            ),
        ]


class StubSearcher:
    STEP_WHITELIST = "whitelist_priority"
    STEP_TIMELINE = "timeline_backtrack"
    STEP_OFFICIAL = "official_documents"
    STEP_CROSS_VALIDATION = "cross_validation"
    STEP_SOCIAL = "social_media"
    STEP_REVERSE = "reverse_verification"

    def __init__(self) -> None:
        self.official_domains = ["official.example"]
        self.news_wire_domains = []
        self.priority_domains = ["official.example"]

    @staticmethod
    def _merge_evidence_lists(existing, new):
        return (existing or []) + (new or [])

    def whitelist_search(
        self,
        claim,
        key_elements,
        source_type=None,
        num_results=10,
        include_domains=None,
        time_range=None,
        trace=None,
        thread_id=None,
        enforce_domain_filter=True,
        dynamic_domains=None,
        providers_override=None,
    ):
        provider = providers_override[0] if providers_override else "exa"
        return [
            {
                "url": "https://official.example/article",
                "title": "Official Article",
                "snippet": "Evidence supporting the claim.",
                "domain": "official.example",
                "published_date": "2024-01-02",
                "search_provider": provider,
            }
        ]

    def cross_validation_search(
        self,
        claim,
        key_elements,
        num_results=5,
        include_domains=None,
        trace=None,
        thread_id=None,
    ):
        return []

    def reverse_verification_search(
        self,
        claim,
        num_results=5,
        include_domains=None,
        trace=None,
        thread_id=None,
    ):
        return []

    def mindspider_sentiment_search(
        self,
        claim,
        key_elements,
        num_results=5,
        platforms=None,
        trace=None,
        thread_id=None,
    ):
        return []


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
    agent._source_repository = SimpleNamespace(
        path=sources_path, save=lambda config: None
    )

    agent.llm = StubLLM()
    agent.search_planner = StubSearchPlanner()
    agent.planner = StubPlanner()
    agent.searcher = StubSearcher()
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
        evidence = self.searcher.whitelist_search(
            claim=plan_step.query,
            key_elements=key_elements,
            providers_override=["exa"] if plan_step.tool == "exa_search" else ["bocha"],
        )
        trace_info = {
            "step_label": plan_step.tool,
            "query": plan_step.query,
            "results_count": len(evidence),
        }
        return evidence, trace_info

    agent._run_planned_step = MethodType(stub_run_planned_step, agent)
    agent._assess_open_search_results = MethodType(
        lambda self, *args, **kwargs: {}, agent
    )
    agent._integrate_trusted_domains = MethodType(lambda self, entries: [], agent)

    return agent


def test_execute_validate_and_finalize(tmp_path):
    agent = make_agent(tmp_path)
    base_state = {
        "claim": {"claim": "Government announced new policy"},
        "depth": "standard",
        "return_trace": True,
        "thread_id": "thread-1",
    }

    search_result = agent._execute_search_node(base_state)
    assert search_result["evidence_cards"], "Search should yield evidence cards"
    assert search_result["trace_payload"]["steps"], "Trace payload should record steps"

    cluster_result = agent._cluster_evidence_node(
        {
            "thread_id": base_state["thread_id"],
            "evidence_cards": search_result["evidence_cards"],
        }
    )
    clusters = cluster_result["evidence_clusters"]
    assert clusters["category_descriptions"], "Clusters should include descriptions"

    validation_state = {
        **search_result,
        "thread_id": base_state["thread_id"],
        "return_trace": True,
    }
    validation_result = agent._validate_evidence_node(validation_state)
    assert validation_result["evidence_validation"]["passed"] is True

    final_state = {
        "thread_id": base_state["thread_id"],
        "claim": base_state["claim"],
        "evidence_cards": search_result["evidence_cards"],
        "evidence_validation": validation_result["evidence_validation"],
        "evidence_clusters": clusters,
        "trace_payload": validation_result["trace_payload"],
        "return_trace": True,
    }
    final_result = agent._finalize_verdict_node(final_state)
    verdict = final_result["final_verdict"]

    assert verdict["verdict"] in {
        "supported",
        "likely_true",
        "unverified",
        "needs_review",
    }
    assert verdict["evidence_metrics"]["total"] == len(search_result["evidence_cards"])
    assert "cluster_summary" in verdict, "Final verdict should embed cluster summary"
    assert final_result["trace_payload"]["verdict"]["verdict"] == verdict["verdict"]

    reputation_update = agent._update_source_reputation_node(
        {
            "thread_id": base_state["thread_id"],
            "evidence_cards": search_result["evidence_cards"],
        }
    )
    assert reputation_update["reputation_updates"]["domains_considered"], (
        "Should consider domains"
    )
