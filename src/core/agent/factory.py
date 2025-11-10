"""Factory utilities for constructing the fact-checking agent."""

from __future__ import annotations

from typing import Any, Dict, TYPE_CHECKING

from langchain_openai import AzureChatOpenAI

from src.config.settings import Settings, get_settings, setup_langsmith, setup_logging
from src.core.claim_initializer import create_claim_initializer
from src.core.decider import create_decider
from src.core.guard import create_guard
from src.core.planner import create_planner
from src.core.ranker import create_ranker
from src.core.search_plan import create_search_planner
from src.core.searcher import SearchTrace, create_searcher

from .config import AgentConfig, AgentDependencies, AgentServices
from .repositories import SourceConfigRepository

if TYPE_CHECKING:
    from .orchestrator import FactCheckAgent


def _build_llm(settings: Settings) -> AzureChatOpenAI:
    return AzureChatOpenAI(
        azure_endpoint=settings.azure_openai_endpoint,
        api_key=settings.azure_openai_api_key,
        api_version=settings.azure_openai_api_version,
        deployment_name=settings.azure_openai_deployment_name,
        temperature=0.1,
    )


def create_agent() -> "FactCheckAgent":
    """Construct the default FactCheckAgent with production wiring."""
    # Lazy import to avoid circular dependency during module import.
    from .orchestrator import FactCheckAgent

    settings = get_settings()
    setup_langsmith()
    setup_logging()

    source_repository = SourceConfigRepository(settings.sources_config_path)
    sources_config = source_repository.load()
    llm = _build_llm(settings)

    services = AgentServices(
        planner=create_planner(llm),
        searcher=create_searcher(
            llm,
            sources_config,
            enable_mindspider=settings.enable_mindspider,
        ),
        ranker=create_ranker(llm, sources_config),
        decider=create_decider(llm),
        guard=create_guard(sources_config),
        claim_initializer=create_claim_initializer(llm),
        search_planner=create_search_planner(
            llm, enable_mindspider=settings.enable_mindspider
        ),
        search_trace_cls=SearchTrace,
    )

    dependencies = AgentDependencies(
        llm=llm,
        source_repository=source_repository,
        services=services,
    )

    config = AgentConfig(
        settings=settings,
        sources_config=sources_config,
        sources_config_path=settings.sources_config_path,
    )

    return FactCheckAgent(config=config, dependencies=dependencies)

