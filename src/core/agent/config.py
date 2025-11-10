"""Lightweight agent configuration and dependency contracts."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Type

from langchain_openai import AzureChatOpenAI

from src.config.settings import Settings
from src.core.searcher import SearchTrace

from .repositories import SourceConfigRepository


@dataclass(frozen=True)
class AgentConfig:
    """Configuration bundle required by the fact-checking agent."""

    settings: Settings
    sources_config: Dict[str, Any]
    sources_config_path: str

    @property
    def enable_mindspider(self) -> bool:
        return bool(self.settings.enable_mindspider)


@dataclass(frozen=True)
class AgentDependencies:
    """Runtime collaborators used by the fact-checking agent."""

    llm: AzureChatOpenAI
    source_repository: SourceConfigRepository
    services: "AgentServices"


@dataclass(frozen=True)
class AgentServices:
    """Collection of helper components used throughout the workflow."""

    planner: Any
    searcher: Any
    ranker: Any
    decider: Any
    guard: Any
    claim_initializer: Any
    search_planner: Any
    search_trace_cls: Type[SearchTrace]

