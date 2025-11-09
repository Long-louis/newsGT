"""Application settings and configuration management"""

import os
from typing import Optional
from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Azure OpenAI Configuration
    azure_openai_endpoint: str
    azure_openai_api_key: str
    azure_openai_deployment_name: str = "gpt-4"
    azure_openai_api_version: str = "2024-02-15-preview"
    
    # Exa AI Configuration
    exa_api_key: str
    
    # LangSmith Configuration
    langsmith_api_key: Optional[str] = None
    langsmith_project: str = "newgt-fact-checker"
    langsmith_tracing_v2: bool = True
    
    # Application Configuration
    log_level: str = "INFO"
    cache_expire_hours: int = 24
    max_concurrent_requests: int = 5
    
    # Search Configuration
    max_search_results: int = 10
    max_fetch_pages: int = 5
    search_timeout: int = 30
    
    # White list Configuration
    sources_config_path: str = "src/config/sources.json"
    
    model_config = {
        "env_file": ".env",
        "env_file_encoding": "utf-8",
        "case_sensitive": False
    }


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance"""
    return Settings()


def setup_langsmith():
    """Setup LangSmith tracing"""
    settings = get_settings()
    
    if settings.langsmith_api_key:
        os.environ["LANGCHAIN_TRACING_V2"] = str(settings.langsmith_tracing_v2).lower()
        os.environ["LANGCHAIN_API_KEY"] = settings.langsmith_api_key
        os.environ["LANGCHAIN_PROJECT"] = settings.langsmith_project
        print(f"✓ LangSmith tracing enabled for project: {settings.langsmith_project}")
    else:
        print("⚠ LangSmith API key not found, tracing disabled")

