"""Application settings and configuration management"""

import os
import sys
from typing import Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache
from loguru import logger


class Settings(BaseSettings):
    """Application settings loaded from environment variables"""
    
    # Azure OpenAI Configuration
    azure_openai_endpoint: str
    azure_openai_api_key: str
    azure_openai_deployment_name: str = "gpt-4"
    azure_openai_api_version: str = "2024-02-15-preview"
    
    # Exa AI Configuration
    exa_api_key: str

    # Bocha Web Search Configuration
    bocha_api_key: Optional[str] = None
    
    # LangSmith Configuration
    langsmith_api_key: Optional[str] = None
    langsmith_project: str = "newgt-fact-checker"
    langsmith_tracing_v2: bool = True
    
    # Application Configuration
    log_level: str = "INFO"
    log_file_path: str = "logs/fact_checker.log"
    log_json_path: str = "logs/fact_checker.json"  # JSON format for analysis
    log_file_max_bytes: int = 5 * 1024 * 1024  # 5 MB
    log_file_backup_count: int = 5
    cache_expire_hours: int = 24
    max_concurrent_requests: int = 5
    
    # Search Configuration
    max_search_results: int = 10
    max_fetch_pages: int = 5
    search_timeout: int = 30
    
    # White list Configuration
    sources_config_path: str = "src/config/sources.json"
    
    # Database Configuration (optional, for MindSpider compatibility)
    db_dialect: Optional[str] = None
    sqlite_db_path: Optional[str] = None
    enable_mindspider: bool = False
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"  # Ignore extra fields from environment
    )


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


def setup_logging():
    """Setup structured logging with Loguru for better visualization"""
    settings = get_settings()
    
    # Remove default handler
    logger.remove()
    
    # Ensure log directory exists
    log_dir = os.path.dirname(settings.log_file_path) or "."
    os.makedirs(log_dir, exist_ok=True)
    
    # Map log level string to loguru level
    level_map = {
        "DEBUG": "DEBUG",
        "INFO": "INFO",
        "WARNING": "WARNING",
        "ERROR": "ERROR",
        "CRITICAL": "CRITICAL"
    }
    log_level = level_map.get(settings.log_level.upper(), "INFO")
    
    # Console handler with colors and rich formatting
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | <level>{message}</level>",
        level=log_level,
        colorize=True,
        backtrace=True,
        diagnose=True,
    )
    
    # Human-readable file handler with colors for tail -f support
    logger.add(
        settings.log_file_path,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> | <level>{message}</level>",
        level=log_level,
        rotation="5 MB",
        retention=settings.log_file_backup_count,
        compression="zip",
        encoding="utf-8",
        colorize=True,  # Enable colors in log file for tail -f
        backtrace=True,
        diagnose=True,
    )
    
    # JSON format file handler for structured analysis
    logger.add(
        settings.log_json_path,
        format="{time} | {level} | {name} | {message} | {extra}",
        level=log_level,
        rotation="5 MB",
        retention=settings.log_file_backup_count,
        compression="zip",
        encoding="utf-8",
        serialize=True,  # JSON format
        backtrace=True,
        diagnose=True,
    )
    
    logger.info("Logging configured with Loguru (level={}, files={}, {})", 
                log_level, settings.log_file_path, settings.log_json_path)

