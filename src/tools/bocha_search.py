"""Bocha web search tool for Chinese content."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import requests
from langchain.tools import BaseTool
from loguru import logger
from pydantic import BaseModel, Field, PrivateAttr

from src.config.settings import get_settings


class BochaSearchInput(BaseModel):
    """Input schema for Bocha web search."""

    query: str = Field(description="Search query")
    count: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Number of results to return (1-20)",
    )
    freshness: str = Field(
        default="noLimit",
        description="Freshness filter: noLimit|oneDay|oneWeek|oneMonth|oneYear",
    )
    summary: bool = Field(
        default=True,
        description="Whether to return long-form summaries",
    )


class BochaSearchTool(BaseTool):
    """Tool for searching Chinese web content via Bocha API."""

    name: str = "bocha_search"
    description: str = (
        "Search Chinese web content using the Bocha Web Search API. "
        "Returns titles, URLs, summaries, site metadata, and publish dates in semantic order."
    )
    args_schema: type[BaseModel] = BochaSearchInput

    _api_key: Optional[str] = PrivateAttr()
    _session: requests.Session = PrivateAttr()
    _endpoint: str = PrivateAttr(default="https://api.bochaai.com/v1/web-search")

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        settings = get_settings()
        self._api_key = settings.bocha_api_key
        self._session = requests.Session()

    def _run(
        self,
        query: str,
        count: int = 10,
        freshness: str = "noLimit",
        summary: bool = True,
    ) -> str:
        """Execute the Bocha search request."""
        if not self._api_key:
            logger.bind(component="bocha_search").warning(
                "Bocha API key not configured; skipping search"
            )
            return "Bocha Web Search is not configured (missing API key)."

        payload = {
            "query": query,
            "count": max(1, min(count, 20)),
            "freshness": freshness or "noLimit",
            "summary": bool(summary),
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        logger.bind(component="bocha_search").info(
            "Executing Bocha search query='{}' count={} freshness={}",
            query,
            payload["count"],
            payload["freshness"],
        )

        try:
            response = self._session.post(
                self._endpoint, headers=headers, json=payload, timeout=15
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            logger.bind(component="bocha_search").error(
                "Bocha search request failed: {}", exc
            )
            return f"Error during Bocha search: {exc}"

        try:
            data = response.json()
        except ValueError as exc:
            logger.bind(component="bocha_search").error(
                "Failed to parse Bocha response as JSON: {}", exc
            )
            return "Error during Bocha search: invalid JSON response."

        if data.get("code") != 200:
            message = data.get("msg") or data.get("message") or "Unknown error"
            logger.bind(component="bocha_search").warning(
                "Bocha API returned non-success status: {} - {}",
                data.get("code"),
                message,
            )
            return f"Bocha search failed: {message}"

        pages = (
            data.get("data", {})
            .get("webPages", {})
            .get("value", [])
        )

        if not pages:
            logger.bind(component="bocha_search").info(
                "Bocha search completed with no results"
            )
            return "No results found."

        results: List[Dict[str, Any]] = []
        for page in pages:
            results.append(
                {
                    "title": page.get("name") or "No title",
                    "url": page.get("url") or "",
                    "text": (page.get("summary") or "")[:500],
                    "published_date": page.get("dateLastCrawled") or "Unknown",
                    "author": page.get("siteName") or "Unknown",
                    "site_icon": page.get("siteIcon"),
                }
            )

        logger.bind(component="bocha_search").debug(
            "Bocha search detailed results: {}",
            json.dumps(results, ensure_ascii=False)[:4000],
        )

        return self._format_results(results)

    async def _arun(self, *args: Any, **kwargs: Any) -> str:  # pragma: no cover - async passthrough
        return self._run(*args, **kwargs)

    def _format_results(self, results: List[Dict[str, Any]]) -> str:
        if not results:
            return "No results found."

        formatted = f"Found {len(results)} results:\n\n"
        for index, result in enumerate(results, 1):
            formatted += f"[{index}] {result['title']}\n"
            formatted += f"URL: {result['url']}\n"
            formatted += f"Published: {result['published_date']}\n"
            formatted += f"Author: {result['author']}\n"
            formatted += f"Snippet: {result['text'][:200]}...\n\n"

        return formatted

