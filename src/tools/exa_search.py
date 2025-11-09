"""Exa AI search tool for LangChain"""

import json
from loguru import logger
from typing import Optional, List, Dict, Any
from datetime import datetime
from pydantic import BaseModel, Field, PrivateAttr
from langchain.tools import BaseTool
from exa_py import Exa

from src.config.settings import get_settings


class ExaSearchInput(BaseModel):
    """Input schema for Exa search tool"""
    query: str = Field(description="Search query")
    num_results: int = Field(default=10, description="Number of results to return")
    include_domains: Optional[List[str]] = Field(
        default=None,
        description="List of domains to include in search"
    )
    exclude_domains: Optional[List[str]] = Field(
        default=None,
        description="List of domains to exclude from search"
    )
    start_published_date: Optional[str] = Field(
        default=None,
        description="Start date for published content (YYYY-MM-DD)"
    )
    end_published_date: Optional[str] = Field(
        default=None,
        description="End date for published content (YYYY-MM-DD)"
    )


class ExaSearchTool(BaseTool):
    """Tool for searching using Exa AI"""
    
    name: str = "exa_search"
    description: str = """
    Search for news articles and web content using Exa AI.
    Supports filtering by domain whitelist and date range.
    Returns URLs, titles, snippets, and publication dates.
    Use this tool to find credible sources for fact-checking claims.
    """
    args_schema: type[BaseModel] = ExaSearchInput
    
    _client: Exa = PrivateAttr()

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        settings = get_settings()
        self._client = Exa(api_key=settings.exa_api_key)
    
    def _run(
        self,
        query: str,
        num_results: int = 10,
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        start_published_date: Optional[str] = None,
        end_published_date: Optional[str] = None,
    ) -> str:
        """Execute the search"""
        logger.bind(component="exa_search").info(
            "Executing Exa search query='{}' num_results={} include_domains={} exclude_domains={}",
            query,
            num_results,
            include_domains,
            exclude_domains,
        )
        try:
            search_params = {
                "query": query,
                "num_results": num_results,
            }
            
            # Add domain filters
            if include_domains:
                search_params["include_domains"] = include_domains
            if exclude_domains:
                search_params["exclude_domains"] = exclude_domains
            
            # Add date filters
            if start_published_date:
                search_params["start_published_date"] = start_published_date
            if end_published_date:
                search_params["end_published_date"] = end_published_date
            
            # Execute search
            response = self._client.search_and_contents(**search_params)
            result_count = len(getattr(response, "results", []))
            logger.bind(component="exa_search").info(
                "Exa search completed: {} results",
                result_count,
            )
            
            # Format results
            results = []
            for result in response.results:
                result_dict = {
                    "url": result.url,
                    "title": result.title or "No title",
                    "text": result.text[:500] if result.text else "No content",
                    "published_date": result.published_date or "Unknown",
                    "author": result.author or "Unknown",
                }
                results.append(result_dict)
            
            logger.bind(component="exa_search").debug(
                "Exa search detailed results: {}",
                json.dumps(results, ensure_ascii=False)[:4000]
            )
            
            return self._format_results(results)
            
        except Exception as e:
            logger.bind(component="exa_search").error("Error during Exa search: {}", e)
            return f"Error during Exa search: {str(e)}"
    
    async def _arun(self, *args, **kwargs) -> str:
        """Async version - not implemented yet"""
        return self._run(*args, **kwargs)
    
    def _format_results(self, results: List[Dict[str, Any]]) -> str:
        """Format search results for LLM consumption"""
        if not results:
            return "No results found."
        
        formatted = f"Found {len(results)} results:\n\n"
        for i, result in enumerate(results, 1):
            formatted += f"[{i}] {result['title']}\n"
            formatted += f"URL: {result['url']}\n"
            formatted += f"Published: {result['published_date']}\n"
            formatted += f"Author: {result['author']}\n"
            formatted += f"Snippet: {result['text'][:200]}...\n\n"
        
        return formatted


class ExaFindSimilarTool(BaseTool):
    """Tool for finding similar content using Exa AI"""
    
    name: str = "exa_find_similar"
    description: str = """
    Find similar articles to a given URL using Exa AI.
    Useful for finding related reporting on the same topic from different sources.
    """
    
    _client: Exa = PrivateAttr()

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        settings = get_settings()
        self._client = Exa(api_key=settings.exa_api_key)
    
    def _run(
        self,
        url: str,
        num_results: int = 5,
        include_domains: Optional[List[str]] = None,
    ) -> str:
        """Find similar content"""
        logger.bind(component="exa_search").info(
            "Executing Exa find_similar url='{}' num_results={} include_domains={}",
            url,
            num_results,
            include_domains,
        )
        try:
            search_params = {
                "url": url,
                "num_results": num_results,
            }
            
            if include_domains:
                search_params["include_domains"] = include_domains
            
            response = self._client.find_similar_and_contents(**search_params)
            result_count = len(getattr(response, "results", []))
            logger.bind(component="exa_search").info(
                "Exa find_similar completed: {} results",
                result_count,
            )
            
            results = []
            for result in response.results:
                result_dict = {
                    "url": result.url,
                    "title": result.title or "No title",
                    "text": result.text[:500] if result.text else "No content",
                    "published_date": result.published_date or "Unknown",
                }
                results.append(result_dict)
            
            logger.bind(component="exa_search").debug(
                "Exa find_similar detailed results: {}",
                json.dumps(results, ensure_ascii=False)[:4000]
            )
            
            return self._format_results(results)
            
        except Exception as e:
            logger.bind(component="exa_search").error("Error finding similar content: {}", e)
            return f"Error finding similar content: {str(e)}"
    
    async def _arun(self, *args, **kwargs) -> str:
        """Async version - not implemented yet"""
        return self._run(*args, **kwargs)
    
    def _format_results(self, results: List[Dict[str, Any]]) -> str:
        """Format results"""
        if not results:
            return "No similar content found."
        
        formatted = f"Found {len(results)} similar articles:\n\n"
        for i, result in enumerate(results, 1):
            formatted += f"[{i}] {result['title']}\n"
            formatted += f"URL: {result['url']}\n"
            formatted += f"Published: {result['published_date']}\n"
            formatted += f"Snippet: {result['text'][:200]}...\n\n"
        
        return formatted


def create_exa_tools() -> List[BaseTool]:
    """Create and return all Exa tools"""
    return [
        ExaSearchTool(),
        ExaFindSimilarTool(),
    ]

