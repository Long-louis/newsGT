"""Web content fetching and extraction tools"""

import time
import random
from typing import Optional, Dict, Any
from datetime import datetime
from urllib.parse import urlparse
import httpx
import trafilatura
from trafilatura.settings import use_config
from pydantic import BaseModel, Field
from langchain.tools import BaseTool


# User-Agent rotation pool
USER_AGENTS = [
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/121.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Safari/605.1.15",
]


class URLCache:
    """Simple in-memory cache for fetched URLs"""
    
    def __init__(self, expire_hours: int = 24):
        self.cache: Dict[str, Dict[str, Any]] = {}
        self.expire_hours = expire_hours
    
    def get(self, url: str) -> Optional[Dict[str, Any]]:
        """Get cached content if not expired"""
        if url in self.cache:
            cached = self.cache[url]
            age_hours = (time.time() - cached["timestamp"]) / 3600
            if age_hours < self.expire_hours:
                return cached["content"]
            else:
                del self.cache[url]
        return None
    
    def set(self, url: str, content: Dict[str, Any]):
        """Cache content"""
        self.cache[url] = {
            "content": content,
            "timestamp": time.time()
        }


# Global cache instance
_url_cache = URLCache(expire_hours=24)

# Rate limiting: track last request time per domain
_domain_last_request: Dict[str, float] = {}


def _rate_limit(domain: str, min_interval: float = 1.0):
    """Enforce rate limiting per domain"""
    if domain in _domain_last_request:
        elapsed = time.time() - _domain_last_request[domain]
        if elapsed < min_interval:
            time.sleep(min_interval - elapsed)
    _domain_last_request[domain] = time.time()


class WebFetchInput(BaseModel):
    """Input schema for web fetch tool"""
    url: str = Field(description="URL to fetch and extract content from")
    use_cache: bool = Field(default=True, description="Whether to use cached content")


class WebFetchTool(BaseTool):
    """Tool for fetching and extracting web content"""
    
    name: str = "web_fetch"
    description: str = """
    Fetch and extract clean text content from a URL.
    Extracts article title, main text, publication date, and author.
    Use this to retrieve full article content for fact-checking.
    """
    args_schema: type[BaseModel] = WebFetchInput
    
    def _run(self, url: str, use_cache: bool = True) -> str:
        """Fetch and extract content from URL"""
        
        # Check cache first
        if use_cache:
            cached = _url_cache.get(url)
            if cached:
                return self._format_result(cached)
        
        try:
            # Parse domain for rate limiting
            domain = urlparse(url).netloc
            _rate_limit(domain, min_interval=1.0)
            
            # Fetch content with random User-Agent
            headers = {
                "User-Agent": random.choice(USER_AGENTS),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                "Accept-Language": "en-US,en;q=0.9,zh-CN,zh;q=0.8",
            }
            
            with httpx.Client(timeout=30.0, follow_redirects=True) as client:
                response = client.get(url, headers=headers)
                response.raise_for_status()
                html = response.text
            
            # Configure trafilatura for better extraction
            config = use_config()
            config.set("DEFAULT", "EXTRACTION_TIMEOUT", "30")
            
            # Extract content
            extracted = trafilatura.extract(
                html,
                include_comments=False,
                include_tables=True,
                no_fallback=False,
                config=config,
                output_format="json",
            )
            
            if not extracted:
                return f"Failed to extract content from {url}"
            
            # Parse JSON output
            import json
            content = json.loads(extracted)
            
            result = {
                "url": url,
                "title": content.get("title", "No title"),
                "text": content.get("text", ""),
                "author": content.get("author", "Unknown"),
                "date": content.get("date", "Unknown"),
                "hostname": content.get("hostname", domain),
                "description": content.get("description", ""),
            }
            
            # Cache the result
            if use_cache:
                _url_cache.set(url, result)
            
            return self._format_result(result)
            
        except httpx.HTTPStatusError as e:
            return f"HTTP error fetching {url}: {e.response.status_code}"
        except httpx.RequestError as e:
            return f"Request error fetching {url}: {str(e)}"
        except Exception as e:
            return f"Error extracting content from {url}: {str(e)}"
    
    async def _arun(self, *args, **kwargs) -> str:
        """Async version - not implemented yet"""
        return self._run(*args, **kwargs)
    
    def _format_result(self, result: Dict[str, Any]) -> str:
        """Format extraction result"""
        formatted = f"Title: {result['title']}\n"
        formatted += f"URL: {result['url']}\n"
        formatted += f"Published: {result['date']}\n"
        formatted += f"Author: {result['author']}\n"
        formatted += f"Domain: {result['hostname']}\n"
        if result.get('description'):
            formatted += f"Description: {result['description']}\n"
        formatted += f"\nContent:\n{result['text'][:2000]}"
        if len(result['text']) > 2000:
            formatted += f"\n\n... (truncated, total length: {len(result['text'])} chars)"
        return formatted


class TimeExtractorTool(BaseTool):
    """Tool for extracting and parsing publication time from text"""
    
    name: str = "extract_time"
    description: str = """
    Extract and parse publication date/time from article text or metadata.
    Returns standardized date format (YYYY-MM-DD).
    """
    
    def _run(self, text: str) -> str:
        """Extract time information"""
        try:
            import dateparser
            from datetime import datetime
            
            # Common date patterns in Chinese and English
            date_patterns = [
                r'\d{4}年\d{1,2}月\d{1,2}日',
                r'\d{4}-\d{2}-\d{2}',
                r'\d{4}/\d{2}/\d{2}',
                r'[A-Za-z]+ \d{1,2}, \d{4}',
            ]
            
            import re
            dates_found = []
            
            for pattern in date_patterns:
                matches = re.findall(pattern, text[:1000])  # Search first 1000 chars
                for match in matches:
                    parsed = dateparser.parse(match)
                    if parsed:
                        dates_found.append(parsed)
            
            if dates_found:
                # Return the earliest date (likely publication date)
                earliest = min(dates_found)
                return earliest.strftime("%Y-%m-%d")
            
            return "Unknown date"
            
        except Exception as e:
            return f"Error extracting date: {str(e)}"
    
    async def _arun(self, *args, **kwargs) -> str:
        """Async version"""
        return self._run(*args, **kwargs)


def create_web_tools() -> list[BaseTool]:
    """Create and return all web fetching tools"""
    return [
        WebFetchTool(),
        TimeExtractorTool(),
    ]

