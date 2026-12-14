"""Tavily Provider for Live Web Search"""
import asyncio
import time
from typing import List, Optional, Dict, Any
import httpx
import structlog

from apex_search.config import get_settings
from apex_search.models import SearchResult, Highlight, ExtractResult

logger = structlog.get_logger()


class TavilyProvider:
    """Tavily API client for search, extract, crawl, map"""

    def __init__(self, api_key: Optional[str] = None):
        self.settings = get_settings()
        self.api_key = api_key or self.settings.tavily_api_key
        self.client: Optional[httpx.AsyncClient] = None
        self.base_url = "https://api.tavily.com"

    async def __aenter__(self):
        if not self.api_key:
            raise ValueError("Tavily API key required")
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(30.0),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.client:
            await self.client.aclose()

    async def search(
        self,
        query: str,
        num_results: int = 10,
        search_depth: str = "basic",
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        include_raw_content: bool = False,
        chunks_per_source: int = 3,
    ) -> List[SearchResult]:
        """Search via Tavily API"""
        if not self.client:
            raise RuntimeError("Provider not initialized")

        payload = {
            "query": query,
            "search_depth": search_depth,
            "max_results": num_results,
            "include_raw_content": include_raw_content,
            "chunks_per_source": chunks_per_source,
        }
        if include_domains:
            payload["include_domains"] = include_domains
        if exclude_domains:
            payload["exclude_domains"] = exclude_domains

        try:
            response = await self.client.post("/search", json=payload)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("results", []):
                highlights = []
                if item.get("content"):
                    highlights.append(Highlight(text=item["content"][:500]))

                result = SearchResult(
                    id=item.get("url", ""),
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    publishedDate=None,
                    score=item.get("score", 0.0),
                    highlights=highlights,
                    text=item.get("raw_content") if include_raw_content else item.get("content"),
                    source="tavily",
                    metadata={
                        "tavily_id": item.get("id"),
                    }
                )
                results.append(result)

            return results

        except httpx.HTTPError as e:
            logger.error("tavily_search_failed", error=str(e))
            raise

    async def extract(
        self,
        urls: List[str],
        query: Optional[str] = None,
        extract_depth: str = "basic",
        chunks_per_source: int = 3,
        format: str = "markdown",
    ) -> List[ExtractResult]:
        """Extract content from URLs"""
        if not self.client:
            raise RuntimeError("Provider not initialized")

        payload = {
            "urls": urls,
            "extract_depth": extract_depth,
            "chunks_per_source": chunks_per_source,
            "format": format,
        }
        if query:
            payload["query"] = query

        try:
            response = await self.client.post("/extract", json=payload)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("results", []):
                result = ExtractResult(
                    url=item.get("url", ""),
                    title=item.get("title"),
                    rawContent=item.get("raw_content", ""),
                    markdown=item.get("markdown"),
                    chunks=item.get("chunks"),
                    images=item.get("images"),
                    favicon=item.get("favicon"),
                    statusCode=item.get("status_code", 200),
                    error=item.get("error"),
                )
                results.append(result)

            return results

        except httpx.HTTPError as e:
            logger.error("tavily_extract_failed", error=str(e))
            raise

    async def crawl(
        self,
        url: str,
        max_depth: int = 3,
        max_pages: int = 100,
        instructions: Optional[str] = None,
        extract_depth: str = "basic",
    ) -> Dict[str, Any]:
        """Crawl a website"""
        if not self.client:
            raise RuntimeError("Provider not initialized")

        payload = {
            "url": url,
            "max_depth": max_depth,
            "max_pages": max_pages,
            "extract_depth": extract_depth,
        }
        if instructions:
            payload["instructions"] = instructions

        try:
            response = await self.client.post("/crawl", json=payload)
            response.raise_for_status()
            return response.json()

        except httpx.HTTPError as e:
            logger.error("tavily_crawl_failed", error=str(e))
            raise

    async def map(
        self,
        url: str,
        instructions: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Map a website structure"""
        if not self.client:
            raise RuntimeError("Provider not initialized")

        payload = {"url": url}
        if instructions:
            payload["instructions"] = instructions

        try:
            response = await self.client.post("/map", json=payload)
            response.raise_for_status()
            return response.json()

        except httpx.HTTPError as e:
            logger.error("tavily_map_failed", error=str(e))
            raise

    async def research(
        self,
        query: str,
        model: str = "pro",
        max_sources: int = 50,
    ) -> Dict[str, Any]:
        """Deep research via Tavily"""
        if not self.client:
            raise RuntimeError("Provider not initialized")

        payload = {
            "query": query,
            "model": model,
            "max_sources": max_sources,
        }

        try:
            response = await self.client.post("/research", json=payload)
            response.raise_for_status()
            return response.json()

        except httpx.HTTPError as e:
            logger.error("tavily_research_failed", error=str(e))
            raise


async def search_tavily(
    query: str,
    num_results: int = 10,
    **kwargs
) -> List[SearchResult]:
    """Convenience function for Tavily search"""
    async with TavilyProvider() as provider:
        return await provider.search(query, num_results, **kwargs)