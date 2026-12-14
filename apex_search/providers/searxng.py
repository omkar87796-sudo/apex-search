"""SearXNG Provider for Meta-Search"""
import asyncio
import time
from typing import List, Optional, Dict, Any
import httpx
import structlog

from apex_search.config import get_settings
from apex_search.models import SearchResult, Highlight, SearchType

logger = structlog.get_logger()


class SearXNGProvider:
    """SearXNG meta-search engine client"""

    def __init__(self):
        self.settings = get_settings()
        self.client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self):
        self.client = httpx.AsyncClient(
            base_url=self.settings.searxng_url,
            timeout=httpx.Timeout(self.settings.searxng_timeout),
            headers={"Accept": "application/json"}
        )
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.client:
            await self.client.aclose()

    async def search(
        self,
        query: str,
        num_results: int = 10,
        categories: Optional[List[str]] = None,
        language: str = "en",
        safe_search: int = 1,
        time_range: Optional[str] = None,
    ) -> List[SearchResult]:
        """Search via SearXNG"""
        if not self.client:
            raise RuntimeError("Provider not initialized. Use async context manager.")

        params = {
            "q": query,
            "format": "json",
            "categories": ",".join(categories) if categories else "general",
            "language": language,
            "safesearch": safe_search,
        }
        if time_range:
            params["time_range"] = time_range

        try:
            response = await self.client.get("/search", params=params)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("results", [])[:num_results]:
                result = SearchResult(
                    id=item.get("url", ""),
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    publishedDate=None,  # SearXNG doesn't always provide this
                    score=item.get("score", 0.0),
                    highlights=[Highlight(text=item.get("content", "")[:500])] if item.get("content") else [],
                    source="searxng",
                    metadata={
                        "engine": item.get("engine", ""),
                        "category": item.get("category", ""),
                    }
                )
                results.append(result)

            return results

        except httpx.HTTPError as e:
            logger.error("searxng_search_failed", error=str(e))
            raise

    async def health_check(self) -> bool:
        """Check if SearXNG is healthy"""
        if not self.client:
            return False
        try:
            resp = await self.client.get("/healthz")
            return resp.status_code == 200
        except Exception:
            return False


async def search_searxng(
    query: str,
    num_results: int = 10,
    **kwargs
) -> List[SearchResult]:
    """Convenience function for SearXNG search"""
    async with SearXNGProvider() as provider:
        return await provider.search(query, num_results, **kwargs)