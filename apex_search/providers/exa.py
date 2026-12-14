"""Exa Provider for Neural Search & Deep Research"""
import asyncio
import time
from typing import List, Optional, Dict, Any
import httpx
import structlog

from apex_search.config import get_settings
from apex_search.models import SearchResult, Highlight, SearchType

logger = structlog.get_logger()


class ExaProvider:
    """Exa API client for neural search, findSimilar, deep research"""

    def __init__(self, api_key: Optional[str] = None):
        self.settings = get_settings()
        self.api_key = api_key or self.settings.exa_api_key
        self.client: Optional[httpx.AsyncClient] = None
        self.base_url = "https://api.exa.ai"

    async def __aenter__(self):
        if not self.api_key:
            raise ValueError("Exa API key required")
        self.client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(60.0),  # Deep searches can be slow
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
        search_type: SearchType = SearchType.AUTO,
        contents: Optional[Dict] = None,
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        start_published_date: Optional[str] = None,
        end_published_date: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[SearchResult]:
        """Search via Exa API"""
        if not self.client:
            raise RuntimeError("Provider not initialized")

        payload = {
            "query": query,
            "numResults": num_results,
            "type": search_type.value if search_type != SearchType.AUTO else "auto",
        }

        if contents:
            payload["contents"] = contents
        if include_domains:
            payload["includeDomains"] = include_domains
        if exclude_domains:
            payload["excludeDomains"] = exclude_domains
        if start_published_date:
            payload["startPublishedDate"] = start_published_date
        if end_published_date:
            payload["endPublishedDate"] = end_published_date
        if category:
            payload["category"] = category

        try:
            response = await self.client.post("/search", json=payload)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("results", []):
                highlights = []
                for h in item.get("highlights", []):
                    highlights.append(Highlight(text=h))

                result = SearchResult(
                    id=item.get("id", ""),
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    publishedDate=item.get("publishedDate"),
                    author=item.get("author"),
                    score=item.get("score", 0.0),
                    highlights=highlights,
                    text=item.get("text"),
                    summary=item.get("summary"),
                    image=item.get("image"),
                    entities=item.get("entities"),
                    source="exa",
                )
                results.append(result)

            return results

        except httpx.HTTPError as e:
            logger.error("exa_search_failed", error=str(e))
            raise

    async def find_similar(
        self,
        url: str,
        num_results: int = 10,
        contents: Optional[Dict] = None,
        exclude_source_domain: bool = False,
    ) -> List[SearchResult]:
        """Find similar pages via Exa"""
        if not self.client:
            raise RuntimeError("Provider not initialized")

        payload = {
            "url": url,
            "numResults": num_results,
            "excludeSourceDomain": exclude_source_domain,
        }
        if contents:
            payload["contents"] = contents

        try:
            response = await self.client.post("/findSimilar", json=payload)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("results", []):
                highlights = []
                for h in item.get("highlights", []):
                    highlights.append(Highlight(text=h))

                result = SearchResult(
                    id=item.get("id", ""),
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    publishedDate=item.get("publishedDate"),
                    author=item.get("author"),
                    score=item.get("score", 0.0),
                    highlights=highlights,
                    text=item.get("text"),
                    source="exa",
                )
                results.append(result)

            return results

        except httpx.HTTPError as e:
            logger.error("exa_find_similar_failed", error=str(e))
            raise

    async def get_contents(
        self,
        ids: List[str],
        contents: Optional[Dict] = None,
    ) -> List[SearchResult]:
        """Get full contents for document IDs"""
        if not self.client:
            raise RuntimeError("Provider not initialized")

        payload = {"ids": ids}
        if contents:
            payload["contents"] = contents

        try:
            response = await self.client.post("/contents", json=payload)
            response.raise_for_status()
            data = response.json()

            results = []
            for item in data.get("results", []):
                highlights = []
                for h in item.get("highlights", []):
                    highlights.append(Highlight(text=h))

                result = SearchResult(
                    id=item.get("id", ""),
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    publishedDate=item.get("publishedDate"),
                    author=item.get("author"),
                    score=item.get("score", 0.0),
                    highlights=highlights,
                    text=item.get("text"),
                    summary=item.get("summary"),
                    source="exa",
                )
                results.append(result)

            return results

        except httpx.HTTPError as e:
            logger.error("exa_contents_failed", error=str(e))
            raise


async def search_exa(
    query: str,
    num_results: int = 10,
    **kwargs
) -> List[SearchResult]:
    """Convenience function for Exa search"""
    async with ExaProvider() as provider:
        return await provider.search(query, num_results, **kwargs)