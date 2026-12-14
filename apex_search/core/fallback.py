"""Pure Local Search - No External Dependencies"""
import asyncio
import time
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
import structlog

from apex_search.config import get_settings
from apex_search.models import SearchResult, SearchType
from apex_search.core.hybrid_search import HybridSearchEngine

logger = structlog.get_logger()


@dataclass
class LocalSearchStats:
    total_queries: int = 0
    total_latency_ms: int = 0
    avg_latency_ms: float = 0.0


class LocalSearchEngine:
    """
    Pure local search engine - zero external dependencies.
    
    Uses only:
    - Local PostgreSQL + pgvector index (BM25 + ColBERT + HNSW)
    - Built-in crawler for index growth
    - Local LLM (Ollama) for deep research
    - No API keys, no external services, no vendor lock-in
    """

    def __init__(self, session):
        self.settings = get_settings()
        self.engine = HybridSearchEngine(session)
        self.stats = LocalSearchStats()

    async def search(
        self,
        query: str,
        num_results: int = 10,
        search_type: SearchType = SearchType.AUTO,
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[str] = None,
        contents_highlights: bool = True,
        contents_max_chars: int = 4000,
    ) -> List[SearchResult]:
        """Execute pure local search"""
        start_time = time.time()

        # Use hybrid search engine (BM25 + vector + RRF + rerank)
        results, metadata = await self.engine.search(
            query=query,
            search_type=search_type,
            num_results=num_results,
            include_domains=include_domains,
            exclude_domains=exclude_domains,
            start_date=start_date,
            end_date=end_date,
            category=category,
            contents_highlights=contents_highlights,
            contents_max_chars=contents_max_chars,
        )

        # Update stats
        latency_ms = int((time.time() - start_time) * 1000)
        self.stats.total_queries += 1
        self.stats.total_latency_ms += latency_ms
        self.stats.avg_latency_ms = self.stats.total_latency_ms / self.stats.total_queries

        logger.info("local_search_complete",
            query=query[:50],
            results=len(results),
            latency_ms=latency_ms,
            **metadata
        )

        return results

    async def find_similar(
        self,
        url: str,
        num_results: int = 10,
    ) -> List[SearchResult]:
        """Find similar documents locally"""
        from apex_search.core.hybrid_search import search_similar
        return await search_similar(self.engine.session, url, num_results)

    def get_stats(self) -> Dict[str, Any]:
        return {
            "engine": "local",
            "total_queries": self.stats.total_queries,
            "avg_latency_ms": round(self.stats.avg_latency_ms, 2),
            "index_type": "postgresql+pgvector (BM25 + ColBERT HNSW)",
            "reranker": self.settings.rerank_model,
            "embedder": self.settings.embed_model,
        }


# Backwards compatibility
FallbackCascade = LocalSearchEngine
FallbackConfig = None
ProviderName = None
cascade_search = None