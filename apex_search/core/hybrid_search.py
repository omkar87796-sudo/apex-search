"""Hybrid Search Engine - BM25 + Neural + RRF + Rerank (MAX OPTIMIZED for Exa-matching latency)"""
import asyncio
import time
import hashlib
import json
import hmac
from typing import List, Optional, Dict, Any, Tuple, Set
from dataclasses import dataclass
import structlog
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from datetime import datetime

from sqlalchemy import select, func, text
from sqlalchemy.ext.asyncio import AsyncSession
from pgvector.sqlalchemy import Vector

from apex_search.config import get_settings
from apex_search.models import SearchResult, Highlight, SearchType, SearchCategory
from apex_search.core.database import Document, Chunk

logger = structlog.get_logger()

# Global thread pool for CPU-bound model inference
_MODEL_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="model-")


@dataclass
class SearchCandidate:
    document: Document
    chunk: Optional[Chunk]
    bm25_score: float = 0.0
    vector_score: float = 0.0
    rerank_score: float = 0.0
    final_score: float = 0.0
    highlights: List[Highlight] = None


class HybridSearchEngine:
    """BM25 + Neural hybrid search with RRF fusion and cross-encoder reranking - MAX OPTIMIZED"""

    def __init__(self, session: AsyncSession):
        self.session = session
        self.settings = get_settings()
        self._reranker = None
        self._embedder = None
        # Embedding cache: query -> vector (LRU style, bounded)
        self._embed_cache: Dict[str, List[float]] = {}
        self._cache_max_size = self.settings.embed_cache_size
        # Redis for semantic cache (full results)
        self._redis = None

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            import torch
            self._reranker = CrossEncoder(
                self.settings.rerank_model,
                device=self.settings.device,
                max_length=512,
                default_activation_function=None,
            )
            # Half precision
            if self.settings.model_half_precision and self.settings.device != "cpu":
                self._reranker.model.half()
            # torch.compile for PyTorch 2.0+
            if self.settings.model_compile and hasattr(torch, "compile"):
                self._reranker.model = torch.compile(self._reranker.model, mode="reduce-overhead")
            # Warm up
            self._reranker.predict([["warmup", "warmup text"]], show_progress_bar=False)
        return self._reranker

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            import torch
            self._embedder = SentenceTransformer(
                self.settings.embed_model,
                device=self.settings.device,
                trust_remote_code=True,
            )
            if self.settings.model_half_precision and self.settings.device != "cpu":
                self._embedder.half()
            if self.settings.model_compile and hasattr(torch, "compile"):
                self._embedder = torch.compile(self._embedder, mode="reduce-overhead")
            # Warm up
            self._embedder.encode("warmup query", convert_to_tensor=False, show_progress_bar=False)
        return self._embedder

    async def _get_redis(self):
        if self._redis is None:
            import redis.asyncio as redis
            self._redis = redis.from_url(
                self.settings.redis_url,
                max_connections=self.settings.redis_max_connections,
                decode_responses=True
            )
        return self._redis

    async def search(
        self,
        query: str,
        search_type: SearchType = SearchType.AUTO,
        num_results: int = 10,
        include_domains: Optional[List[str]] = None,
        exclude_domains: Optional[List[str]] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        category: Optional[SearchCategory] = None,
        contents_highlights: bool = True,
        contents_max_chars: int = 4000,
    ) -> Tuple[List[SearchResult], Dict[str, Any]]:
        """Main search entry point - MAX OPTIMIZED"""
        start_time = time.perf_counter()

        # Semantic cache check (full results)
        if self.settings.semantic_cache_enabled:
            cached = await self._semantic_cache_get(query, num_results)
            if cached:
                latency_ms = int((time.perf_counter() - start_time) * 1000)
                return cached, {"latency_ms": latency_ms, "cache_hit": True}

        # Fast path: tiny queries → keyword only (no neural)
        keyword_threshold = self.settings.keyword_only_max_terms
        if search_type == SearchType.KEYWORD or (search_type == SearchType.AUTO and len(query.split()) <= keyword_threshold):
            results, meta = await self._keyword_only_search(
                query, num_results, include_domains, exclude_domains,
                start_date, end_date, category, contents_highlights, contents_max_chars, start_time
            )
            if self.settings.semantic_cache_enabled:
                await self._semantic_cache_set(query, num_results, results, meta)
            return results, meta

        # Parallel: embedding + BM25 + Vector (all async)
        query_vector_task = asyncio.create_task(self._get_query_vector(query))
        bm25_task = asyncio.create_task(self._bm25_search(
            query, num_results * 3, include_domains, exclude_domains,
            start_date, end_date, category
        ))

        query_vector = await query_vector_task
        bm25_candidates = await bm25_task

        vector_candidates = await self._vector_search(
            query_vector, num_results * 3, include_domains, exclude_domains,
            start_date, end_date, category
        )

        # Fast RRF (no object creation)
        fused = self._reciprocal_rank_fusion_fast(
            bm25_candidates, vector_candidates, k=self.settings.rrf_k
        )

        # Rerank top-K only (bounded)
        reranked = await self._rerank_fast(query, fused[:self.settings.rerank_depth])

        # Build results
        results = await self._build_results_fast(
            reranked[:num_results], query, contents_highlights, contents_max_chars
        )

        latency_ms = int((time.perf_counter() - start_time) * 1000)

        metadata = {
            "bm25_count": len(bm25_candidates),
            "vector_count": len(vector_candidates),
            "fused_count": len(fused),
            "reranked_count": len(reranked),
            "latency_ms": latency_ms,
        }

        # Cache results
        if self.settings.semantic_cache_enabled:
            await self._semantic_cache_set(query, num_results, results, metadata)

        return results, metadata

    async def _semantic_cache_get(self, query: str, num_results: int) -> Optional[List[SearchResult]]:
        """Get cached results using semantic similarity"""
        try:
            redis = await self._get_redis()
            # Get query embedding for cache key
            query_vec = await self._get_query_vector(query)
            cache_key = f"search:cache:{hashlib.md5(str(query_vec).encode()).hexdigest()}:{num_results}"
            cached = await redis.get(cache_key)
            if cached:
                import json
                data = json.loads(cached)
                # Reconstruct SearchResult objects
                return [SearchResult(**r) for r in data]
        except Exception:
            pass
        return None

    async def _semantic_cache_set(self, query: str, num_results: int, results: List[SearchResult], metadata: Dict):
        """Cache results with semantic key"""
        try:
            redis = await self._get_redis()
            query_vec = await self._get_query_vector(query)
            cache_key = f"search:cache:{hashlib.md5(str(query_vec).encode()).hexdigest()}:{num_results}"
            import json
            data = [r.model_dump() for r in results]
            await redis.setex(cache_key, self.settings.cache_ttl_seconds, json.dumps(data))
        except Exception:
            pass

    async def _keyword_only_search(self, query: str, num_results: int, *args, start_time: float, **kwargs):
        """Fast path: BM25 only, no neural, no rerank"""
        bm25_candidates = await self._bm25_search(query, num_results, *args)
        results = await self._build_results_fast(
            bm25_candidates[:num_results], query, kwargs.get('contents_highlights', True), kwargs.get('contents_max_chars', 4000)
        )
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return results, {"bm25_count": len(bm25_candidates), "latency_ms": latency_ms, "mode": "keyword-only"}

    async def _get_query_vector(self, query: str) -> List[float]:
        """Get query embedding with LRU cache"""
        cache_key = hashlib.md5(query.encode()).hexdigest()
        if cache_key in self._embed_cache:
            return self._embed_cache[cache_key]

        loop = asyncio.get_event_loop()
        vector = await loop.run_in_executor(
            _MODEL_EXECUTOR,
            lambda: self.embedder.encode(query, convert_to_tensor=False, show_progress_bar=False)
        )
        vec_list = vector.tolist()

        # LRU eviction
        if len(self._embed_cache) >= self._cache_max_size:
            self._embed_cache.pop(next(iter(self._embed_cache)))
        self._embed_cache[cache_key] = vec_list

        return vec_list

    async def _bm25_search(
        self,
        query: str,
        limit: int,
        include_domains: Optional[List[str]],
        exclude_domains: Optional[List[str]],
        start_date: Optional[str],
        end_date: Optional[str],
        category: Optional[SearchCategory],
    ) -> List[SearchCandidate]:
        """PostgreSQL full-text search - SINGLE QUERY with score"""
        tsquery = func.plainto_tsquery('english', query)

        stmt = (
            select(Document, func.ts_rank_cd(Document.fts_english, tsquery).label('rank'))
            .where(Document.fts_english.op('@@')(tsquery))
        )

        if include_domains:
            stmt = stmt.where(Document.domain.in_(include_domains))
        if exclude_domains:
            stmt = stmt.where(~Document.domain.in_(exclude_domains))
        if start_date:
            stmt = stmt.where(Document.published_date >= start_date)
        if end_date:
            stmt = stmt.where(Document.published_date <= end_date)
        if category and category != SearchCategory.GENERAL:
            stmt = stmt.where(Document.category == category.value)

        stmt = stmt.order_by(func.ts_rank_cd(Document.fts_english, tsquery).desc()).limit(limit)

        result = await self.session.execute(stmt)
        rows = result.all()

        candidates = []
        for doc, rank in rows:
            candidates.append(SearchCandidate(
                document=doc,
                chunk=None,
                bm25_score=float(rank or 0),
                final_score=float(rank or 0)
            ))

        return candidates

    async def _vector_search(
        self,
        query_vector: List[float],
        limit: int,
        include_domains: Optional[List[str]],
        exclude_domains: Optional[List[str]],
        start_date: Optional[str],
        end_date: Optional[str],
        category: Optional[SearchCategory],
    ) -> List[SearchCandidate]:
        """Vector search - SINGLE QUERY with precomputed similarity"""
        # Use cosine similarity directly in SQL (1 - distance)
        stmt = (
            select(
                Chunk,
                Document,
                (1 - Chunk.pooled_vector.cosine_distance(query_vector)).label('similarity')
            )
            .join(Document, Chunk.document_id == Document.id)
            .where(Chunk.pooled_vector.is_not(None))
            .order_by(Chunk.pooled_vector.cosine_distance(query_vector))
            .limit(limit * 2)
        )

        if include_domains:
            stmt = stmt.where(Document.domain.in_(include_domains))
        if exclude_domains:
            stmt = stmt.where(~Document.domain.in_(exclude_domains))
        if start_date:
            stmt = stmt.where(Document.published_date >= start_date)
        if end_date:
            stmt = stmt.where(Document.published_date <= end_date)
        if category and category != SearchCategory.GENERAL:
            stmt = stmt.where(Document.category == category.value)

        result = await self.session.execute(stmt)
        rows = result.all()

        # Deduplicate by document (keep first = best score)
        doc_best: Dict[int, Tuple[Chunk, Document, float]] = {}
        for chunk, doc, similarity in rows:
            if doc.id not in doc_best:
                doc_best[doc.id] = (chunk, doc, float(similarity))

        candidates = []
        for doc_id, (chunk, doc, similarity) in doc_best.items():
            candidates.append(SearchCandidate(
                document=doc,
                chunk=chunk,
                vector_score=similarity,
                final_score=similarity
            ))

        return candidates[:limit]

    def _reciprocal_rank_fusion_fast(
        self,
        bm25_candidates: List[SearchCandidate],
        vector_candidates: List[SearchCandidate],
        k: int = 60
    ) -> List[SearchCandidate]:
        """RRF fusion - OPTIMIZED single pass"""
        bm25_ranks = {c.document.id: i + 1 for i, c in enumerate(bm25_candidates)}
        vector_ranks = {c.document.id: i + 1 for i, c in enumerate(vector_candidates)}

        bm25_default = len(bm25_candidates) + 1
        vector_default = len(vector_candidates) + 1

        fused = []
        all_ids = bm25_ranks.keys() | vector_ranks.keys()

        for doc_id in all_ids:
            bm25_rank = bm25_ranks.get(doc_id, bm25_default)
            vector_rank = vector_ranks.get(doc_id, vector_default)

            rrf_score = (1.0 / (k + bm25_rank)) + (1.0 / (k + vector_rank))

            # Find candidate (prefer vector for chunk)
            candidate = next((c for c in vector_candidates if c.document.id == doc_id), None)
            if candidate is None:
                candidate = next((c for c in bm25_candidates if c.document.id == doc_id), None)

            if candidate:
                candidate.final_score = rrf_score
                fused.append(candidate)

        fused.sort(key=lambda c: c.final_score, reverse=True)
        return fused

    async def _rerank_fast(
        self,
        query: str,
        candidates: List[SearchCandidate]
    ) -> List[SearchCandidate]:
        """Cross-encoder reranking - BATCHED, compiled model"""
        if not candidates:
            return candidates

        pairs = [
            [query, (c.chunk.content if c.chunk else (c.document.content or ""))[:4000]]
            for c in candidates
        ]

        loop = asyncio.get_event_loop()
        scores = await loop.run_in_executor(
            _MODEL_EXECUTOR,
            lambda: self.reranker.predict(pairs, show_progress_bar=False, batch_size=self.settings.model_batch_size)
        )

        rerank_weight = 0.7
        rrf_weight = 0.3
        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = float(score)
            candidate.final_score = rrf_weight * candidate.final_score + rerank_weight * candidate.rerank_score

        candidates.sort(key=lambda c: c.final_score, reverse=True)
        return candidates

    async def _build_results_fast(
        self,
        candidates: List[SearchCandidate],
        query: str,
        highlights: bool,
        max_chars: int
    ) -> List[SearchResult]:
        """Build results - batched highlights, batched citation signing"""
        if not candidates:
            return []

        results = []

        # Pre-compute highlights
        highlight_cache = {}
        if highlights:
            for c in candidates:
                text = c.chunk.content if c.chunk else (c.document.content or "")
                if text and text not in highlight_cache:
                    highlight_cache[text] = self._extract_highlights_fast(text, query, max_chars)

        # Batch citation signing
        for candidate in candidates:
            doc = candidate.document

            highlight_list = highlight_cache.get(
                c.chunk.content if c.chunk else (c.document.content or ""), []
            )

            envelope = {
                "v": 1,
                "url": doc.url,
                "fetchedAt": doc.crawled_at.isoformat() if doc.crawled_at else datetime.utcnow().isoformat(),
                "contentSha256": doc.content_hash or "",
                "contentType": "text/html",
                "snapshotKey": None,
                "engine": "apex-local",
                "agentRunId": None,
                "apiKeyId": None,
            }

            if self.settings.signing_key:
                message = json.dumps(envelope, sort_keys=True).encode()
                signature = hmac.new(
                    self.settings.signing_key.encode(),
                    message,
                    hashlib.sha256
                ).hexdigest()
                envelope["signatureHmacSha256"] = signature

            result = SearchResult(
                id=str(doc.id),
                title=doc.title or doc.url,
                url=doc.url,
                publishedDate=doc.published_date,
                author=doc.author,
                score=candidate.final_score,
                highlights=highlight_list,
                text=doc.content[:max_chars] if doc.content else None,
                citationEnvelope=envelope,
                source="local"
            )
            results.append(result)

        return results

    def _extract_highlights_fast(self, text: str, query: str, max_chars: int) -> List[Highlight]:
        """Fast highlight extraction - capped scan"""
        if not text:
            return []

        query_terms = query.lower().split()
        if not query_terms:
            return []

        text_lower = text.lower()
        window_size = min(max_chars, 500)
        step = window_size // 2

        best_score = 0
        best_window = ""

        for i in range(0, min(len(text), 10000), step):
            window = text[i:i + window_size]
            window_lower = window.lower()

            score = sum(1 for term in query_terms if term in window_lower)

            if score > best_score:
                best_score = score
                best_window = window
                if best_score == len(query_terms):
                    break

        if best_score > 0:
            return [Highlight(text=best_window[:max_chars], score=best_score / len(query_terms))]
        return []


async def search_similar(
    session: AsyncSession,
    url: str,
    num_results: int = 10
) -> List[SearchResult]:
    """Find similar documents to a given URL"""
    engine = HybridSearchEngine(session)

    stmt = select(Document).where(Document.url == url)
    result = await session.execute(stmt)
    doc = result.scalar_one_or_none()

    if not doc or not doc.content:
        return []

    return await engine.search(
        query=doc.content[:2000],
        num_results=num_results + 1,
    )[0]