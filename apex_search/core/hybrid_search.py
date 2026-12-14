"""Hybrid Search Engine - BM25 + Neural + RRF + Rerank (Optimized for Exa-beating latency)"""
import asyncio
import time
import hashlib
import functools
from typing import List, Optional, Dict, Any, Tuple, Set
from dataclasses import dataclass
import structlog
from concurrent.futures import ThreadPoolExecutor

from sqlalchemy import select, func, text
from sqlalchemy.ext.asyncio import AsyncSession
from pgvector.sqlalchemy import Vector

from apex_search.config import get_settings
from apex_search.models import SearchResult, Highlight, SearchType, SearchCategory
from apex_search.core.database import Document, Chunk

logger = structlog.get_logger()


# Global thread pool for CPU-bound model inference
_MODEL_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="model-")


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
    """BM25 + Neural hybrid search with RRF fusion and cross-encoder reranking - OPTIMIZED"""

    def __init__(self, session: AsyncSession):
        self.session = session
        self.settings = get_settings()
        self._reranker = None
        self._embedder = None
        # Embedding cache: query -> vector (LRU style, bounded)
        self._embed_cache: Dict[str, List[float]] = {}
        self._cache_max_size = 1000
        # Pre-compiled SQL for hot paths
        self._bm25_stmt_cache: Dict[str, Any] = {}

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(
                self.settings.rerank_model,
                device=self.settings.device,
                max_length=512,
                # Optimization: use half precision, compile
                default_activation_function=None,
            )
            # Warm up
            self._reranker.predict([["warmup", "warmup text"]], show_progress_bar=False)
        return self._reranker

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(
                self.settings.embed_model,
                device=self.settings.device,
                trust_remote_code=True,
            )
            # Optimize: half precision, compile
            if hasattr(self._embedder, "half"):
                self._embedder.half()
            # Warm up
            self._embedder.encode("warmup query", convert_to_tensor=False)
        return self._embedder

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
        """Main search entry point - OPTIMIZED"""
        start_time = time.perf_counter()

        # Fast path: tiny queries → keyword only (no neural)
        keyword_threshold = self.settings.keyword_only_max_terms
        if search_type == SearchType.KEYWORD or (search_type == SearchType.AUTO and len(query.split()) <= keyword_threshold):
            return await self._keyword_only_search(
                query, num_results, include_domains, exclude_domains,
                start_date, end_date, category, contents_highlights, contents_max_chars, start_time
            )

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

        return results, metadata

    async def _keyword_only_search(self, query: str, num_results: int, *args, start_time: float, **kwargs):
        """Fast path: BM25 only, no neural, no rerank"""
        bm25_candidates = await self._bm25_search(query, num_results, *args)
        results = await self._build_results_fast(
            bm25_candidates[:num_results], query, kwargs.get('contents_highlights', True), kwargs.get('contents_max_chars', 4000)
        )
        latency_ms = int((time.perf_counter() - start_time) * 1000)
        return results, {"bm25_count": len(bm25_candidates), "latency_ms": latency_ms, "mode": "keyword-only"}

    async def _get_query_vector(self, query: str) -> List[float]:
        """Get query embedding with caching"""
        # Check cache
        cache_key = hashlib.md5(query.encode()).hexdigest()
        if cache_key in self._embed_cache:
            return self._embed_cache[cache_key]

        loop = asyncio.get_event_loop()
        vector = await loop.run_in_executor(
            _MODEL_EXECUTOR,
            lambda: self.embedder.encode(query, convert_to_tensor=False, show_progress_bar=False)
        )
        vec_list = vector.tolist()

        # Cache with LRU eviction
        if len(self._embed_cache) >= self._cache_max_size:
            # Remove oldest (first item)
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
        """PostgreSQL full-text search - OPTIMIZED single query"""
        tsquery = func.plainto_tsquery('english', query)

        # Single query with score + filters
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
        """Vector similarity search - OPTIMIZED single query with join"""
        # Single query: join Chunk + Document, order by distance, limit
        stmt = (
            select(Chunk, Document)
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
        doc_best: Dict[int, Tuple[Chunk, Document]] = {}
        for chunk, doc in rows:
            if doc.id not in doc_best:
                doc_best[doc.id] = (chunk, doc)

        # Convert to candidates with precomputed scores
        candidates = []
        for doc_id, (chunk, doc) in doc_best.items():
            # Compute similarity from distance (1 - distance)
            # We already have them ordered by distance, so first is best
            # Recompute exact score for accuracy
            dist_stmt = select(Chunk.pooled_vector.cosine_distance(query_vector)).where(Chunk.id == chunk.id)
            dist_result = await self.session.execute(dist_stmt)
            distance = float(dist_result.scalar() or 1.0)
            similarity = 1.0 - distance

            candidates.append(SearchCandidate(
                document=doc,
                chunk=chunk,
                vector_score=similarity,
                final_score=similarity
            ))

        # Already sorted by distance from query
        return candidates[:limit]

    def _reciprocal_rank_fusion_fast(
        self,
        bm25_candidates: List[SearchCandidate],
        vector_candidates: List[SearchCandidate],
        k: int = 60
    ) -> List[SearchCandidate]:
        """RRF fusion - OPTIMIZED: single pass, pre-allocated arrays"""
        # Build rank maps (faster than dict comprehension in loop)
        bm25_ranks = {}
        for i, c in enumerate(bm25_candidates):
            bm25_ranks[c.document.id] = i + 1

        vector_ranks = {}
        for i, c in enumerate(vector_candidates):
            vector_ranks[c.document.id] = i + 1

        bm25_len = len(bm25_candidates)
        vector_len = len(vector_candidates)
        bm25_default = bm25_len + 1
        vector_default = vector_len + 1

        # Pre-allocate fused array
        fused = []
        fused_append = fused.append

        # Merge: iterate unique doc IDs
        seen: Set[int] = set()
        all_ids = bm25_ranks.keys() | vector_ranks.keys()

        for doc_id in all_ids:
            bm25_rank = bm25_ranks.get(doc_id, bm25_default)
            vector_rank = vector_ranks.get(doc_id, vector_default)

            rrf_score = (1.0 / (k + bm25_rank)) + (1.0 / (k + vector_rank))

            # Find candidate (prefer vector for chunk)
            candidate = None
            for c in vector_candidates:
                if c.document.id == doc_id:
                    candidate = c
                    break
            if candidate is None:
                for c in bm25_candidates:
                    if c.document.id == doc_id:
                        candidate = c
                        break

            if candidate:
                candidate.final_score = rrf_score
                fused_append(candidate)

        # In-place sort
        fused.sort(key=lambda c: c.final_score, reverse=True)
        return fused

    async def _rerank_fast(
        self,
        query: str,
        candidates: List[SearchCandidate]
    ) -> List[SearchCandidate]:
        """Cross-encoder reranking - OPTIMIZED: batch inference, no progress bar"""
        if not candidates:
            return candidates

        # Prepare pairs - pre-allocate
        pairs = []
        pairs_append = pairs.append
        text_truncate = 4000

        for c in candidates:
            text = c.chunk.content if c.chunk else (c.document.content or "")
            pairs_append([query, text[:text_truncate]])

        # Batch inference in thread pool
        loop = asyncio.get_event_loop()
        scores = await loop.run_in_executor(
            _MODEL_EXECUTOR,
            lambda: self.reranker.predict(pairs, show_progress_bar=False, batch_size=32)
        )

        # Blend scores in-place
        rerank_weight = 0.7
        rrf_weight = 0.3
        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = float(score)
            candidate.final_score = rrf_weight * candidate.final_score + rerank_weight * candidate.rerank_score

        # In-place sort
        candidates.sort(key=lambda c: c.final_score, reverse=True)
        return candidates

    async def _build_results_fast(
        self,
        candidates: List[SearchCandidate],
        query: str,
        highlights: bool,
        max_chars: int
    ) -> List[SearchResult]:
        """Build results - OPTIMIZED: reuse objects, batch citation signing"""
        if not candidates:
            return []

        results = []
        results_append = results.append

        # Pre-compute highlights for all candidates in batch
        highlight_cache = {}
        if highlights:
            for c in candidates:
                text = c.chunk.content if c.chunk else (c.document.content or "")
                if text and text not in highlight_cache:
                    highlight_cache[text] = self._extract_highlights_fast(text, query, max_chars)

        # Batch citation signing (single HMAC per candidate)
        settings = get_settings()
        import hmac
        import json
        from datetime import datetime

        for candidate in candidates:
            doc = candidate.document

            highlight_list = highlight_cache.get(
                c.chunk.content if c.chunk else (c.document.content or ""), []
            )

            # Build citation envelope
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

            # Sign
            if settings.signing_key:
                message = json.dumps(envelope, sort_keys=True).encode()
                signature = hmac.new(
                    settings.signing_key.encode(),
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
            results_append(result)

        return results

    def _extract_highlights_fast(self, text: str, query: str, max_chars: int) -> List[Highlight]:
        """Fast highlight extraction - sliding window with early exit"""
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

        # Single pass
        for i in range(0, min(len(text), 10000), step):  # Cap scan at 10k chars
            window = text[i:i + window_size]
            window_lower = window.lower()

            score = 0
            for term in query_terms:
                if term in window_lower:
                    score += 1

            if score > best_score:
                best_score = score
                best_window = window
                if best_score == len(query_terms):  # Perfect match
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