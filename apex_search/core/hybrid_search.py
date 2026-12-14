"""Hybrid Search Engine - BM25 + Neural + RRF + Rerank"""
import asyncio
import time
import hashlib
from typing import List, Optional, Dict, Any, Tuple
from dataclasses import dataclass
import structlog

from sqlalchemy import select, func, text
from sqlalchemy.ext.asyncio import AsyncSession
from pgvector.sqlalchemy import Vector

from apex_search.config import get_settings
from apex_search.models import SearchResult, Highlight, SearchType, SearchCategory
from apex_search.core.database import Document, Chunk

logger = structlog.get_logger()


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
    """BM25 + Neural hybrid search with RRF fusion and cross-encoder reranking"""

    def __init__(self, session: AsyncSession):
        self.session = session
        self.settings = get_settings()
        self._reranker = None
        self._embedder = None

    @property
    def reranker(self):
        if self._reranker is None:
            from sentence_transformers import CrossEncoder
            self._reranker = CrossEncoder(
                self.settings.rerank_model,
                device=self.settings.device,
                max_length=512
            )
        return self._reranker

    @property
    def embedder(self):
        if self._embedder is None:
            from sentence_transformers import SentenceTransformer
            self._embedder = SentenceTransformer(
                self.settings.embed_model,
                device=self.settings.device,
                trust_remote_code=True
            )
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
        """Main search entry point"""
        start_time = time.time()

        # Generate query embedding
        query_vector = await self._get_query_vector(query)

        # BM25 search
        bm25_candidates = await self._bm25_search(
            query, num_results * 3, include_domains, exclude_domains,
            start_date, end_date, category
        )

        # Vector search
        vector_candidates = await self._vector_search(
            query_vector, num_results * 3, include_domains, exclude_domains,
            start_date, end_date, category
        )

        # Fuse with RRF
        fused = self._reciprocal_rank_fusion(bm25_candidates, vector_candidates)

        # Rerank top candidates
        reranked = await self._rerank(query, fused[:self.settings.rerank_depth])

        # Build final results
        results = await self._build_results(
            reranked[:num_results],
            query,
            contents_highlights,
            contents_max_chars
        )

        latency_ms = int((time.time() - start_time) * 1000)

        metadata = {
            "bm25_count": len(bm25_candidates),
            "vector_count": len(vector_candidates),
            "fused_count": len(fused),
            "reranked_count": len(reranked),
            "latency_ms": latency_ms,
        }

        return results, metadata

    async def _get_query_vector(self, query: str) -> List[float]:
        """Get query embedding for vector search"""
        loop = asyncio.get_event_loop()
        vector = await loop.run_in_executor(
            None, lambda: self.embedder.encode(query, convert_to_tensor=False)
        )
        return vector.tolist()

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
        """PostgreSQL full-text search (BM25 via ts_rank_cd)"""
        # Build query
        tsquery = func.plainto_tsquery('english', query)

        stmt = select(Document).where(
            Document.fts_english.op('@@')(tsquery)
        )

        # Apply filters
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

        stmt = stmt.order_by(
            func.ts_rank_cd(Document.fts_english, tsquery).desc()
        ).limit(limit)

        result = await self.session.execute(stmt)
        documents = result.scalars().all()

        candidates = []
        for rank, doc in enumerate(documents):
            # Calculate BM25 score
            score_stmt = select(
                func.ts_rank_cd(Document.fts_english, tsquery)
            ).where(Document.id == doc.id)
            score_result = await self.session.execute(score_stmt)
            bm25_score = float(score_result.scalar() or 0)

            candidates.append(SearchCandidate(
                document=doc,
                chunk=None,
                bm25_score=bm25_score,
                final_score=bm25_score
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
        """Vector similarity search using HNSW index on pooled vectors"""
        from pgvector.sqlalchemy import Vector

        # Build query with cosine similarity
        stmt = select(Chunk, Document).join(
            Document, Chunk.document_id == Document.id
        ).where(
            Chunk.pooled_vector.is_not(None)
        ).order_by(
            Chunk.pooled_vector.cosine_distance(query_vector)
        ).limit(limit * 2)  # Get more to deduplicate by document

        # Apply filters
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

        # Deduplicate by document, keep best chunk per document
        doc_best: Dict[int, Tuple[Chunk, Document, float]] = {}
        for chunk, doc in rows:
            if doc.id not in doc_best:
                # Calculate similarity score (1 - distance)
                dist_stmt = select(
                    Chunk.pooled_vector.cosine_distance(query_vector)
                ).where(Chunk.id == chunk.id)
                dist_result = await self.session.execute(dist_stmt)
                distance = float(dist_result.scalar() or 1.0)
                similarity = 1.0 - distance
                doc_best[doc.id] = (chunk, doc, similarity)

        candidates = []
        for chunk, doc, score in doc_best.values():
            candidates.append(SearchCandidate(
                document=doc,
                chunk=chunk,
                vector_score=score,
                final_score=score
            ))

        # Sort by score
        candidates.sort(key=lambda c: c.vector_score, reverse=True)
        return candidates[:limit]

    def _reciprocal_rank_fusion(
        self,
        bm25_candidates: List[SearchCandidate],
        vector_candidates: List[SearchCandidate],
        k: int = 60
    ) -> List[SearchCandidate]:
        """Reciprocal Rank Fusion to combine BM25 and vector results"""
        # Create rank maps
        bm25_ranks = {c.document.id: i + 1 for i, c in enumerate(bm25_candidates)}
        vector_ranks = {c.document.id: i + 1 for i, c in enumerate(vector_candidates)}

        # All unique documents
        all_doc_ids = set(bm25_ranks.keys()) | set(vector_ranks.keys())

        fused = []
        for doc_id in all_doc_ids:
            bm25_rank = bm25_ranks.get(doc_id, len(bm25_candidates) + 1)
            vector_rank = vector_ranks.get(doc_id, len(vector_candidates) + 1)

            # RRF score
            rrf_score = (1.0 / (k + bm25_rank)) + (1.0 / (k + vector_rank))

            # Find the candidate with chunk (prefer vector candidate)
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
                fused.append(candidate)

        fused.sort(key=lambda c: c.final_score, reverse=True)
        return fused

    async def _rerank(
        self,
        query: str,
        candidates: List[SearchCandidate]
    ) -> List[SearchCandidate]:
        """Cross-encoder reranking"""
        if not candidates:
            return candidates

        # Prepare pairs for reranker
        pairs = []
        for c in candidates:
            # Use chunk content if available, else document content
            text = c.chunk.content if c.chunk else c.document.content
            if text:
                # Truncate to model max length
                text = text[:4000]
                pairs.append([query, text])
            else:
                pairs.append([query, ""])

        # Run reranker
        loop = asyncio.get_event_loop()
        scores = await loop.run_in_executor(
            None, lambda: self.reranker.predict(pairs, show_progress_bar=False)
        )

        # Update scores
        for candidate, score in zip(candidates, scores):
            candidate.rerank_score = float(score)
            # Blend RRF and rerank scores
            candidate.final_score = 0.3 * candidate.final_score + 0.7 * candidate.rerank_score

        candidates.sort(key=lambda c: c.final_score, reverse=True)
        return candidates

    async def _build_results(
        self,
        candidates: List[SearchCandidate],
        query: str,
        highlights: bool,
        max_chars: int
    ) -> List[SearchResult]:
        """Build final SearchResult objects with highlights"""
        results = []
        for rank, candidate in enumerate(candidates):
            doc = candidate.document

            # Generate highlights
            highlight_list = []
            if highlights and candidate.chunk:
                highlight_list = self._extract_highlights(
                    candidate.chunk.content, query, max_chars
                )
            elif highlights and doc.content:
                highlight_list = self._extract_highlights(
                    doc.content, query, max_chars
                )

            # Build citation envelope
            citation = self._build_citation_envelope(doc, candidate)

            result = SearchResult(
                id=str(doc.id),
                title=doc.title or doc.url,
                url=doc.url,
                publishedDate=doc.published_date,
                author=doc.author,
                score=candidate.final_score,
                highlights=highlight_list,
                text=doc.content[:max_chars] if doc.content else None,
                citationEnvelope=citation,
                source="local"
            )
            results.append(result)

        return results

    def _extract_highlights(
        self,
        text: str,
        query: str,
        max_chars: int
    ) -> List[Highlight]:
        """Extract relevant passages around query terms"""
        if not text:
            return []

        # Simple sliding window approach
        query_terms = query.lower().split()
        text_lower = text.lower()

        best_windows = []
        window_size = max_chars // 2
        step = window_size // 2

        for i in range(0, len(text), step):
            window = text[i:i + window_size]
            window_lower = window.lower()

            # Score window by query term matches
            score = sum(1 for term in query_terms if term in window_lower)
            if score > 0:
                best_windows.append((score, window))

        # Sort by score, take top 3
        best_windows.sort(key=lambda x: x[0], reverse=True)

        highlights = []
        for score, window in best_windows[:3]:
            highlights.append(Highlight(
                text=window[:max_chars],
                score=score / len(query_terms) if query_terms else 0
            ))

        return highlights

    def _build_citation_envelope(
        self,
        doc: Document,
        candidate: SearchCandidate
    ) -> Dict[str, Any]:
        """Build signed citation envelope"""
        import hmac
        import json
        from datetime import datetime

        settings = get_settings()

        envelope = {
            "v": 1,
            "url": doc.url,
            "fetchedAt": doc.crawled_at.isoformat() if doc.crawled_at else datetime.utcnow().isoformat(),
            "contentSha256": doc.content_hash or "",
            "contentType": "text/html",
            "snapshotKey": None,  # Would be R2 key in production
            "engine": "apex-local",
            "agentRunId": None,
            "apiKeyId": None,
        }

        # Sign with HMAC
        if settings.signing_key:
            message = json.dumps(envelope, sort_keys=True).encode()
            signature = hmac.new(
                settings.signing_key.encode(),
                message,
                hashlib.sha256
            ).hexdigest()
            envelope["signatureHmacSha256"] = signature

        return envelope


async def search_similar(
    session: AsyncSession,
    url: str,
    num_results: int = 10
) -> List[SearchResult]:
    """Find similar documents to a given URL"""
    engine = HybridSearchEngine(session)

    # Get the document
    stmt = select(Document).where(Document.url == url)
    result = await session.execute(stmt)
    doc = result.scalar_one_or_none()

    if not doc or not doc.content:
        return []

    # Use document content as query
    return await engine.search(
        query=doc.content[:2000],
        num_results=num_results + 1,  # +1 to exclude source
    )[0]