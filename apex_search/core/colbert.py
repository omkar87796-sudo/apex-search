"""ColBERT Late-Interaction Retrieval with MaxSim"""
import asyncio
import time
from typing import List, Optional, Tuple, Dict, Any
from dataclasses import dataclass
import structlog

import torch
import numpy as np
from pylate import models, rank, indexes

from apex_search.config import get_settings
from apex_search.core.database import Chunk

logger = structlog.get_logger()


@dataclass
class ColBERTResult:
    chunk_id: int
    document_id: int
    score: float
    content: str


class ColBERTEngine:
    """ColBERT v2 late-interaction retrieval with MaxSim scoring"""

    def __init__(self):
        self.settings = get_settings()
        self._model = None
        self._index = None

    @property
    def model(self):
        if self._model is None:
            self._model = models.ColBERT(
                model_name_or_path=self.settings.embed_model,
                device=self.settings.device,
                trust_remote_code=True
            )
        return self._model

    async def encode_queries(self, queries: List[str], is_query: bool = True) -> List[np.ndarray]:
        """Encode queries into token-level embeddings"""
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self.model.encode(queries, is_query=is_query, batch_size=32, show_progress_bar=False)
        )
        return embeddings

    async def encode_documents(self, documents: List[str]) -> List[np.ndarray]:
        """Encode documents into token-level embeddings"""
        loop = asyncio.get_event_loop()
        embeddings = await loop.run_in_executor(
            None,
            lambda: self.model.encode(documents, is_query=False, batch_size=32, show_progress_bar=False)
        )
        return embeddings

    async def maxsim_score(
        self,
        query_embeddings: np.ndarray,  # [num_query_tokens, dim]
        doc_embeddings: np.ndarray     # [num_doc_tokens, dim]
    ) -> float:
        """Compute MaxSim score between query and document token embeddings"""
        # MaxSim: for each query token, find max similarity with any doc token
        # Then average over query tokens
        #
        # query_embeddings: [Q, D]
        # doc_embeddings: [K, D]
        # Output: scalar

        # Normalize
        query_norm = query_embeddings / (np.linalg.norm(query_embeddings, axis=1, keepdims=True) + 1e-8)
        doc_norm = doc_embeddings / (np.linalg.norm(doc_embeddings, axis=1, keepdims=True) + 1e-8)

        # Cosine similarity matrix: [Q, K]
        sim_matrix = query_norm @ doc_norm.T

        # Max over document tokens for each query token
        max_per_query = np.max(sim_matrix, axis=1)

        # Average over query tokens
        return float(np.mean(max_per_query))

    async def rerank_with_colbert(
        self,
        query: str,
        candidates: List[ColBERTResult],
        top_k: int = 10
    ) -> List[ColBERTResult]:
        """Rerank candidates using ColBERT MaxSim"""
        if not candidates:
            return candidates

        # Encode query
        query_emb = await self.encode_queries([query])
        query_tokens = query_emb[0]  # [Q, D]

        # Score each candidate
        scored = []
        for cand in candidates:
            # Get document token embeddings (from stored colbert_vectors)
            # This would need to fetch from database
            # For now, re-encode the content
            doc_emb = await self.encode_documents([cand.content])
            doc_tokens = doc_emb[0]  # [K, D]

            score = await self.maxsim_score(query_tokens, doc_tokens)
            scored.append((score, cand))

        # Sort by score
        scored.sort(key=lambda x: x[0], reverse=True)

        return [cand for _, cand in scored[:top_k]]


class FastColBERTIndex:
    """Fast PLAID-style index for ColBERT vectors"""

    def __init__(self, index_path: str):
        self.index_path = index_path
        self._index = None

    async def build(self, documents: List[str], doc_ids: List[int]):
        """Build index from documents"""
        # Use PyLate's FastPLAID index
        self._index = indexes.FastPLAID(
            index_path=self.index_path,
            model=self.settings.embed_model,
            device=self.settings.device
        )

        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: self._index.add(documents, doc_ids)
        )

    async def search(self, query: str, top_k: int = 10) -> List[Tuple[int, float]]:
        """Search index with query"""
        if self._index is None:
            return []

        loop = asyncio.get_event_loop()
        results = await loop.run_in_executor(
            None,
            lambda: self._index.search(query, top_k=top_k)
        )
        return results


async def colbert_rerank(
    query: str,
    texts: List[str],
    top_k: int = 10
) -> List[Tuple[int, float]]:
    """Simple ColBERT reranking using PyLate's rank.rerank"""
    from pylate import rank, models

    settings = get_settings()

    model = models.ColBERT(
        model_name_or_path=settings.embed_model,
        device=settings.device
    )

    # Encode
    query_emb = model.encode([query], is_query=True)
    doc_emb = model.encode(texts, is_query=False)

    # Rerank
    doc_ids = list(range(len(texts)))
    results = rank.rerank(
        documents_ids=[doc_ids],
        queries_embeddings=query_emb,
        documents_embeddings=doc_emb
    )

    # Return top_k
    return [(doc_ids[i], float(score)) for i, score in results[0][:top_k]]