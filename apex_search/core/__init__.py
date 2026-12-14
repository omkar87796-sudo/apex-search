"""Core Package"""
from .database import Base, Document, Chunk, Image, Snapshot, ApiKey, AuditLog, IngestJob, CrawlJob
from .hybrid_search import HybridSearchEngine, search_similar
from .colbert import ColBERTEngine, FastColBERTIndex, colbert_rerank
from .fallback import FallbackCascade, FallbackConfig, ProviderName
from .citation import CitationService, CitationData, create_citation_envelope
from .deep_research import DeepResearchEngine, deep_research
from .db import init_db, close_db, get_session, session_context

__all__ = [
    "Base",
    "Document",
    "Chunk",
    "Image",
    "Snapshot",
    "ApiKey",
    "AuditLog",
    "IngestJob",
    "CrawlJob",
    "HybridSearchEngine",
    "search_similar",
    "ColBERTEngine",
    "FastColBERTIndex",
    "colbert_rerank",
    "FallbackCascade",
    "FallbackConfig",
    "ProviderName",
    "CitationService",
    "CitationData",
    "create_citation_envelope",
    "DeepResearchEngine",
    "deep_research",
    "init_db",
    "close_db",
    "get_session",
    "session_context",
]