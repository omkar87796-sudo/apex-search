"""Apex Search Configuration - Pure Self-Hosted, Zero External Dependencies (Optimized)"""
from functools import lru_cache
from typing import Optional
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # App
    app_name: str = "Apex Search"
    app_version: str = "0.1.0"
    debug: bool = False
    log_level: str = "INFO"

    # Server
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1

    # Database (PostgreSQL + pgvector)
    database_url: str = Field(
        default="postgresql+asyncpg://apex:apex@localhost:5432/apex",
        validation_alias="APEX_DATABASE_URL"
    )
    database_pool_size: int = 20
    database_max_overflow: int = 40

    # Redis for cache/queue
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        validation_alias="APEX_REDIS_URL"
    )
    redis_max_connections: int = 100

    # Local Index (ONLY local - no external APIs)
    index_path: str = Field(
        default="/data/index",
        validation_alias="APEX_INDEX_PATH"
    )
    embed_model: str = Field(
        default="jinaai/jina-colbert-v2",
        validation_alias="APEX_EMBED_MODEL"
    )
    rerank_model: str = Field(
        default="cross-encoder/ms-marco-MiniLM-L6-v2",
        validation_alias="APEX_RERANK_MODEL"
    )
    clip_model: str = Field(
        default="openai/clip-vit-base-patch32",
        validation_alias="APEX_CLIP_MODEL"
    )
    device: str = "auto"  # auto, cpu, mps, cuda

    # ===== PERFORMANCE OPTIMIZATIONS =====
    # Model inference
    model_half_precision: bool = True  # Use FP16 for 2x speed, ~same accuracy
    model_compile: bool = False  # torch.compile (PyTorch 2.0+) - experimental
    model_batch_size: int = 32  # Reranker batch size
    model_num_workers: int = 4  # Thread pool workers for model inference

    # Embedding cache
    embed_cache_size: int = 2000  # LRU cache for query embeddings
    embed_cache_ttl: int = 3600  # TTL in seconds

    # Search Parameters
    hybrid_alpha: float = 0.5
    rrf_k: int = 60
    rerank_depth: int = 20  # Reduced from 30 for speed
    max_results: int = 100
    default_num_results: int = 10

    # Fast path thresholds
    keyword_only_max_terms: int = 2  # Queries with <=2 terms use keyword-only
    keyword_only_max_results: int = 10

    # Parallel execution
    parallel_bm25_vector: bool = True
    parallel_rerank: bool = True

    # Connection pooling
    db_stmt_cache_size: int = 100  # Prepared statement cache

    # Crawler (built-in, no external dependencies)
    crawler_enabled: bool = True
    crawler_max_depth: int = 3
    crawler_max_pages: int = 100
    crawler_delay_seconds: float = 1.0
    crawler_user_agent: str = "ApexSearch/0.1 (+https://github.com/yourorg/apex-search)"

    # Extraction
    extract_timeout: float = 30.0
    extract_js_enabled: bool = True
    extract_js_timeout: float = 60.0

    # Deep Research (local LLM via Ollama or local transformers)
    research_enabled: bool = True
    research_max_iterations: int = 5
    research_max_sources: int = 50
    research_llm_backend: str = "ollama"  # ollama, local, openai-compatible
    research_ollama_url: str = "http://localhost:11434"
    research_ollama_model: str = "llama3.2:3b"

    # Citations & Verification
    signing_key: str = Field(
        default="",
        validation_alias="APEX_SIGNING_KEY"
    )
    snapshot_enabled: bool = True

    # MCP
    mcp_enabled: bool = True
    mcp_transport: str = "stdio"

    # Rate Limiting
    rate_limit_enabled: bool = True
    rate_limit_requests_per_minute: int = 1000
    rate_limit_burst: int = 50

    # Caching
    cache_ttl_seconds: int = 3600
    semantic_cache_enabled: bool = True
    semantic_cache_threshold: float = 0.92


@lru_cache
def get_settings() -> Settings:
    return Settings()