"""Apex Search Configuration"""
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
    database_pool_size: int = 10
    database_max_overflow: int = 20

    # Redis
    redis_url: str = Field(
        default="redis://localhost:6379/0",
        validation_alias="APEX_REDIS_URL"
    )
    redis_max_connections: int = 50

    # Local Index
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

    # Search Parameters
    hybrid_alpha: float = 0.5  # BM25 vs vector weight
    rrf_k: int = 60
    rerank_depth: int = 30
    max_results: int = 100
    default_num_results: int = 10

    # SearXNG
    searxng_url: str = Field(
        default="http://localhost:8080",
        validation_alias="APEX_SEARXNG_URL"
    )
    searxng_timeout: float = 10.0
    searxng_enabled: bool = True

    # Tavily
    tavily_api_key: Optional[str] = Field(
        default=None,
        validation_alias="APEX_TAVILY_KEY"
    )
    tavily_enabled: bool = True
    tavily_free_tier: bool = True

    # Exa
    exa_api_key: Optional[str] = Field(
        default=None,
        validation_alias="APEX_EXA_KEY"
    )
    exa_enabled: bool = True

    # Jina AI
    jina_api_key: Optional[str] = Field(
        default=None,
        validation_alias="APEX_JINA_KEY"
    )
    jina_enabled: bool = True

    # Proxify (for Google)
    proxify_url: Optional[str] = Field(
        default=None,
        validation_alias="APEX_PROXIFY_URL"
    )
    proxify_enabled: bool = False

    # Fallback Cascade
    fallback_enabled: bool = True
    fallback_cooldown_seconds: int = 60
    fallback_max_retries: int = 2

    # Crawler
    crawler_enabled: bool = True
    crawler_max_depth: int = 3
    crawler_max_pages: int = 100
    crawler_delay_seconds: float = 1.0
    crawler_user_agent: str = "ApexSearch/0.1 (+https://github.com/yourorg/apex-search)"

    # Extraction
    extract_timeout: float = 30.0
    extract_js_enabled: bool = True
    extract_js_timeout: float = 60.0

    # Deep Research
    research_enabled: bool = True
    research_max_iterations: int = 5
    research_max_sources: int = 50
    research_mini_model: str = "gpt-4o-mini"
    research_pro_model: str = "gpt-4o"

    # Citations & Verification
    signing_key: str = Field(
        default="",
        validation_alias="APEX_SIGNING_KEY"
    )
    r2_bucket: Optional[str] = Field(
        default=None,
        validation_alias="APEX_R2_BUCKET"
    )
    r2_endpoint: Optional[str] = Field(
        default=None,
        validation_alias="APEX_R2_ENDPOINT"
    )
    r2_access_key: Optional[str] = Field(
        default=None,
        validation_alias="APEX_R2_ACCESS_KEY"
    )
    r2_secret_key: Optional[str] = Field(
        default=None,
        validation_alias="APEX_R2_SECRET_KEY"
    )
    snapshot_enabled: bool = True

    # MCP
    mcp_enabled: bool = True
    mcp_transport: str = "stdio"  # stdio, sse, streamable-http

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