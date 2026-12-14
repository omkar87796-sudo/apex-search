"""Database Models for Apex Search"""
from datetime import datetime
from typing import Optional, List
from sqlalchemy import (
    Column, Integer, String, Text, DateTime, Float, Index, ForeignKey,
    LargeBinary, ARRAY, JSON
)
from sqlalchemy.dialects.postgresql import VECTOR, TSVECTOR
from sqlalchemy.orm import DeclarativeBase, relationship, Mapped, mapped_column
import pgvector.sqlalchemy


class Base(DeclarativeBase):
    pass


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, autoincrement=True)
    url = Column(String(2048), unique=True, nullable=False, index=True)
    title = Column(String(1024))
    content = Column(Text)
    content_hash = Column(String(64), index=True)  # SHA256
    language = Column(String(10), default="en")
    published_date = Column(DateTime, index=True)
    crawled_at = Column(DateTime, default=datetime.utcnow, index=True)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    author = Column(String(256))
    domain = Column(String(256), index=True)
    category = Column(String(64), index=True)
    metadata = Column(JSON, default={})

    # Full-text search vectors
    fts_english = Column(TSVECTOR)
    fts_simple = Column(TSVECTOR)

    # Relationships
    chunks: Mapped[List["Chunk"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    images: Mapped[List["Image"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )
    snapshots: Mapped[List["Snapshot"]] = relationship(
        back_populates="document", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_documents_fts_english", "fts_english", postgresql_using="gin"),
        Index("ix_documents_fts_simple", "fts_simple", postgresql_using="gin"),
        Index("ix_documents_domain_crawled", "domain", "crawled_at"),
    )


class Chunk(Base):
    __tablename__ = "chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    token_count = Column(Integer)

    # ColBERT late-interaction vectors (multi-vector)
    # Stored as array of vectors (one per token)
    colbert_vectors = Column(ARRAY(VECTOR(128)))  # 128-dim per token

    # Single pooled vector for fast ANN search
    pooled_vector = Column(VECTOR(768))

    # BM25-related
    bm25_vector = Column(Text)  # Serialized BM25 term weights

    created_at = Column(DateTime, default=datetime.utcnow)

    document: Mapped["Document"] = relationship(back_populates="chunks")

    __table_args__ = (
        Index("ix_chunks_document_idx", "document_id", "chunk_index"),
        Index("ix_chunks_pooled_vector", "pooled_vector", postgresql_using="hnsw"),
    )


class Image(Base):
    __tablename__ = "images"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    url = Column(String(2048), nullable=False)
    thumbnail_url = Column(String(2048))
    title = Column(String(1024))
    alt_text = Column(Text)
    width = Column(Integer)
    height = Column(Integer)
    clip_vector = Column(VECTOR(512))  # CLIP embedding
    source_page_url = Column(String(2048))
    crawled_at = Column(DateTime, default=datetime.utcnow)

    document: Mapped["Document"] = relationship(back_populates="images")

    __table_args__ = (
        Index("ix_images_clip_vector", "clip_vector", postgresql_using="hnsw"),
    )


class Snapshot(Base):
    __tablename__ = "snapshots"

    id = Column(Integer, primary_key=True, autoincrement=True)
    document_id = Column(Integer, ForeignKey("documents.id", ondelete="CASCADE"), nullable=False, index=True)
    content_sha256 = Column(String(64), nullable=False, index=True)
    content_type = Column(String(128))
    r2_key = Column(String(512))  # Path in R2/local storage
    size_bytes = Column(Integer)
    fetched_at = Column(DateTime, default=datetime.utcnow, index=True)
    engine = Column(String(64))  # Which provider fetched this
    signature = Column(String(128))  # HMAC signature


class ApiKey(Base):
    __tablename__ = "api_keys"

    id = Column(Integer, primary_key=True, autoincrement=True)
    key_hash = Column(String(64), unique=True, nullable=False, index=True)  # SHA256 of key
    name = Column(String(256))
    owner = Column(String(256))
    created_at = Column(DateTime, default=datetime.utcnow)
    expires_at = Column(DateTime, nullable=True)
    rate_limit_rpm: int = 1000
    is_active = Column(Integer, default=1)
    metadata = Column(JSON, default={})


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    api_key_id = Column(Integer, ForeignKey("api_keys.id"), nullable=True, index=True)
    endpoint = Column(String(128), index=True)
    query = Column(Text)
    parameters = Column(JSON)
    results_count = Column(Integer)
    latency_ms = Column(Integer)
    status = Column(String(32))  # success, error, rate_limited
    error_message = Column(Text, nullable=True)
    request_id = Column(String(64), index=True)
    created_at = Column(DateTime, default=datetime.utcnow, index=True)

    __table_args__ = (
        Index("ix_audit_created_key", "created_at", "api_key_id"),
    )


class IngestJob(Base):
    __tablename__ = "ingest_jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    source = Column(String(128))  # fineweb, commoncrawl, custom, recrawl
    status = Column(String(32), default="pending")  # pending, running, done, failed
    total_pages = Column(Integer, default=0)
    processed_pages = Column(Integer, default=0)
    failed_pages = Column(Integer, default=0)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    error_message = Column(Text, nullable=True)
    config = Column(JSON, default={})


class CrawlJob(Base):
    __tablename__ = "crawl_jobs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    url = Column(String(2048), nullable=False)
    max_depth = Column(Integer, default=3)
    max_pages = Column(Integer, default=100)
    instructions = Column(Text, nullable=True)
    status = Column(String(32), default="pending")
    pages_crawled = Column(Integer, default=0)
    pages_failed = Column(Integer, default=0)
    started_at = Column(DateTime, nullable=True)
    completed_at = Column(DateTime, nullable=True)
    error_message = Column(Text, nullable=True)