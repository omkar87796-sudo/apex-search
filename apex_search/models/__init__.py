"""Apex Search Pydantic Models"""
from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field, HttpUrl
from datetime import datetime
from enum import Enum


class SearchType(str, Enum):
    AUTO = "auto"
    FAST = "fast"
    INSTANT = "instant"
    DEEP_LITE = "deep-lite"
    DEEP = "deep"
    DEEP_REASONING = "deep-reasoning"
    KEYWORD = "keyword"
    NEURAL = "neural"
    HYBRID = "hybrid"


class SearchCategory(str, Enum):
    NEWS = "news"
    COMPANY = "company"
    RESEARCH = "research"
    GITHUB = "github"
    ACADEMIC = "academic"
    GENERAL = "general"


class ContentsRequest(BaseModel):
    highlights: bool = False
    maxCharacters: Optional[int] = 4000
    text: bool = False
    summary: bool = False
    maxAgeHours: Optional[int] = None


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    type: SearchType = SearchType.AUTO
    numResults: int = Field(default=10, ge=1, le=100)
    contents: ContentsRequest = Field(default_factory=ContentsRequest)
    includeDomains: Optional[List[str]] = None
    excludeDomains: Optional[List[str]] = None
    startPublishedDate: Optional[str] = None  # YYYY-MM-DD
    endPublishedDate: Optional[str] = None
    category: Optional[SearchCategory] = None
    outputSchema: Optional[Dict[str, Any]] = None
    systemPrompt: Optional[str] = None
    userLocation: Optional[str] = None


class FindSimilarRequest(BaseModel):
    url: HttpUrl
    numResults: int = Field(default=10, ge=1, le=50)
    contents: ContentsRequest = Field(default_factory=ContentsRequest)
    excludeSourceDomain: bool = False


class ExtractRequest(BaseModel):
    urls: List[HttpUrl] = Field(..., min_length=1, max_length=20)
    query: Optional[str] = None
    extractDepth: Literal["basic", "advanced"] = "basic"
    chunksPerSource: int = Field(default=3, ge=1, le=5)
    format: Literal["markdown", "text"] = "markdown"
    timeout: Optional[float] = None


class CrawlRequest(BaseModel):
    url: HttpUrl
    maxDepth: int = Field(default=3, ge=1, le=10)
    maxPages: int = Field(default=100, ge=1, le=1000)
    instructions: Optional[str] = None
    extractDepth: Literal["basic", "advanced"] = "basic"
    allowedDomains: Optional[List[str]] = None


class MapRequest(BaseModel):
    url: HttpUrl
    instructions: Optional[str] = None


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    model: Literal["mini", "pro"] = "pro"
    outputSchema: Optional[Dict[str, Any]] = None
    maxSources: int = Field(default=50, ge=1, le=200)
    maxIterations: int = Field(default=5, ge=1, le=10)
    systemPrompt: Optional[str] = None


class VerifyClaimRequest(BaseModel):
    claim: str = Field(..., min_length=1, max_length=2000)
    sourceUrl: HttpUrl


class VerifyCitationRequest(BaseModel):
    url: HttpUrl
    oldSnapshot: Optional[str] = None  # SHA256
    newSnapshot: Optional[str] = None


class Highlight(BaseModel):
    text: str
    score: Optional[float] = None


class SearchResult(BaseModel):
    id: str
    title: str
    url: HttpUrl
    publishedDate: Optional[datetime] = None
    author: Optional[str] = None
    score: float = 0.0
    highlights: List[Highlight] = []
    text: Optional[str] = None
    summary: Optional[str] = None
    image: Optional[str] = None
    entities: Optional[List[Dict[str, Any]]] = None
    citationEnvelope: Optional[Dict[str, Any]] = None  # Signed citation
    source: str = "local"  # local, searxng, tavily, exa, jina, google


class SearchResponse(BaseModel):
    requestId: str
    resolvedSearchType: Optional[str] = None
    results: List[SearchResult] = []
    output: Optional[Dict[str, Any]] = None  # For outputSchema
    grounding: Optional[Dict[str, Any]] = None  # For deep research
    latencyMs: int = 0
    provider: str = "apex"


class ExtractResult(BaseModel):
    url: HttpUrl
    title: Optional[str] = None
    rawContent: str
    markdown: Optional[str] = None
    chunks: Optional[List[str]] = None
    images: Optional[List[str]] = None
    favicon: Optional[str] = None
    statusCode: int = 200
    error: Optional[str] = None
    citationEnvelope: Optional[Dict[str, Any]] = None


class ExtractResponse(BaseModel):
    results: List[ExtractResult] = []
    latencyMs: int = 0


class CrawlResult(BaseModel):
    url: HttpUrl
    title: Optional[str] = None
    content: str
    markdown: Optional[str] = None
    depth: int = 0
    parentUrl: Optional[str] = None
    citationEnvelope: Optional[Dict[str, Any]] = None


class CrawlResponse(BaseModel):
    results: List[CrawlResult] = []
    totalPages: int = 0
    latencyMs: int = 0


class MapResponse(BaseModel):
    urls: List[str] = []
    latencyMs: int = 0


class ResearchResponse(BaseModel):
    query: str
    output: Dict[str, Any]
    grounding: Dict[str, Any]
    sources: List[SearchResult] = []
    iterations: int = 0
    totalSourcesChecked: int = 0
    latencyMs: int = 0


class VerifyClaimResponse(BaseModel):
    claim: str
    sourceUrl: HttpUrl
    supported: bool
    confidence: float = 0.0
    evidenceSpans: List[Dict[str, Any]] = []
    citationEnvelope: Optional[Dict[str, Any]] = None


class VerifyCitationResponse(BaseModel):
    url: HttpUrl
    changed: bool
    diff: Optional[List[Dict[str, Any]]] = None
    oldSnapshot: Optional[str] = None
    newSnapshot: Optional[str] = None


class HealthResponse(BaseModel):
    status: str = "healthy"
    version: str
    indexSize: Optional[int] = None
    providers: Dict[str, str] = {}
    latencyMs: int = 0


class CitationEnvelope(BaseModel):
    """Signed citation envelope (WACZ-aligned)"""
    v: int = 1
    url: str
    fetchedAt: datetime
    contentSha256: str
    contentType: str
    snapshotKey: Optional[str] = None
    engine: str
    agentRunId: Optional[str] = None
    apiKeyId: Optional[str] = None
    signatureHmacSha256: str


class ImageSearchRequest(BaseModel):
    query: Optional[str] = None
    imageUrl: Optional[HttpUrl] = None
    imageBase64: Optional[str] = None
    numResults: int = Field(default=10, ge=1, le=50)
    source: Literal["local", "google"] = "local"


class ImageSearchResult(BaseModel):
    url: HttpUrl
    thumbnailUrl: Optional[HttpUrl] = None
    title: Optional[str] = None
    sourceUrl: Optional[str] = None
    width: Optional[int] = None
    height: Optional[int] = None
    score: float = 0.0


class ImageSearchResponse(BaseModel):
    results: List[ImageSearchResult] = []
    latencyMs: int = 0