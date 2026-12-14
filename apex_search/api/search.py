"""Search API Routes - Exa-compatible"""
import time
import uuid
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.ext.asyncio import AsyncSession

from apex_search.config import get_settings
from apex_search.models import (
    SearchRequest, SearchResponse, FindSimilarRequest,
    SearchType, SearchCategory, HealthResponse
)
from apex_search.core.hybrid_search import HybridSearchEngine, search_similar
from apex_search.core.fallback import FallbackCascade
from apex_search.core.citation import CitationService
from apex_search.core.database import get_session

router = APIRouter(prefix="", tags=["search"])


def get_engine(session: AsyncSession = Depends(get_session)) -> HybridSearchEngine:
    return HybridSearchEngine(session)


def get_cascade() -> FallbackCascade:
    return FallbackCascade()


@router.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    http_request: Request,
    engine: HybridSearchEngine = Depends(get_engine),
    cascade: FallbackCascade = Depends(get_cascade),
):
    """Exa-compatible search endpoint"""
    start_time = time.time()
    request_id = str(uuid.uuid4())

    settings = get_settings()

    # Determine search type
    search_type = request.type
    if search_type == SearchType.AUTO:
        # Auto-select based on query complexity
        if len(request.query) > 200 or any(w in request.query.lower() for w in ["compare", "analyze", "deep", "comprehensive"]):
            search_type = SearchType.DEEP
        else:
            search_type = SearchType.HYBRID

    # Execute search
    if search_type in [SearchType.DEEP, SearchType.DEEP_LITE, SearchType.DEEP_REASONING]:
        # Deep research mode
        from apex_search.core.deep_research import DeepResearchEngine
        deep_engine = DeepResearchEngine(session=engine.session)
        from apex_search.models import ResearchRequest
        research_request = ResearchRequest(
            query=request.query,
            model="pro" if search_type == SearchType.DEEP_REASONING else "mini",
            outputSchema=request.outputSchema,
            maxSources=request.numResults * 2,
        )
        research_result = await deep_engine.research(research_request)

        results = research_result.sources
        output = research_result.output
        grounding = research_result.grounding
        resolved_type = search_type.value
    else:
        # Standard search: local + fallback
        local_results, metadata = await engine.search(
            query=request.query,
            search_type=search_type,
            num_results=request.numResults,
            include_domains=request.includeDomains,
            exclude_domains=request.excludeDomains,
            start_date=request.startPublishedDate,
            end_date=request.endPublishedDate,
            category=request.category,
            contents_highlights=request.contents.highlights,
            contents_max_chars=request.contents.maxCharacters or 4000,
        )

        # If not enough results, use fallback cascade
        if len(local_results) < request.numResults and settings.fallback_enabled:
            fallback_results = await cascade.search(
                query=request.query,
                num_results=request.numResults - len(local_results),
                search_type=search_type,
            )
            local_results.extend(fallback_results)

        results = local_results[:request.numResults]
        output = None
        grounding = None
        resolved_type = search_type.value

    latency_ms = int((time.time() - start_time) * 1000)

    return SearchResponse(
        requestId=request_id,
        resolvedSearchType=resolved_type,
        results=results,
        output=output,
        grounding=grounding,
        latencyMs=latency_ms,
        provider="apex"
    )


@router.post("/findSimilar", response_model=SearchResponse)
async def find_similar(
    request: FindSimilarRequest,
    engine: HybridSearchEngine = Depends(get_engine),
):
    """Exa-compatible findSimilar endpoint"""
    start_time = time.time()
    request_id = str(uuid.uuid4())

    results = await search_similar(
        session=engine.session,
        url=str(request.url),
        num_results=request.numResults
    )

    # Add highlights if requested
    if request.contents.highlights:
        for result in results:
            if not result.highlights and result.text:
                result.highlights = [{"text": result.text[:500], "score": 1.0}]

    latency_ms = int((time.time() - start_time) * 1000)

    return SearchResponse(
        requestId=request_id,
        resolvedSearchType="findSimilar",
        results=results[:request.numResults],
        latencyMs=latency_ms,
        provider="apex"
    )


@router.get("/health", response_model=HealthResponse)
async def health():
    """Health check endpoint"""
    settings = get_settings()
    return HealthResponse(
        status="healthy",
        version=settings.app_version,
        providers={
            "local": "enabled",
            "searxng": "enabled" if settings.searxng_enabled else "disabled",
            "tavily": "enabled" if settings.tavily_enabled else "disabled",
            "exa": "enabled" if settings.exa_enabled else "disabled",
        }
    )