"""Deep Research & Verification API Routes"""
import time
import uuid
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from apex_search.config import get_settings
from apex_search.models import (
    ResearchRequest, ResearchResponse,
    VerifyClaimRequest, VerifyClaimResponse,
    VerifyCitationRequest, VerifyCitationResponse,
    ImageSearchRequest, ImageSearchResponse, ImageSearchResult,
)
from apex_search.core.deep_research import DeepResearchEngine, deep_research
from apex_search.core.citation import CitationService
from apex_search.core.database import get_session

router = APIRouter(prefix="", tags=["research"])


@router.post("/research", response_model=ResearchResponse)
async def research(
    request: ResearchRequest,
    session: AsyncSession = Depends(get_session),
):
    """Deep research endpoint - Exa Deep + Tavily Research combined"""
    engine = DeepResearchEngine(session)
    return await engine.research(request)


@router.post("/verify/claim", response_model=VerifyClaimResponse)
async def verify_claim_endpoint(
    request: VerifyClaimRequest,
    session: AsyncSession = Depends(get_session),
):
    """Verify a claim against a source (Unsearch-compatible)"""
    service = CitationService(session)
    return await service.verify_claim(request.claim, str(request.sourceUrl))


@router.post("/verify/citation", response_model=VerifyCitationResponse)
async def verify_citation_endpoint(
    request: VerifyCitationRequest,
    session: AsyncSession = Depends(get_session),
):
    """Verify citation for content drift (Unsearch-compatible)"""
    service = CitationService(session)
    return await service.verify_citation(
        str(request.url),
        request.oldSnapshot,
        request.newSnapshot
    )


@router.post("/images/search", response_model=ImageSearchResponse)
async def image_search(
    request: ImageSearchRequest,
):
    """Multimodal image search (CLIP + Google Images)"""
    start_time = time.time()
    settings = get_settings()
    results: List[ImageSearchResult] = []

    if request.source == "local":
        # Local CLIP search from indexed images
        # This would query the pgvector index on Image.clip_vector
        pass
    elif request.source == "google" and settings.proxify_enabled:
        # Google Images via Proxify
        # Implementation would use Proxify gateway
        pass

    latency_ms = int((time.time() - start_time) * 1000)
    return ImageSearchResponse(results=results, latencyMs=latency_ms)