"""Extract, Crawl, Map API Routes - Tavily-compatible"""
import time
import uuid
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from apex_search.config import get_settings
from apex_search.models import (
    ExtractRequest, ExtractResponse, ExtractResult,
    CrawlRequest, CrawlResponse, CrawlResult,
    MapRequest, MapResponse,
    VerifyClaimRequest, VerifyClaimResponse,
    VerifyCitationRequest, VerifyCitationResponse,
)
from apex_search.core.citation import CitationService
from apex_search.core.database import get_session
from apex_search.providers.tavily import TavilyProvider
from apex_search.providers.searxng import SearXNGProvider

router = APIRouter(prefix="", tags=["extract"])


@router.post("/extract", response_model=ExtractResponse)
async def extract(
    request: ExtractRequest,
):
    """Tavily-compatible extract endpoint"""
    start_time = time.time()

    settings = get_settings()
    results: List[ExtractResult] = []

    # Try Tavily first if available
    if settings.tavily_enabled and settings.tavily_api_key:
        try:
            async with TavilyProvider() as provider:
                tavily_results = await provider.extract(
                    urls=[str(u) for u in request.urls],
                    query=request.query,
                    extract_depth=request.extractDepth,
                    chunks_per_source=request.chunksPerSource,
                    format=request.format,
                )
                results.extend(tavily_results)
        except Exception as e:
            # Fall through to other methods
            pass

    # For URLs not extracted by Tavily, try local extraction
    extracted_urls = {r.url for r in results}
    remaining_urls = [u for u in request.urls if u not in extracted_urls]

    if remaining_urls:
        # Use trafilatura/playwright for extraction
        local_results = await extract_local(remaining_urls, request)
        results.extend(local_results)

    latency_ms = int((time.time() - start_time) * 1000)

    return ExtractResponse(
        results=results,
        latencyMs=latency_ms
    )


async def extract_local(
    urls: List[str],
    request: ExtractRequest
) -> List[ExtractResult]:
    """Local content extraction using trafilatura and playwright"""
    import trafilatura
    from playwright.async_api import async_playwright

    results = []

    for url in urls:
        try:
            # Try static extraction first
            downloaded = trafilatura.fetch_url(url)
            if downloaded:
                extracted = trafilatura.extract(
                    downloaded,
                    include_comments=False,
                    include_tables=True,
                    output_format='markdown' if request.format == 'markdown' else 'text'
                )
                if extracted:
                    # Generate chunks if query provided
                    chunks = None
                    if request.query:
                        # Simple chunking by paragraphs
                        paragraphs = extracted.split('\n\n')
                        query_terms = request.query.lower().split()
                        scored = []
                        for p in paragraphs:
                            score = sum(1 for t in query_terms if t in p.lower())
                            if score > 0:
                                scored.append((score, p))
                        scored.sort(key=lambda x: x[0], reverse=True)
                        chunks = [p for _, p in scored[:request.chunksPerSource]]

                    results.append(ExtractResult(
                        url=url,
                        title=trafilatura.extract_metadata(downloaded).get('title') if downloaded else None,
                        rawContent=extracted,
                        markdown=extracted if request.format == 'markdown' else None,
                        chunks=chunks,
                        statusCode=200
                    ))
                    continue
        except Exception:
            pass

        # Try JS rendering with Playwright
        if request.format != 'text':  # Only for markdown
            try:
                async with async_playwright() as p:
                    browser = await p.chromium.launch(headless=True)
                    page = await browser.new_page()
                    await page.goto(url, wait_until='networkidle', timeout=30000)
                    content = await page.content()
                    await browser.close()

                    extracted = trafilatura.extract(
                        content,
                        include_comments=False,
                        include_tables=True,
                        output_format='markdown'
                    )
                    if extracted:
                        results.append(ExtractResult(
                            url=url,
                            title=await page.title(),
                            rawContent=extracted,
                            markdown=extracted,
                            statusCode=200
                        ))
                        continue
            except Exception:
                pass

        # Failed
        results.append(ExtractResult(
            url=url,
            rawContent="",
            statusCode=0,
            error="Extraction failed"
        ))

    return results


@router.post("/crawl", response_model=CrawlResponse)
async def crawl(
    request: CrawlRequest,
):
    """Tavily-compatible crawl endpoint"""
    start_time = time.time()

    settings = get_settings()

    # Try Tavily first
    if settings.tavily_enabled and settings.tavily_api_key:
        try:
            async with TavilyProvider() as provider:
                result = await provider.crawl(
                    url=str(request.url),
                    max_depth=request.maxDepth,
                    max_pages=request.maxPages,
                    instructions=request.instructions,
                    extract_depth=request.extractDepth,
                )
                # Convert Tavily response to our format
                return CrawlResponse(
                    results=[CrawlResult(**r) for r in result.get("results", [])],
                    totalPages=result.get("total_pages", 0),
                    latencyMs=int((time.time() - start_time) * 1000)
                )
        except Exception:
            pass

    # Local crawl implementation
    results = await crawl_local(request)
    latency_ms = int((time.time() - start_time) * 1000)

    return CrawlResponse(
        results=results,
        totalPages=len(results),
        latencyMs=latency_ms
    )


async def crawl_local(request: CrawlRequest) -> List[CrawlResult]:
    """Local recursive crawler"""
    from playwright.async_api import async_playwright
    import trafilatura
    from urllib.parse import urljoin, urlparse
    from collections import deque

    results = []
    visited = set()
    queue = deque([(str(request.url), 0, None)])  # (url, depth, parent_url)
    base_domain = urlparse(str(request.url)).netloc

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(
            user_agent="ApexSearch/0.1 (+https://github.com/yourorg/apex-search)"
        )

        while queue and len(results) < request.maxPages:
            current_url, depth, parent_url = queue.popleft()

            if current_url in visited or depth > request.maxDepth:
                continue

            visited.add(current_url)

            try:
                page = await context.new_page()
                await page.goto(current_url, wait_until='domcontentloaded', timeout=30000)
                html = await page.content()
                title = await page.title()

                # Extract content
                extracted = trafilatura.extract(
                    html,
                    include_comments=False,
                    include_tables=True,
                    output_format='markdown'
                )

                if extracted:
                    results.append(CrawlResult(
                        url=current_url,
                        title=title,
                        content=extracted,
                        markdown=extracted,
                        depth=depth,
                        parentUrl=parent_url
                    ))

                # Find links for next level
                if depth < request.maxDepth:
                    links = await page.eval_on_selector_all(
                        'a[href]',
                        'elements => elements.map(e => e.href)'
                    )
                    for link in links:
                        parsed = urlparse(link)
                        if parsed.netloc == base_domain or not parsed.netloc:
                            absolute = urljoin(current_url, link)
                            if absolute not in visited:
                                queue.append((absolute, depth + 1, current_url))

                await page.close()

            except Exception as e:
                # Skip failed pages
                continue

        await browser.close()

    return results


@router.post("/map", response_model=MapResponse)
async def map_site(
    request: MapRequest,
):
    """Tavily-compatible map endpoint"""
    start_time = time.time()

    settings = get_settings()

    # Try Tavily first
    if settings.tavily_enabled and settings.tavily_api_key:
        try:
            async with TavilyProvider() as provider:
                result = await provider.map(
                    url=str(request.url),
                    instructions=request.instructions,
                )
                return MapResponse(
                    urls=result.get("urls", []),
                    latencyMs=int((time.time() - start_time) * 1000)
                )
        except Exception:
            pass

    # Local map implementation
    urls = await map_local(request)
    latency_ms = int((time.time() - start_time) * 1000)

    return MapResponse(
        urls=urls,
        latencyMs=latency_ms
    )


async def map_local(request: MapRequest) -> List[str]:
    """Local site mapping"""
    from playwright.async_api import async_playwright
    from urllib.parse import urljoin, urlparse
    from collections import deque

    urls = []
    visited = set()
    queue = deque([str(request.url)])
    base_domain = urlparse(str(request.url)).netloc

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context()

        while queue and len(urls) < 1000:
            current_url = queue.popleft()

            if current_url in visited:
                continue

            visited.add(current_url)
            urls.append(current_url)

            try:
                page = await context.new_page()
                await page.goto(current_url, wait_until='domcontentloaded', timeout=15000)

                links = await page.eval_on_selector_all(
                    'a[href]',
                    'elements => elements.map(e => e.href)'
                )

                for link in links:
                    parsed = urlparse(link)
                    if parsed.netloc == base_domain or not parsed.netloc:
                        absolute = urljoin(current_url, link)
                        if absolute not in visited:
                            queue.append(absolute)

                await page.close()

            except Exception:
                continue

        await browser.close()

    return urls