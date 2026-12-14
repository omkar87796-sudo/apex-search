"""MCP Server Implementation"""
import json
import asyncio
from typing import List, Dict, Any, Optional
from mcp import types
from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.server.sse import sse_server
from mcp.server.streamable_http import streamable_http_server

from apex_search.config import get_settings
from apex_search.models import (
    SearchRequest, SearchType, ContentsRequest,
    ExtractRequest, CrawlRequest, MapRequest,
    ResearchRequest, VerifyClaimRequest
)
from apex_search.api.search import search, find_similar
from apex_search.api.extract import extract, crawl, map_site
from apex_search.api.research import research, verify_claim_endpoint

settings = get_settings()

# Create MCP server
app = Server("apex-search")


@app.list_tools()
async def list_tools() -> List[types.Tool]:
    return [
        types.Tool(
            name="web_search",
            description="Search the web for current, relevant sources. Supports neural, keyword, hybrid, and deep research modes.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query in natural language"},
                    "num_results": {"type": "integer", "default": 10, "minimum": 1, "maximum": 100},
                    "search_type": {
                        "type": "string",
                        "enum": ["auto", "fast", "instant", "deep-lite", "deep", "deep-reasoning", "keyword", "neural", "hybrid"],
                        "default": "auto"
                    },
                    "include_domains": {"type": "array", "items": {"type": "string"}},
                    "exclude_domains": {"type": "array", "items": {"type": "string"}},
                    "highlights": {"type": "boolean", "default": True},
                    "max_characters": {"type": "integer", "default": 4000},
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="find_similar",
            description="Find pages similar to a given URL",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "format": "uri"},
                    "num_results": {"type": "integer", "default": 10},
                    "highlights": {"type": "boolean", "default": True}
                },
                "required": ["url"]
            }
        ),
        types.Tool(
            name="extract",
            description="Extract clean content from one or more URLs. Handles JavaScript-rendered pages.",
            inputSchema={
                "type": "object",
                "properties": {
                    "urls": {"type": "array", "items": {"type": "string", "format": "uri"}, "minItems": 1, "maxItems": 20},
                    "query": {"type": "string", "description": "Focus extraction on this topic"},
                    "extract_depth": {"type": "string", "enum": ["basic", "advanced"], "default": "basic"},
                    "chunks_per_source": {"type": "integer", "default": 3, "minimum": 1, "maximum": 5},
                    "format": {"type": "string", "enum": ["markdown", "text"], "default": "markdown"}
                },
                "required": ["urls"]
            }
        ),
        types.Tool(
            name="crawl",
            description="Crawl a website recursively and extract content from multiple pages",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "format": "uri"},
                    "max_depth": {"type": "integer", "default": 3, "minimum": 1, "maximum": 10},
                    "max_pages": {"type": "integer", "default": 100, "minimum": 1, "maximum": 1000},
                    "instructions": {"type": "string", "description": "Custom instructions for crawling"},
                    "extract_depth": {"type": "string", "enum": ["basic", "advanced"], "default": "basic"}
                },
                "required": ["url"]
            }
        ),
        types.Tool(
            name="map",
            description="Discover a site's structure without heavy scraping",
            inputSchema={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "format": "uri"},
                    "instructions": {"type": "string"}
                },
                "required": ["url"]
            }
        ),
        types.Tool(
            name="research",
            description="Run multi-source deep research and return a detailed cited report",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "model": {"type": "string", "enum": ["mini", "pro"], "default": "pro"},
                    "max_sources": {"type": "integer", "default": 50},
                    "output_schema": {"type": "object", "description": "JSON schema for structured output"}
                },
                "required": ["query"]
            }
        ),
        types.Tool(
            name="verify_claim",
            description="Verify a claim against a source URL with span-level evidence",
            inputSchema={
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "source_url": {"type": "string", "format": "uri"}
                },
                "required": ["claim", "source_url"]
            }
        ),
    ]


@app.call_tool()
async def call_tool(name: str, arguments: Dict[str, Any]) -> List[types.TextContent]:
    try:
        if name == "web_search":
            request = SearchRequest(
                query=arguments["query"],
                numResults=arguments.get("num_results", 10),
                type=SearchType(arguments.get("search_type", "auto")),
                includeDomains=arguments.get("include_domains"),
                excludeDomains=arguments.get("exclude_domains"),
                contents=ContentsRequest(
                    highlights=arguments.get("highlights", True),
                    maxCharacters=arguments.get("max_characters", 4000)
                )
            )
            # We need a mock request object for the API
            from fastapi import Request
            from starlette.datastructures import Headers
            mock_request = Request(scope={
                "type": "http",
                "method": "POST",
                "path": "/search",
                "headers": Headers({}).raw
            })
            from apex_search.core.hybrid_search import HybridSearchEngine
            from apex_search.core.fallback import FallbackCascade
            from apex_search.core.database import get_session

            # Get session
            async for session in get_session():
                engine = HybridSearchEngine(session)
                cascade = FallbackCascade()
                result = await search(request, mock_request, engine, cascade)
                break

            return [types.TextContent(type="text", text=json.dumps(result.model_dump(), default=str))]

        elif name == "find_similar":
            from apex_search.models import FindSimilarRequest
            from apex_search.core.hybrid_search import search_similar
            from apex_search.core.database import get_session

            request = FindSimilarRequest(
                url=arguments["url"],
                numResults=arguments.get("num_results", 10),
                contents=ContentsRequest(highlights=arguments.get("highlights", True))
            )

            async for session in get_session():
                results = await search_similar(session, str(request.url), request.numResults)
                break

            return [types.TextContent(type="text", text=json.dumps([r.model_dump() for r in results], default=str))]

        elif name == "extract":
            request = ExtractRequest(
                urls=arguments["urls"],
                query=arguments.get("query"),
                extractDepth=arguments.get("extract_depth", "basic"),
                chunksPerSource=arguments.get("chunks_per_source", 3),
                format=arguments.get("format", "markdown")
            )
            result = await extract(request)
            return [types.TextContent(type="text", text=json.dumps(result.model_dump(), default=str))]

        elif name == "crawl":
            request = CrawlRequest(
                url=arguments["url"],
                maxDepth=arguments.get("max_depth", 3),
                maxPages=arguments.get("max_pages", 100),
                instructions=arguments.get("instructions"),
                extractDepth=arguments.get("extract_depth", "basic")
            )
            result = await crawl(request)
            return [types.TextContent(type="text", text=json.dumps(result.model_dump(), default=str))]

        elif name == "map":
            request = MapRequest(
                url=arguments["url"],
                instructions=arguments.get("instructions")
            )
            result = await map_site(request)
            return [types.TextContent(type="text", text=json.dumps(result.model_dump(), default=str))]

        elif name == "research":
            request = ResearchRequest(
                query=arguments["query"],
                model=arguments.get("model", "pro"),
                maxSources=arguments.get("max_sources", 50),
                outputSchema=arguments.get("output_schema")
            )
            from apex_search.core.database import get_session
            async for session in get_session():
                result = await research(request, session)
                break
            return [types.TextContent(type="text", text=json.dumps(result.model_dump(), default=str))]

        elif name == "verify_claim":
            request = VerifyClaimRequest(
                claim=arguments["claim"],
                sourceUrl=arguments["source_url"]
            )
            from apex_search.core.database import get_session
            async for session in get_session():
                result = await verify_claim_endpoint(request, session)
                break
            return [types.TextContent(type="text", text=json.dumps(result.model_dump(), default=str))]

        else:
            return [types.TextContent(type="text", text=f"Unknown tool: {name}")]

    except Exception as e:
        return [types.TextContent(type="text", text=f"Error: {str(e)}")]


async def run_stdio():
    """Run MCP server over stdio"""
    async with stdio_server() as (read_stream, write_stream):
        await app.run(read_stream, write_stream, app.create_initialization_options())


async def run_sse(host: str = "0.0.0.0", port: int = 8001):
    """Run MCP server over SSE"""
    await sse_server(app, host, port)


async def run_streamable_http(host: str = "0.0.0.0", port: int = 8002):
    """Run MCP server over Streamable HTTP"""
    await streamable_http_server(app, host, port)


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "sse":
        asyncio.run(run_sse())
    elif len(sys.argv) > 1 and sys.argv[1] == "http":
        asyncio.run(run_streamable_http())
    else:
        asyncio.run(run_stdio())