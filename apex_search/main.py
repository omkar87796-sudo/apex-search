"""Main FastAPI Application"""
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import structlog

from apex_search.config import get_settings
from apex_search.core.database import init_db, close_db, get_session
from apex_search.api import search, extract, research, mcp

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)

settings = get_settings()


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    await init_db()
    yield
    # Shutdown
    await close_db()


app = FastAPI(
    title="Apex Search",
    description="The Ultimate Open-Source AI Search Engine — Exa + Tavily + Unsearch combined",
    version=settings.app_version,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request logging middleware
@app.middleware("http")
async def log_requests(request: Request, call_next):
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time

    structlog.get_logger().info(
        "http_request",
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        latency_ms=int(process_time * 1000),
    )
    return response


# Exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    structlog.get_logger().error(
        "unhandled_exception",
        path=request.url.path,
        error=str(exc),
        exc_info=True
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error"}
    )


# Include routers
app.include_router(search.router)
app.include_router(extract.router)
app.include_router(research.router)

# MCP endpoint
if settings.mcp_enabled and settings.mcp_transport == "streamable-http":
    from mcp.server.streamable_http import streamable_http_server
    app.mount("/mcp", streamable_http_server(mcp.app))

# Health endpoint at root
@app.get("/")
async def root():
    return {
        "name": "Apex Search",
        "version": settings.app_version,
        "description": "The Ultimate Open-Source AI Search Engine",
        "docs": "/docs",
        "mcp": "/mcp" if settings.mcp_enabled else None
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "apex_search.main:app",
        host=settings.host,
        port=settings.port,
        workers=settings.workers,
        reload=settings.debug,
        log_config=None  # Use structlog
    )