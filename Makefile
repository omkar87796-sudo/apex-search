# Apex Search Makefile

.PHONY: help install test lint fmt typecheck build up down logs clean eval

# Default target
help:
	@echo "Apex Search - Makefile Commands"
	@echo ""
	@echo "Development:"
	@echo "  install      Install dependencies with uv"
	@echo "  test         Run tests"
	@echo "  lint         Run ruff linter"
	@echo "  fmt          Format code with ruff"
	@echo "  typecheck    Run mypy type checking"
	@echo ""
	@echo "Docker:"
	@echo "  build        Build Docker images"
	@echo "  up           Start full stack (docker compose up -d)"
	@echo "  up-minimal   Start minimal stack (no SearXNG)"
	@echo "  up-proxify   Start with Proxify (Google fallback)"
	@echo "  down         Stop all services"
	@echo "  logs         View logs"
	@echo "  clean        Remove containers and volumes"
	@echo ""
	@echo "Database:"
	@echo "  migrate      Run Alembic migrations"
	@echo "  migrate-create  Create new migration"
	@echo ""
	@echo "Ingestion:"
	@echo "  ingest       Ingest FineWeb-Edu data (default 100k pages)"
	@echo "  ingest-prebuilt  Download pre-built index"
	@echo ""
	@echo "Evaluation:"
	@echo "  eval         Run evaluation benchmarks"
	@echo ""
	@echo "MCP:"
	@echo "  mcp-stdio    Run MCP server (stdio)"
	@echo "  mcp-sse      Run MCP server (SSE)"
	@echo "  mcp-http     Run MCP server (Streamable HTTP)"

# =============================================================================
# Development
# =============================================================================

install:
	uv sync --all-extras

test:
	uv run pytest -v --tb=short

test-cov:
	uv run pytest --cov=apex_search --cov-report=html --cov-report=term

lint:
	uv run ruff check .

fmt:
	uv run ruff format .

fmt-check:
	uv run ruff format --check .

typecheck:
	uv run mypy apex_search

check: lint fmt-check typecheck

# =============================================================================
# Docker
# =============================================================================

build:
	docker compose build --no-cache

build-gateway:
	docker compose build --no-cache gateway

build-worker:
	docker compose build --no-cache worker

up:
	docker compose up -d

up-minimal:
	docker compose -f docker-compose.minimal.yml up -d

up-proxify:
	docker compose -f docker-compose.yml -f docker-compose.proxify.yml up -d

down:
	docker compose down

down-volumes:
	docker compose down -v

logs:
	docker compose logs -f

logs-gateway:
	docker compose logs -f gateway

logs-worker:
	docker compose logs -f worker

ps:
	docker compose ps

# =============================================================================
# Database
# =============================================================================

migrate:
	docker compose exec gateway alembic upgrade head

migrate-create:
	@read -p "Migration message: " msg; \
	docker compose exec gateway alembic revision --autogenerate -m "$$msg"

db-shell:
	docker compose exec postgres psql -U apex -d apex

# =============================================================================
# Ingestion
# =============================================================================

ingest:
	docker compose exec gateway python -m apex_search.cli ingest --n 100000

ingest-small:
	docker compose exec gateway python -m apex_search.cli ingest --n 10000

ingest-prebuilt:
	docker compose exec gateway python -m apex_search.cli ingest --prebuilt

# =============================================================================
# Evaluation
# =============================================================================

eval:
	docker compose exec gateway python -m apex_search.cli eval --n 150 --judge ollama

eval-claude:
	docker compose exec gateway python -m apex_search.cli eval --n 150 --judge claude

# =============================================================================
# MCP
# =============================================================================

mcp-stdio:
	docker compose exec gateway python -m apex_search.cli mcp --transport stdio

mcp-sse:
	docker compose exec gateway python -m apex_search.cli mcp --transport sse --port 8001

mcp-http:
	docker compose exec gateway python -m apex_search.cli mcp --transport http --port 8002

# =============================================================================
# Utility
# =============================================================================

shell:
	docker compose exec gateway bash

shell-worker:
	docker compose exec worker bash

config:
	docker compose exec gateway python -m apex_search.cli config

health:
	curl -s http://localhost:8000/health | jq .

search-test:
	curl -s -X POST http://localhost:8000/search \
	  -H "Content-Type: application/json" \
	  -d '{"query": "transformer architecture", "numResults": 5, "contents": {"highlights": true}}' | jq .

# =============================================================================
# Clean
# =============================================================================

clean:
	docker compose down -v --rmi all
	docker system prune -f

clean-all:
	docker compose down -v --rmi all
	docker system prune -af --volumes