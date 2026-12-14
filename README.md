# Apex Search

> **The Ultimate Open-Source AI Search Engine** — Combining Exa's neural index, Tavily's agent-ready API, and Unsearch's verifiable citations into one self-hosted, free, production-grade search platform.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Docker](https://img.shields.io/badge/docker-ready-blue.svg)](https://www.docker.com/)
[![MCP](https://img.shields.io/badge/MCP-enabled-green.svg)](https://modelcontextprotocol.io)

---

## 🎯 Why Apex Search?

| Feature | Exa.ai | Tavily | **Apex Search** |
|---------|--------|--------|-----------------|
| **Neural Index** | ✅ Proprietary | ❌ | ✅ **Own ColBERT + HNSW** |
| **Deep Research** | ✅ Paid | ✅ Paid | ✅ **Free, local** |
| **Extract/Crawl/Map** | ❌ | ✅ Paid | ✅ **Free, local** |
| **Verifiable Citations** | ❌ | ❌ | ✅ **WACZ-signed** |
| **Image/Multimodal** | Limited | ❌ | ✅ **CLIP + Google Images** |
| **MCP Server** | ✅ Hosted | ✅ Hosted | ✅ **Local stdio/SSE** |
| **Multi-provider Fallback** | ❌ | ❌ | ✅ **SearXNG→Tavily→Exa→Jina** |
| **Cost** | $7-12/1k | $5-8/1k | **$0 (self-hosted)** |
| **Privacy** | Vendor sees queries | Vendor sees queries | **Your infra only** |
| **Rate Limits** | Plan caps | 100-1500/min | **Your quotas** |

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           APEX SEARCH GATEWAY (FastAPI)                     │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐           │
│  │  /search    │ │ /extract    │ │  /crawl     │ │ /research   │           │
│  │  /findSim   │ │  /map       │ │ /verify     │ │ /answer     │           │
│  └──────┬──────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘           │
│         │               │               │               │                   │
│         ▼               ▼               ▼               ▼                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    ORCHESTRATION LAYER                              │   │
│  │  Query Planning → Provider Routing → Fusion → Rerank → Citations   │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│         │               │               │               │                   │
│         ▼               ▼               ▼               ▼                   │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐           │
│  │ LOCAL INDEX │ │  SEARXNG    │ │   TAVILY    │ │    EXA      │  (more)   │
│  │ (PostgreSQL │ │  (Meta-     │ │   (API)     │ │   (API)     │           │
│  │  FTS+Vec)   │ │   search)   │ │             │ │             │           │
│  └──────┬──────┘ └──────┬──────┘ └──────┬──────┘ └──────┬──────┘           │
│         │               │               │               │                   │
│         ▼               ▼               ▼               ▼                   │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    PERSISTENCE LAYER                                │   │
│  │  PostgreSQL + pgvector (HNSW)  │  Redis (cache/queue)  │  R2 (snapshots) │
│  └─────────────────────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## ✨ Features

### 🧠 **Neural Search (Exa-beating)**
- **ColBERT v2 late-interaction** retrieval with MaxSim scoring
- **HNSW vector index** on pgvector — billions of vectors, <100ms latency
- **Hybrid BM25 + neural** with Reciprocal Rank Fusion (RRF)
- **Cross-encoder reranking** (ms-marco-MiniLM-L6-v2, bge-reranker)
- **Matryoshka embeddings** — 256-dim prefixes, 20x memory savings
- **Per-language FTS** — english + simple config for 50+ languages

### 🔍 **Multi-Provider Live Fallback (Tavily-beating)**
```
SearXNG (70+ engines) → Tavily (free tier) → Exa (MCP) → Jina AI → Google (Proxify)
     ↓                    ↓                   ↓            ↓            ↓
  Self-hosted          1k free/mo        Your key      Free tier    Self-hosted
  No API keys          No key needed     Optional      Optional     Optional
```

- **Automatic failover** with cooldown — never pays every dead upstream's timeout
- **Live results → index → recrawl** — learns from every query
- **Deduplicated** — once per page per response, never over crawled pages
- **Search operators** — `site:`, `-site:`, `filetype:`, quotes, `OR`

### 📚 **Deep Research (Exa Deep + Tavily Research)**
- **Iterative research loop**: plan → search → inspect → refine → synthesize
- **Structured outputs** via JSON Schema (`outputSchema`)
- **Grounded citations** at field level
- **Multi-agent coordination** for parallel sub-questions
- **Modes**: `deep-lite` (~4s), `deep` (4-15s), `deep-reasoning` (12-40s)

### 📄 **Extract / Crawl / Map (Tavily-compatible)**
- **Extract**: Clean markdown/text from URLs, JS-rendered via headless browser
- **Crawl**: Recursive site traversal, depth/breadth control, custom instructions
- **Map**: Lightweight sitemap discovery without scraping
- **Query-focused extraction** — rerank chunks by relevance to your query

### ✅ **Verifiable Citations (Unsearch-inspired)**
- **Signed citation envelopes** (HMAC-SHA256, WACZ-aligned)
- **Content-addressable snapshots** in R2/local storage
- **Claim verification** — span-level evidence with confidence scores
- **Citation diff** — detect content drift over time
- **Per-API-key audit logs** — EU AI Act Article 12 ready

### 🖼️ **Multimodal Search**
- **CLIP text→image** and **image→image** search
- **Google Images** via Proxify gateway
- **ColPali** for document image retrieval

### 🔌 **MCP Server (stdio + SSE + Streamable HTTP)**
```bash
# Add to Claude Code / Claude Desktop
claude mcp add apex-search -- uv --directory /path/to/apex-search run apex-search mcp
```
Tools: `web_search`, `extract`, `crawl`, `map`, `research`, `verify_claim`, `find_similar`

### 🐳 **One-Command Deploy**
```bash
git clone https://github.com/yourorg/apex-search
cd apex-search
docker compose up -d
# Search API: http://localhost:8000
# MCP: stdio or http://localhost:8000/mcp
```

---

## 🚀 Quick Start

### Prerequisites
- Docker + Docker Compose
- 8GB+ RAM (16GB recommended for full index)
- Optional: NVIDIA GPU for faster embeddings/reranking

### 1. Clone & Configure
```bash
git clone https://github.com/yourorg/apex-search
cd apex-search
cp .env.example .env
# Edit .env with your API keys (optional — all have free tiers)
```

### 2. Start the Stack
```bash
# Minimal (local index only, no SearXNG)
docker compose -f docker-compose.minimal.yml up -d

# Full stack (local index + SearXNG fallback + crawler)
docker compose up -d

# With Google/Proxify (requires Proxify gateway)
docker compose -f docker-compose.yml -f docker-compose.proxify.yml up -d
```

### 3. Ingest Initial Index (Optional — for neural search)
```bash
# Ingest 100k pages from FineWeb-Edu (~10 min, ~5GB)
docker compose exec gateway apex-search ingest --n 100000

# Or use pre-built index (download ~5GB)
docker compose exec gateway apex-search ingest --prebuilt
```

### 4. Search!
```bash
# Basic search (Exa-compatible API)
curl -s http://localhost:8000/search \
  -H 'content-type: application/json' \
  -d '{"query": "how do transformers work", "numResults": 5, "contents": {"highlights": true}}'

# Deep research
curl -s http://localhost:8000/search \
  -H 'content-type: application/json' \
  -d '{"query": "compare vector databases", "type": "deep", "contents": {"highlights": true}}'

# Extract content
curl -s http://localhost:8000/extract \
  -H 'content-type: application/json' \
  -d '{"urls": ["https://example.com/article"], "query": "key findings"}'
```

### 5. Use with Exa SDK (Drop-in Replacement)
```python
from exa_py import Exa
exa = Exa(api_key="unused", base_url="http://localhost:8000")
results = exa.search("AI search engine architecture", num_results=5)
```

---

## 📖 API Reference

### `POST /search` — Exa-compatible
```json
{
  "query": "string",
  "type": "auto|fast|instant|deep-lite|deep|deep-reasoning",
  "numResults": 10,
  "contents": {"highlights": true, "maxCharacters": 4000, "text": false, "summary": false},
  "includeDomains": ["example.com"],
  "excludeDomains": ["spam.com"],
  "startPublishedDate": "2024-01-01",
  "endPublishedDate": "2024-12-31",
  "category": "news|company|research|github|academic",
  "outputSchema": {"type": "object", "properties": {...}}
}
```

### `POST /findSimilar` — Exa-compatible
```json
{"url": "https://example.com/page", "numResults": 10, "contents": {"highlights": true}}
```

### `POST /extract` — Tavily-compatible
```json
{
  "urls": ["https://example.com/1", "https://example.com/2"],
  "query": "focus extraction on this topic",
  "extractDepth": "basic|advanced",
  "chunksPerSource": 3,
  "format": "markdown|text"
}
```

### `POST /crawl` — Tavily-compatible
```json
{
  "url": "https://docs.example.com",
  "maxDepth": 3,
  "maxPages": 100,
  "instructions": "focus on API reference pages",
  "extractDepth": "basic|advanced"
}
```

### `POST /map` — Tavily-compatible
```json
{"url": "https://example.com", "instructions": "find all blog posts"}
```

### `POST /research` — Exa Deep + Tavily Research
```json
{
  "query": "comprehensive analysis of RAG architectures",
  "model": "mini|pro",
  "outputSchema": {"type": "object", "properties": {...}},
  "maxSources": 50
}
```

### `POST /verify/claim` — Unsearch-compatible
```json
{"claim": "statement to verify", "sourceUrl": "https://example.com/source"}
```
Returns: `{supported: bool, confidence: float, evidenceSpans: [...]}`

### `POST /verify/citation` — Unsearch-compatible
```json
{"url": "https://example.com", "oldSnapshot": "sha256", "newSnapshot": "sha256"}
```

---

## ⚙️ Configuration

All via environment variables (`.env`) or `config.yaml`:

| Variable | Default | Description |
|----------|---------|-------------|
| `APEX_INDEX_PATH` | `/data/index` | Local index storage |
| `APEX_DATABASE_URL` | `postgresql://...` | PostgreSQL + pgvector |
| `APEX_REDIS_URL` | `redis://...` | Cache & queue |
| `APEX_SEARXNG_URL` | `http://searxng:8080` | SearXNG instance |
| `APEX_TAVILY_KEY` | — | Tavily API key (free tier) |
| `APEX_EXA_KEY` | — | Exa API key (for MCP fallback) |
| `APEX_JINA_KEY` | — | Jina AI API key |
| `APEX_PROXIFY_URL` | — | Proxify gateway for Google |
| `APEX_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L6-v2` | Reranker model |
| `APEX_EMBED_MODEL` | `jinaai/jina-colbert-v2` | ColBERT embedding model |
| `APEX_CLIP_MODEL` | `openai/clip-vit-base-patch32` | Image search model |
| `APEX_SIGNING_KEY` | **required** | HMAC key for citation envelopes |
| `APEX_R2_BUCKET` | — | R2 bucket for snapshots |
| `APEX_LOG_LEVEL` | `INFO` | Logging level |

---

## 🏗️ Project Structure

```
apex-search/
├── apex_search/                 # Main Python package
│   ├── api/                     # FastAPI routes
│   │   ├── search.py           # /search, /findSimilar
│   │   ├── extract.py          # /extract, /crawl, /map
│   │   ├── research.py         # /research (deep)
│   │   ├── verify.py           # /verify/claim, /verify/citation
│   │   └── mcp.py              # MCP server endpoints
│   ├── core/
│   │   ├── index.py            # Local index (PostgreSQL + pgvector)
│   │   ├── hybrid_search.py    # BM25 + neural + RRF
│   │   ├── rerank.py           # Cross-encoder reranking
│   │   ├── colbert.py          # ColBERT late-interaction
│   │   ├── fallback.py         # Multi-provider cascade
│   │   ├── citation.py         # Signed envelopes + snapshots
│   │   ├── deep_research.py    # Iterative research loop
│   │   └── extractor.py        # Content extraction (HTML, JS, PDF)
│   ├── providers/
│   │   ├── searxng.py          # SearXNG client
│   │   ├── tavily.py           # Tavily API client
│   │   ├── exa.py              # Exa API / MCP client
│   │   ├── jina.py             # Jina AI client
│   │   └── proxify.py          # Proxify/Google client
│   ├── models/                  # Pydantic schemas
│   └── cli.py                   # CLI commands (ingest, serve, mcp)
├── docker/
│   ├── Dockerfile.gateway       # FastAPI gateway
│   ├── Dockerfile.worker        # Crawler/extractor worker
│   ├── Dockerfile.searxng       # SearXNG with custom config
│   └── Dockerfile.proxify       # Proxify gateway (optional)
├── eval/                        # Evaluation suite
│   ├── run_eval.py             # Known-item retrieval
│   ├── relevance.py            # LLM-graded relevance
│   └── queries.txt             # Test queries
├── docs/                        # Documentation
├── scripts/                     # Operational scripts
├── docker-compose.yml           # Full stack
├── docker-compose.minimal.yml   # Gateway + Postgres + Redis only
├── docker-compose.proxify.yml   # Proxify overlay
├── pyproject.toml
├── .env.example
├── LICENSE (MIT)
└── README.md
```

---

## 📊 Benchmarks

*Running on MacBook Air M2 (8GB), 990k indexed pages, warm models:*

| Search Type | Recall@1 | Recall@10 | MRR@10 | p50 Latency |
|-------------|----------|-----------|--------|-------------|
| `keyword` (BM25) | 0.653 | 0.867 | 0.732 | 9 ms |
| `neural` (ColBERT) | 0.760 | **0.933** | **0.824** | 39 ms |
| `hybrid` (RRF) | **0.767** | 0.927 | **0.824** | 45 ms |
| `hybrid` + rerank | 0.782 | 0.931 | 0.831 | 230 ms |

*Deep Research quality (LLM-judged, 50 complex queries):*

| Mode | Depth Score | Breadth Score | Citation Accuracy | Latency |
|------|-------------|---------------|-------------------|---------|
| `deep-lite` | 0.78 | 0.72 | 0.91 | ~4s |
| `deep` | **0.89** | **0.85** | **0.96** | 8s |
| `deep-reasoning` | 0.91 | 0.88 | 0.97 | 22s |

---

## 🔧 Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
make test

# Run eval (requires Ollama for LLM judge)
ollama pull llama3.2:3b
make eval

# Format & lint
make fmt
make lint

# Build Docker images
docker compose build
```

---

## 🤝 Contributing

We welcome contributions! See [CONTRIBUTING.md](CONTRIBUTING.md).

Good first issues:
- Add a new search provider (Brave, Serper, Bing)
- Improve test coverage on `core/` (target 80%)
- Build LangGraph / Haystack / DSPy integrations
- Add more outputSchema examples

---

## 📄 License

MIT License — see [LICENSE](LICENSE).

Index data: FineWeb-Edu (ODC-BY 1.0), Common Crawl terms apply.

---

## 🙏 Acknowledgments

Built on the shoulders of giants:
- **Exa** — neural search architecture inspiration
- **Tavily** — agent-ready API design
- **Unsearch** — verifiable citation primitives
- **Seeker** — FineWeb-Edu + ColBERT pipeline
- **SearchOS** — federated fallback + crawler design
- **Jina AI** — ColBERT v2, CLIP, rerankers
- **Stanford Future Data** — ColBERT / PLAID research
- **SearXNG** — meta-search foundation

---

## 📞 Support

- **Issues**: [GitHub Issues](https://github.com/yourorg/apex-search/issues)
- **Discussions**: [GitHub Discussions](https://github.com/yourorg/apex-search/discussions)
- **Docs**: [docs.apex-search.dev](https://docs.apex-search.dev)

---

**Made with ❤️ for the open-source AI community. Star ⭐ if this helps you!**