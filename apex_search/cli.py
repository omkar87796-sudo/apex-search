"""CLI Commands for Apex Search"""
import asyncio
import typer
from rich.console import Console
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

app = typer.Typer(name="apex-search", help="Apex Search CLI")
console = Console()


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", "--host", "-h"),
    port: int = typer.Option(8000, "--port", "-p"),
    workers: int = typer.Option(1, "--workers", "-w"),
    reload: bool = typer.Option(False, "--reload"),
):
    """Start the Apex Search API server"""
    import uvicorn
    uvicorn.run(
        "apex_search.main:app",
        host=host,
        port=port,
        workers=workers,
        reload=reload,
    )


@app.command()
def ingest(
    n: int = typer.Option(100000, "--n", "-n", help="Number of pages to ingest"),
    seed: int = typer.Option(42, "--seed", "-s", help="Random seed for sampling"),
    source: str = typer.Option("fineweb-edu", "--source", help="Data source: fineweb-edu, commoncrawl"),
    batch_size: int = typer.Option(1000, "--batch-size", help="Batch size for ingestion"),
    prebuilt: bool = typer.Option(False, "--prebuilt", help="Use pre-built index"),
):
    """Ingest data into local search index"""
    console.print(f"[bold green]Ingesting {n:,} pages from {source}...[/bold green]")

    if prebuilt:
        console.print("[yellow]Downloading pre-built index...[/yellow]")
        # Download and extract pre-built index
        asyncio.run(_download_prebuilt_index())
    else:
        console.print(f"[yellow]Sampling {n:,} pages from {source} (seed={seed})...[/yellow]")
        asyncio.run(_ingest_fineweb(n, seed, batch_size))

    console.print("[bold green]Ingestion complete![/bold green]")


async def _ingest_fineweb(n: int, seed: int, batch_size: int):
    """Ingest from FineWeb-Edu dataset"""
    from datasets import load_dataset
    from sentence_transformers import SentenceTransformer
    import torch
    from apex_search.config import get_settings
    from apex_search.core.db import session_context
    from apex_search.core.database import Document, Chunk

    settings = get_settings()

    # Load dataset
    console.print("Loading FineWeb-Edu dataset...")
    dataset = load_dataset("HuggingFaceFW/fineweb-edu", split="train", streaming=True)
    dataset = dataset.shuffle(seed=seed, buffer_size=10000)

    # Initialize embedder
    console.print(f"Loading embedding model: {settings.embed_model}")
    embedder = SentenceTransformer(settings.embed_model, device=settings.device)

    # Process in batches
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console
    ) as progress:
        task = progress.add_task("Ingesting...", total=n)

        batch = []
        count = 0

        for item in dataset:
            if count >= n:
                break

            # Extract content
            url = item.get("url", f"fineweb-{count}")
            title = item.get("title", "")[:1024]
            content = item.get("text", "")
            language = item.get("language", "en")

            if len(content) < 100:  # Skip very short
                continue

            # Generate embedding
            embedding = embedder.encode(content[:8000], convert_to_tensor=False)

            # Create document
            import hashlib
            content_hash = hashlib.sha256(content.encode()).hexdigest()

            doc = Document(
                url=url,
                title=title,
                content=content,
                content_hash=content_hash,
                language=language,
                domain=url.split("/")[2] if "://" in url else "unknown",
            )

            # Create chunk
            chunk = Chunk(
                document=doc,
                chunk_index=0,
                content=content[:8000],
                token_count=len(content.split()),
                pooled_vector=embedding.tolist(),
            )

            batch.append((doc, chunk))
            count += 1
            progress.update(task, advance=1)

            if len(batch) >= batch_size:
                await _save_batch(batch)
                batch = []

        # Save remaining
        if batch:
            await _save_batch(batch)


async def _save_batch(batch):
    """Save batch to database"""
    async with session_context() as session:
        for doc, chunk in batch:
            session.add(doc)
            session.add(chunk)
        await session.commit()


async def _download_prebuilt_index():
    """Download pre-built index"""
    # Placeholder - would download from HuggingFace or S3
    console.print("[red]Pre-built index download not yet implemented[/red]")


@app.command()
def mcp(
    transport: str = typer.Option("stdio", "--transport", "-t", help="Transport: stdio, sse, http"),
    host: str = typer.Option("0.0.0.0", "--host"),
    port: int = typer.Option(8001, "--port"),
):
    """Run MCP server"""
    from apex_search.api.mcp import run_stdio, run_sse, run_streamable_http

    if transport == "stdio":
        asyncio.run(run_stdio())
    elif transport == "sse":
        asyncio.run(run_sse(host, port))
    elif transport == "http":
        asyncio.run(run_streamable_http(host, port))
    else:
        console.print(f"[red]Unknown transport: {transport}[/red]")


@app.command()
def eval(
    n: int = typer.Option(150, "--n", "-n", help="Number of evaluation queries"),
    judge: str = typer.Option("claude", "--judge", "-j", help="Judge: claude, ollama"),
):
    """Run evaluation benchmarks"""
    console.print(f"[bold]Running evaluation with {n} queries...[/bold]")
    # Would run known-item and relevance evals
    console.print("[yellow]Evaluation not yet implemented[/yellow]")


@app.command()
def config():
    """Show current configuration"""
    from apex_search.config import get_settings
    settings = get_settings()

    table = Table(title="Apex Search Configuration")
    table.add_column("Setting", style="cyan")
    table.add_column("Value", style="green")

    for field_name, field_info in settings.model_fields.items():
        value = getattr(settings, field_name)
        # Mask secrets
        if "key" in field_name.lower() or "secret" in field_name.lower() or "password" in field_name.lower():
            value = "***" if value else "not set"
        table.add_row(field_name, str(value))

    console.print(table)


if __name__ == "__main__":
    app()