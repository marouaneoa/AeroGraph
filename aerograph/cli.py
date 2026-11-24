"""AeroGraph CLI — command-line interface for data ingestion and management."""

from __future__ import annotations

import typer
from rich.console import Console

app = typer.Typer(
    name="aerograph",
    help="AeroGraph: Aviation Safety Knowledge Graph & Graph-RAG CLI",
    add_completion=False,
)
console = Console()


@app.command()
def ingest(
    source: str = typer.Argument(
        ..., help="Data source to ingest: 'ntsb', 'asrs', or 'all'"
    ),
    start_year: int = typer.Option(2010, help="Start year for NTSB data"),
    end_year: int = typer.Option(2025, help="End year for NTSB data"),
    batch_size: int = typer.Option(50, help="Batch size for processing"),
) -> None:
    """Ingest aviation safety data from NTSB and/or NASA ASRS sources."""
    console.print(f"[bold green]Starting ingestion from {source}...[/bold green]")
    console.print(f"  Year range: {start_year}-{end_year}")
    console.print(f"  Batch size: {batch_size}")
    # TODO: Wire up actual ingestion pipeline
    console.print("[yellow]Ingestion pipeline not yet implemented.[/yellow]")


@app.command()
def validate(
    ontology_path: str = typer.Option(
        "ontology/aerograph.ttl", help="Path to ontology file"
    ),
    shapes_path: str = typer.Option(
        "ontology/shapes.shacl.ttl", help="Path to SHACL shapes file"
    ),
) -> None:
    """Validate the knowledge graph against SHACL shapes."""
    console.print(f"[bold green]Validating graph against {shapes_path}...[/bold green]")
    # TODO: Wire up SHACL validation
    console.print("[yellow]Validation not yet implemented.[/yellow]")


@app.command()
def serve(
    host: str = typer.Option("0.0.0.0", help="API host"),
    port: int = typer.Option(8000, help="API port"),
    reload: bool = typer.Option(True, help="Enable auto-reload"),
) -> None:
    """Start the AeroGraph FastAPI server."""
    import uvicorn

    console.print(f"[bold green]Starting AeroGraph API on {host}:{port}...[/bold green]")
    uvicorn.run(
        "aerograph.api.main:app",
        host=host,
        port=port,
        reload=reload,
    )


@app.command()
def info() -> None:
    """Display AeroGraph configuration and status."""
    from aerograph import __version__
    from aerograph.config import get_settings

    settings = get_settings()
    console.print(f"[bold]AeroGraph v{__version__}[/bold]")
    console.print(f"  Environment: {settings.environment}")
    console.print(f"  Neo4j URI: {settings.neo4j.uri}")
    console.print(f"  LLM Provider: {settings.llm.provider}")
    console.print(f"  LLM Model: {settings.llm.model}")
    console.print(f"  Embedding Model: {settings.embedding.model_name}")
    console.print(f"  Ontology Dir: {settings.ontology_dir}")


if __name__ == "__main__":
    app()
