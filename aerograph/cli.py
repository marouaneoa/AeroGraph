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
    source: str = typer.Argument("all", help="Data source to ingest: 'ntsb', 'asrs', or 'all'"),
    start_year: int = typer.Option(2010, help="Start year for NTSB data"),
    end_year: int = typer.Option(2025, help="End year for NTSB data"),
    batch_size: int = typer.Option(50, help="Batch size for processing"),
    fetch_remote: bool = typer.Option(
        False, "--fetch-remote", help="Fetch fresh records from remote NTSB/ASRS sources"
    ),
) -> None:
    """Ingest aviation safety data from NTSB and/or NASA ASRS sources."""
    from aerograph.ingestion.pipeline import IngestionPipeline

    console.print(f"[bold green]Starting ingestion from {source}...[/bold green]")
    console.print(f"  Year range: {start_year}-{end_year} (batch size: {batch_size})")

    sources = ["ntsb", "asrs"] if source.lower() == "all" else [source.lower()]
    pipeline = IngestionPipeline()
    result = pipeline.run(
        sources=sources,
        start_year=start_year,
        end_year=end_year,
        use_samples=True,
        fetch_remote=fetch_remote,
    )

    console.print(
        f"[bold cyan]Ingestion complete:[/bold cyan] "
        f"{result.ntsb_count} NTSB investigations, {result.asrs_count} ASRS reports."
    )
    if result.has_errors:
        for err in result.errors:
            console.print(f"[red]Error: {err}[/red]")
        raise typer.Exit(code=1)


@app.command()
def validate(
    ontology_path: str = typer.Option("ontology/aerograph.ttl", help="Path to ontology file"),
    shapes_path: str = typer.Option("ontology/shapes.shacl.ttl", help="Path to SHACL shapes file"),
) -> None:
    """Validate extracted aviation safety data against OWL & SHACL shapes."""
    from pathlib import Path

    from aerograph.extraction.pipeline import ExtractionPipeline
    from aerograph.ingestion.pipeline import IngestionPipeline
    from aerograph.ontology.validator import OntologyManager

    console.print(f"[bold green]Validating dataset against {shapes_path}...[/bold green]")
    ontology_mgr = OntologyManager(
        ontology_path=Path(ontology_path),
        shapes_path=Path(shapes_path),
    )
    ing_res = IngestionPipeline().run(use_samples=True, fetch_remote=False)
    ext = ExtractionPipeline(ontology_manager=ontology_mgr)

    total, valid, rejected = 0, 0, 0
    for bundle in ing_res.ntsb_bundles:
        total += 1
        rep = ext.extract_and_validate(ext.extract_from_ntsb_bundle(bundle))
        if rep.validation_result.is_valid:
            valid += 1
        rejected += rep.rejected_count

    for bundle_asrs in ing_res.asrs_bundles:
        total += 1
        rep = ext.extract_and_validate(ext.extract_from_asrs_bundle(bundle_asrs))
        if rep.validation_result.is_valid:
            valid += 1
        rejected += rep.rejected_count

    console.print(
        f"[bold cyan]Validation complete:[/bold cyan] {valid}/{total} records conformed "
        f"({rejected} rejected items quarantined)."
    )


@app.command("build-graph")
def build_graph() -> None:
    """Build and populate the Knowledge Graph (Neo4j if available, else local store)."""
    from aerograph.extraction.pipeline import ExtractionPipeline
    from aerograph.graph.client import GraphClient
    from aerograph.graph.linker import CrossDatasetLinker
    from aerograph.graph.store import Neo4jGraphStore, build_and_populate_local_graph
    from aerograph.ingestion.pipeline import IngestionPipeline
    from aerograph.models.domain import ExtractionResult

    client = GraphClient()
    if client.verify_connectivity():
        console.print("[bold green]Connected to Neo4j — populating graph...[/bold green]")
        neo_store = Neo4jGraphStore(client)
        neo_store.initialize()
        ing = IngestionPipeline().run(use_samples=True, fetch_remote=False)
        ext = ExtractionPipeline()
        ntsb_ext: list[ExtractionResult] = []
        asrs_ext: list[ExtractionResult] = []
        for b in ing.ntsb_bundles:
            rep = ext.extract_and_validate(ext.extract_from_ntsb_bundle(b))
            if rep.validation_result.is_valid:
                neo_store.ingest_extraction_result(rep.validated_result)
                ntsb_ext.append(rep.validated_result)
        for ba in ing.asrs_bundles:
            rep = ext.extract_and_validate(ext.extract_from_asrs_bundle(ba))
            if rep.validation_result.is_valid:
                neo_store.ingest_extraction_result(rep.validated_result)
                asrs_ext.append(rep.validated_result)
        links = CrossDatasetLinker().link(asrs_ext, ntsb_ext)
        neo_store.add_cross_dataset_links(links)
        stats = neo_store.get_stats()
        stats["cross_dataset_links"] = len(links)
        client.close()
    else:
        console.print("[yellow]Neo4j unavailable — building local knowledge graph...[/yellow]")
        _, stats = build_and_populate_local_graph()

    console.print(f"[bold cyan]Graph built successfully:[/bold cyan] {stats}")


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


@app.command()
def query(
    question: str = typer.Argument(..., help="Aviation safety question to query"),
    max_hops: int = typer.Option(3, help="Maximum causal graph traversal hops"),
) -> None:
    """Query the AeroGraph Knowledge Graph using fail-closed Graph-RAG."""
    from aerograph.graph.store import get_graph_store
    from aerograph.rag.engine import GraphRAGEngine

    store = get_graph_store(prefer_neo4j=True)
    engine = GraphRAGEngine(store=store)
    resp = engine.query(question, max_hops=max_hops)
    if resp.is_abstention:
        console.print(f"[yellow]ABSTAINED:[/yellow] {resp.abstention_reason}")
        return
    console.print(f"[bold green]Answer (confidence={resp.confidence:.2f}):[/bold green]")
    console.print(resp.answer)


@app.command()
def benchmark() -> None:
    """Run the 50-question Graph-RAG vs Naive Vector RAG evaluation benchmark."""
    from aerograph.evaluation.benchmark import BenchmarkRunner
    from aerograph.graph.store import get_graph_store

    store = get_graph_store(prefer_neo4j=False)
    runner = BenchmarkRunner(store=store)
    results = runner.run()
    console.print(runner.format_markdown_table(results))


if __name__ == "__main__":
    app()
