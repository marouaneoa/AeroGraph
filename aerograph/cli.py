"""AeroGraph CLI — command-line interface for data ingestion and management."""

from __future__ import annotations

from typing import Annotated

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
    asrs_topic: Annotated[
        list[str] | None, typer.Option("--asrs-topic", help="ASRS report-set topic, repeatable")
    ] = None,
    fetch_remote: bool = typer.Option(
        False, "--fetch-remote", help="Fetch fresh records from remote NTSB/ASRS sources"
    ),
) -> None:
    """Ingest aviation safety data from NTSB and/or NASA ASRS sources."""
    from aerograph.ingestion.pipeline import IngestionPipeline

    console.print(f"[bold green]Starting ingestion from {source}...[/bold green]")
    console.print(f"  Year range: {start_year}-{end_year} (batch size: {batch_size})")

    if source.lower() not in {"all", "ntsb", "asrs"} or start_year > end_year:
        raise typer.BadParameter("Choose a valid source and ordered years.")
    sources = ["ntsb", "asrs"] if source.lower() == "all" else [source.lower()]
    pipeline = IngestionPipeline()
    result = pipeline.run(
        sources=sources,
        start_year=start_year,
        end_year=end_year,
        use_samples=True,
        fetch_remote=fetch_remote,
        asrs_topics=(asrs_topic or ["rwy_incur", "mechanic", "upsets"]) if fetch_remote else None,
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
    ontology_path: str | None = typer.Option(None, help="Path to ontology file"),
    shapes_path: str | None = typer.Option(None, help="Path to SHACL shapes file"),
) -> None:
    """Validate extracted aviation safety data against OWL & SHACL shapes."""
    from pathlib import Path

    from aerograph.ingestion.corpus import release_extractions
    from aerograph.ontology.validator import OntologyManager

    validator = OntologyManager(
        ontology_path=Path(ontology_path) if ontology_path else None,
        shapes_path=Path(shapes_path) if shapes_path else None,
    )
    total, valid = 0, 0
    for result in release_extractions(["ntsb", "asrs"], 2010, 2025):
        total += 1
        report = validator.validate_extraction_result(result)
        if report.validation_result.is_valid and not report.rejected_count:
            valid += 1
        else:
            console.print(f"[red]Validation failed for {result.source_id}[/red]")
    console.print(f"[bold cyan]{valid}/{total} records conformed.[/bold cyan]")
    if valid != total or not total:
        raise typer.Exit(code=1)


@app.command("build-graph")
def build_graph_command(
    source: str = typer.Option("all", help="Build the verified ntsb, asrs, or all records"),
    start_year: int = typer.Option(2010, help="First NTSB event year (inclusive)"),
    end_year: int = typer.Option(2025, help="Last NTSB event year (inclusive)"),
) -> None:
    """Validate and replace the active graph with the selected portfolio corpus."""
    from aerograph.graph.store import Neo4jGraphStore, build_graph, get_graph_store

    try:
        store = get_graph_store(load_local=False)
        try:
            _, stats = build_graph(store, source, start_year, end_year)
        finally:
            if isinstance(store, Neo4jGraphStore):
                store.client.close()
    except (ValueError, RuntimeError) as exc:
        console.print(str(exc), markup=False)
        raise typer.Exit(code=1) from exc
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
    console.print(resp.answer, markup=False)
    for citation in resp.citations:
        section = citation["section"]
        console.print(
            f"[{citation['source_id']}] {section} · {citation['source_url']}", markup=False
        )


@app.command()
def benchmark(
    split: str = typer.Option("both", help="Evaluate dev, holdout, or both"),
    json_output: bool = typer.Option(False, "--json", help="Print per-question results as JSON"),
) -> None:
    """Compare graph retrieval and TF-IDF on the pinned evaluation questions."""
    import json

    from aerograph.evaluation.benchmark import (
        DEFAULT_BENCHMARK_PATH,
        HOLDOUT_BENCHMARK_PATH,
        BenchmarkRunner,
    )
    from aerograph.graph.store import get_graph_store

    paths = {"dev": DEFAULT_BENCHMARK_PATH, "holdout": HOLDOUT_BENCHMARK_PATH}
    if split not in {"dev", "holdout", "both"}:
        raise typer.BadParameter("Choose dev, holdout, or both.", param_hint="--split")
    store = get_graph_store(prefer_neo4j=False)
    selected = paths if split == "both" else {split: paths[split]}
    output = {}
    for name, path in selected.items():
        runner = BenchmarkRunner(store, path)
        results = runner.run()
        if json_output:
            output[name] = {key: result.to_dict() for key, result in results.items()}
        else:
            console.print(f"\n{name.capitalize()} split", markup=False)
            console.print(runner.format_markdown_table(results), markup=False, soft_wrap=True)
    if json_output:
        typer.echo(json.dumps(output, indent=2))


if __name__ == "__main__":
    app()
