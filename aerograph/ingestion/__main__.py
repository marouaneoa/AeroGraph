"""Entry point for `python -m aerograph.ingestion`."""

import typer

from aerograph.cli import ingest

if __name__ == "__main__":
    typer.run(ingest)
