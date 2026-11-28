"""FastAPI application for AeroGraph Graph-RAG query engine.

This is the main API server that provides:
1. Graph-RAG query endpoints with citation-grounded responses
2. Subgraph exploration and export
3. Data ingestion management
4. Health and status monitoring
"""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from neo4j.exceptions import DriverError, Neo4jError

from aerograph import __version__
from aerograph.api.routes import get_active_store
from aerograph.api.routes import router as api_router
from aerograph.graph.store import Neo4jGraphStore
from aerograph.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager — setup and teardown."""
    setup_logging()
    logger.info(f"Starting AeroGraph API v{__version__}")
    yield
    logger.info("Shutting down AeroGraph API")


app = FastAPI(
    title="AeroGraph API",
    description=(
        "Ontology-Grounded Aviation Safety Knowledge Graph & Graph-RAG Engine. "
        "Query aviation accident causality with citation-grounded, fail-closed responses."
    ),
    version=__version__,
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc",
)

# CORS middleware for the frontend explorer
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API routes
app.include_router(api_router, prefix="/api/v1")
EXPLORER_DIR = Path(__file__).resolve().parent / "explorer"
app.mount("/explorer/assets", StaticFiles(directory=EXPLORER_DIR), name="explorer-assets")


@app.get("/explorer", include_in_schema=False)
def explorer() -> FileResponse:
    return FileResponse(EXPLORER_DIR / "index.html")


@app.get("/", tags=["root"])
async def root() -> dict[str, str]:
    """Root endpoint with API information."""
    return {
        "name": "AeroGraph API",
        "version": __version__,
        "description": "Aviation Safety Knowledge Graph & Graph-RAG Engine",
        "docs": "/docs",
        "explorer": "/explorer",
    }


@app.get("/health", tags=["monitoring"])
async def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy", "version": __version__}


@app.get("/ready", tags=["monitoring"])
def readiness() -> dict[str, str]:
    """Report readiness only after the active graph is available."""
    try:
        store = get_active_store()
        if isinstance(store, Neo4jGraphStore) and not store.is_ready():
            raise HTTPException(status_code=503, detail="Graph initialization is pending.")
    except (RuntimeError, DriverError, Neo4jError) as exc:
        raise HTTPException(status_code=503, detail="Graph backend unavailable.") from exc
    return {"status": "ready"}
