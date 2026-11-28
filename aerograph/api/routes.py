"""API route definitions for AeroGraph."""

from __future__ import annotations

from datetime import date
from functools import lru_cache
from threading import Lock
from typing import Annotated, Any, Literal

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from aerograph.graph.store import GraphStore, build_graph, get_graph_store
from aerograph.ingestion.corpus import read_corpus
from aerograph.models.domain import CICTTCode, DataSource, HFACSCategory, Severity, SourceSection
from aerograph.rag.engine import GraphRAGEngine, citation

router = APIRouter()

_CACHED_STORE: GraphStore | None = None
_BUILD_LOCK = Lock()
_STORE_LOCK = Lock()


def get_active_store() -> GraphStore:
    """Get or initialize the active GraphStore singleton."""
    global _CACHED_STORE
    with _STORE_LOCK:
        if _CACHED_STORE is None:
            _CACHED_STORE = get_graph_store(prefer_neo4j=True)
        return _CACHED_STORE


def get_rag_engine() -> GraphRAGEngine:
    return GraphRAGEngine(store=get_active_store())


def set_active_store(store: GraphStore | None) -> None:
    """Override active store (used in tests or after rebuild)."""
    global _CACHED_STORE
    with _STORE_LOCK:
        _CACHED_STORE = store


# =============================================================================
# Request / Response Schemas
# =============================================================================


class GraphRAGQuery(BaseModel):
    """Request schema for Graph-RAG queries."""

    question: str = Field(
        ...,
        description="Natural language question about aviation safety",
        min_length=5,
        max_length=500,
    )
    max_hops: int = Field(default=3, ge=1, le=5, description="Maximum graph traversal hops")
    include_evidence: bool = Field(
        default=True, deprecated=True, description="Answers always include source citations."
    )
    min_confidence: float = Field(
        default=0.25, ge=0.0, le=1.0, description="Minimum confidence threshold"
    )


class Citation(BaseModel):
    """A source citation supporting a claim."""

    source_id: str
    source_type: str
    section: str
    span_id: str
    source_url: str
    document_version: str
    page: int | None = None
    char_start: int
    char_end: int
    verbatim_quote: str
    confidence: float


class GraphRAGResponse(BaseModel):
    """Response schema for Graph-RAG queries."""

    answer: str = Field(..., description="Generated answer text")
    confidence: float = Field(..., description="Overall answer confidence")
    citations: list[Citation] = Field(
        default_factory=list, description="Supporting source citations"
    )
    causal_path: list[dict[str, Any]] = Field(
        default_factory=list, description="Causal chain nodes and edges"
    )
    abstention_reason: str | None = Field(
        None, description="Reason for abstention (fail-closed mode)"
    )
    related_reports: list[dict[str, Any]] = Field(default_factory=list)
    superseded_notes: list[str] = Field(default_factory=list)
    is_abstention: bool = Field(
        default=False, description="Whether the system abstained from answering"
    )


class InvestigationSummary(BaseModel):
    """Summary view of an NTSB investigation."""

    ntsb_id: str
    event_date: date
    location: str
    severity: str
    probable_cause_text: str | None = None
    report_url: str | None = None
    report_status: str | None = None
    occurrence_categories: list[str] = Field(default_factory=list)
    hfacs_factors: list[str] = Field(default_factory=list)


class GraphStatsResponse(BaseModel):
    """Graph database statistics."""

    total_investigations: int = 0
    total_incident_reports: int = 0
    total_aircraft: int = 0
    total_claims: int = 0
    total_evidence_spans: int = 0
    total_relationships: int = 0
    occurrence_distribution: dict[str, int] = Field(default_factory=dict)
    severity_distribution: dict[str, int] = Field(default_factory=dict)


# =============================================================================
# Query Endpoints
# =============================================================================


@router.post("/query", response_model=GraphRAGResponse, tags=["query"])
def graph_rag_query(request: GraphRAGQuery) -> GraphRAGResponse:
    """Execute a fail-closed Graph-RAG query with span-level citations."""
    engine = get_rag_engine()
    res = engine.query(
        question=request.question,
        max_hops=request.max_hops,
        min_confidence=request.min_confidence,
        require_evidence=True,
    )
    citations = [Citation(**c) for c in res.citations]
    return GraphRAGResponse(
        answer=res.answer,
        confidence=res.confidence,
        citations=citations,
        causal_path=res.causal_path,
        related_reports=res.related_reports,
        superseded_notes=res.superseded_notes,
        abstention_reason=res.abstention_reason,
        is_abstention=res.is_abstention,
    )


@router.get(
    "/query/causal-path",
    response_model=list[dict[str, Any]],
    tags=["query"],
)
def get_causal_path(
    occurrence_code: Annotated[CICTTCode, Query(description="CICTT occurrence code")],
    max_depth: Annotated[int, Query(ge=1, le=5, description="Max traversal depth")] = 3,
    source_id: Annotated[str | None, Query(description="Limit paths to this investigation")] = None,
) -> list[dict[str, Any]]:
    """Retrieve multi-hop HFACS causal paths leading to a CICTT occurrence category."""
    store = get_active_store()
    return store.get_causal_paths(occurrence_code.value, max_depth, source_id=source_id)


@router.get("/subgraph", tags=["query"])
def get_subgraph(
    center_id: Annotated[str | None, Query(description="NTSB ID or CICTT code")] = None,
    limit: Annotated[int, Query(ge=5, le=200, description="Max edges")] = 60,
) -> dict[str, Any]:
    """Export subgraph nodes and edges for interactive visualization."""
    store = get_active_store()
    return store.get_subgraph(center_id=center_id, limit=limit)


@lru_cache(maxsize=1)
def get_pinned_corpus() -> dict[str, tuple[DataSource, list[SourceSection]]]:
    return read_corpus()


@router.get("/evidence/{source_id}/{span_id}", tags=["query"])
def resolve_evidence(source_id: str, span_id: str) -> dict[str, Any]:
    """Resolve a citation against the normalized text for its pinned source version."""
    context = get_active_store().get_causal_context_for_docs([source_id], max_hops=0)
    record = get_pinned_corpus().get(source_id)
    for span in context["evidence_spans"]:
        if span["span_id"] != span_id or record is None or (item := citation(span)) is None:
            continue
        for section in record[1]:
            if (
                section.section == item["section"]
                and section.document_version == item["document_version"]
                and section.page == item["page"]
                and str(section.source_url) == item["source_url"]
                and section.text[item["char_start"] : item["char_end"]] == item["verbatim_quote"]
            ):
                return {
                    "citation": item,
                    "section_text": section.text,
                    "text_sha256": section.text_sha256,
                    "status": section.status,
                }
    raise HTTPException(status_code=404, detail="Evidence was not found in the pinned corpus.")


# =============================================================================
# Investigation Endpoints
# =============================================================================


@router.get(
    "/investigations",
    response_model=list[InvestigationSummary],
    tags=["investigations"],
)
def list_investigations(
    severity: Annotated[Severity | None, Query(description="Filter by severity")] = None,
    occurrence: Annotated[CICTTCode | None, Query(description="Filter by CICTT code")] = None,
    start_date: Annotated[date | None, Query(description="Start date filter")] = None,
    end_date: Annotated[date | None, Query(description="End date filter")] = None,
    limit: Annotated[int, Query(ge=1, le=500, description="Results limit")] = 50,
    offset: Annotated[int, Query(ge=0, description="Pagination offset")] = 0,
) -> list[InvestigationSummary]:
    """List investigations with optional filters."""
    store = get_active_store()
    rows = store.list_investigations(
        severity=severity,
        occurrence=occurrence,
        start_date=str(start_date) if start_date else None,
        end_date=str(end_date) if end_date else None,
        limit=limit,
        offset=offset,
    )
    return [
        InvestigationSummary(
            ntsb_id=r["ntsb_id"],
            event_date=date.fromisoformat(str(r["event_date"])[:10]),
            location=r["location"],
            severity=r["severity"],
            probable_cause_text=r.get("probable_cause_text"),
            report_url=r.get("report_url"),
            report_status=r.get("report_status"),
            occurrence_categories=r.get("occurrence_categories", []),
            hfacs_factors=r.get("hfacs_factors", []),
        )
        for r in rows
    ]


@router.get(
    "/investigations/{ntsb_id}",
    response_model=InvestigationSummary,
    tags=["investigations"],
)
def get_investigation(ntsb_id: str) -> InvestigationSummary:
    """Get a specific investigation by NTSB ID."""
    store = get_active_store()
    inv = store.get_investigation(ntsb_id)
    if not inv:
        raise HTTPException(
            status_code=404,
            detail=f"Investigation {ntsb_id} not found.",
        )
    return InvestigationSummary(
        ntsb_id=inv["ntsb_id"],
        event_date=date.fromisoformat(str(inv["event_date"])[:10]),
        location=inv["location"],
        severity=inv["severity"],
        probable_cause_text=inv.get("probable_cause_text"),
        report_url=inv.get("report_url"),
        report_status=inv.get("report_status"),
        occurrence_categories=inv.get("occurrence_categories", []),
        hfacs_factors=inv.get("hfacs_factors", []),
    )


# =============================================================================
# Taxonomy Endpoints
# =============================================================================


@router.get("/taxonomy/cictt", tags=["taxonomy"])
async def list_cictt_codes() -> list[dict[str, str]]:
    """List all CICTT occurrence category codes."""
    return [{"code": code.value, "name": code.name.replace("_", " ").title()} for code in CICTTCode]


@router.get("/taxonomy/hfacs", tags=["taxonomy"])
async def list_hfacs_categories() -> list[dict[str, str]]:
    """List all HFACS factor categories."""
    return [
        {"code": cat.value, "name": cat.name.replace("_", " ").title()} for cat in HFACSCategory
    ]


# =============================================================================
# Graph Stats & Ingestion Endpoints
# =============================================================================


@router.get("/stats", response_model=GraphStatsResponse, tags=["monitoring"])
def get_graph_stats() -> GraphStatsResponse:
    """Get knowledge graph statistics."""
    store = get_active_store()
    stats = store.get_stats()
    return GraphStatsResponse(**stats)


@router.post("/ingest/trigger", tags=["ingestion"])
def trigger_ingestion(
    source: Annotated[Literal["all", "ntsb", "asrs"], Query()] = "all",
    start_year: Annotated[int, Query(description="Start year for NTSB data")] = 2010,
    end_year: Annotated[int, Query(description="End year for NTSB data")] = 2025,
) -> dict[str, Any]:
    """Rebuild and refresh the knowledge graph from ingested sources."""
    if start_year > end_year:
        raise HTTPException(status_code=422, detail="Start year must be at or before end year.")
    with _BUILD_LOCK:
        store, stats = build_graph(get_active_store(), source, start_year, end_year)
        set_active_store(store)
    return {
        "status": "completed",
        "message": f"Rebuilt graph from '{source}' ({start_year}-{end_year})",
        "stats": stats,
    }
