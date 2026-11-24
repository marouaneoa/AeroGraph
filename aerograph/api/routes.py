"""API route definitions for AeroGraph."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Any

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field

from aerograph.models.domain import (
    CICTTCode,
    HFACSCategory,
    Severity,
)

router = APIRouter()


# =============================================================================
# Request / Response Schemas
# =============================================================================


class GraphRAGQuery(BaseModel):
    """Request schema for Graph-RAG queries."""

    question: str = Field(
        ...,
        description="Natural language question about aviation safety",
        min_length=5,
    )
    max_hops: int = Field(default=3, ge=1, le=5, description="Maximum graph traversal hops")
    include_evidence: bool = Field(default=True, description="Include source citations in response")
    min_confidence: float = Field(
        default=0.7, ge=0.0, le=1.0, description="Minimum confidence threshold"
    )


class Citation(BaseModel):
    """A source citation supporting a claim."""

    source_id: str
    source_type: str
    section: str | None = None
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
async def graph_rag_query(request: GraphRAGQuery) -> GraphRAGResponse:
    """Execute a Graph-RAG query against the aviation safety knowledge graph.

    Combines vector similarity search over narrative spans with multi-hop
    graph traversal to generate citation-grounded answers.

    If insufficient evidence exists or conflicting claims are found,
    the system returns an explicit abstention (fail-closed mode).
    """
    # TODO: Wire up the actual Graph-RAG pipeline
    # For now, return a placeholder response indicating the system is not yet ready
    return GraphRAGResponse(
        answer="",
        confidence=0.0,
        citations=[],
        causal_path=[],
        is_abstention=True,
        abstention_reason=(
            "Graph-RAG pipeline is not yet configured. "
            "Please ingest data and configure the LLM provider first."
        ),
    )


@router.get(
    "/query/causal-path",
    response_model=list[dict[str, Any]],
    tags=["query"],
)
async def get_causal_path(
    occurrence_code: Annotated[CICTTCode, Query(description="CICTT occurrence code")],
    max_depth: Annotated[int, Query(ge=1, le=5, description="Max traversal depth")] = 3,
) -> list[dict[str, Any]]:
    """Retrieve causal paths leading to a specific occurrence category.

    Traverses HFACS ENABLES chains and CONTRIBUTED_TO relationships
    to build multi-hop causal explanations.
    """
    # TODO: Implement Cypher-based causal path traversal
    return [
        {
            "note": "Causal path traversal not yet implemented",
            "target_code": occurrence_code.value,
            "max_depth": max_depth,
        }
    ]


# =============================================================================
# Investigation Endpoints
# =============================================================================


@router.get(
    "/investigations",
    response_model=list[InvestigationSummary],
    tags=["investigations"],
)
async def list_investigations(
    severity: Annotated[Severity | None, Query(description="Filter by severity")] = None,
    occurrence: Annotated[CICTTCode | None, Query(description="Filter by CICTT code")] = None,
    start_date: Annotated[date | None, Query(description="Start date filter")] = None,
    end_date: Annotated[date | None, Query(description="End date filter")] = None,
    limit: Annotated[int, Query(ge=1, le=500, description="Results limit")] = 50,
    offset: Annotated[int, Query(ge=0, description="Pagination offset")] = 0,
) -> list[InvestigationSummary]:
    """List investigations with optional filters."""
    # TODO: Wire up Neo4j query
    return []


@router.get(
    "/investigations/{ntsb_id}",
    response_model=InvestigationSummary,
    tags=["investigations"],
)
async def get_investigation(ntsb_id: str) -> InvestigationSummary:
    """Get a specific investigation by NTSB ID."""
    # TODO: Wire up Neo4j query
    raise HTTPException(
        status_code=404,
        detail=f"Investigation {ntsb_id} not found. Database may not be populated.",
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
# Graph Stats Endpoints
# =============================================================================


@router.get("/stats", response_model=GraphStatsResponse, tags=["monitoring"])
async def get_graph_stats() -> GraphStatsResponse:
    """Get knowledge graph statistics."""
    # TODO: Wire up Neo4j aggregate queries
    return GraphStatsResponse()


# =============================================================================
# Ingestion Endpoints
# =============================================================================


@router.post("/ingest/trigger", tags=["ingestion"])
async def trigger_ingestion(
    source: Annotated[str, Query(description="Data source: 'ntsb', 'asrs', or 'all'")] = "all",
    start_year: Annotated[int, Query(description="Start year for NTSB data")] = 2010,
    end_year: Annotated[int, Query(description="End year for NTSB data")] = 2025,
) -> dict[str, str]:
    """Trigger data ingestion from specified sources.

    Note: This is a placeholder. In production, this would be a
    background task managed by a task queue.
    """
    return {
        "status": "accepted",
        "message": f"Ingestion from '{source}' queued for years {start_year}-{end_year}",
        "note": "Background ingestion not yet implemented",
    }
