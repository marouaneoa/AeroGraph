"""Exercise the same portfolio queries against local and live Neo4j storage."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from aerograph.api.main import app
from aerograph.api.routes import set_active_store
from aerograph.config import Neo4jSettings
from aerograph.graph.client import GraphClient
from aerograph.graph.store import Neo4jGraphStore, build_and_populate_local_graph
from aerograph.rag.engine import GraphRAGEngine


@pytest.mark.integration
def test_live_backend_parity_and_atomic_init(tmp_path: Path) -> None:
    uri = os.getenv("TEST_NEO4J_URI")
    if not uri:
        pytest.skip("Set TEST_NEO4J_URI to a disposable Neo4j database.")
    client = GraphClient(
        Neo4jSettings(
            uri=uri,
            user=os.getenv("TEST_NEO4J_USER", "neo4j"),
            password=os.getenv("TEST_NEO4J_PASSWORD", "aerograph_dev"),
        )
    )
    local, _ = build_and_populate_local_graph(tmp_path / "local.json")
    neo = Neo4jGraphStore(client)
    case = "DCA23FA149"
    revision_case = "DCA24MA063"
    questions = [
        f"Show reviewed causal paths for {case}.",
        f"What caused {revision_case}?",
        f"Compare preliminary and final reports for {revision_case}.",
        f"List related ASRS reports for {case}.",
        "What did ASRS 2093064 report?",
        "What caused DCA99MA999?",
    ]
    try:
        assert client.verify_connectivity()
        neo.replace(local)
        neo.replace(local)
        assert neo.is_ready()
        assert neo.get_stats() == local.get_stats()
        assert neo.get_causal_paths("RI", source_id=case) == local.get_causal_paths(
            "RI", source_id=case
        )
        assert neo.get_subgraph(case) == local.get_subgraph(case)
        assert neo.get_investigation(revision_case) == local.get_investigation(revision_case)
        for question in questions:
            assert GraphRAGEngine(neo).query(question) == GraphRAGEngine(local).query(question)

        local._add_edge("Investigation", case, "INVALID", "Investigation", revision_case)
        with pytest.raises(ValueError, match="Unsupported graph relationship"):
            neo.replace(local)
        assert neo.get_stats()["total_investigations"] == 11
        assert GraphRAGEngine(neo).query(questions[0]).causal_path

        set_active_store(neo)
        with TestClient(app) as api:
            assert api.get("/ready").json() == {"status": "ready"}
            result = api.post("/api/v1/query", json={"question": questions[0]}).json()
            first = result["citations"][0]
            item = api.get(f"/api/v1/evidence/{case}/{first['span_id']}").json()
            assert (
                item["section_text"][first["char_start"] : first["char_end"]]
                == first["verbatim_quote"]
            )
            update = api.post("/api/v1/ingest/trigger?source=asrs")
            assert update.status_code == 200
            assert api.get("/api/v1/stats").json()["total_investigations"] == 0
            assert neo.get_stats()["total_incident_reports"] == 60
    finally:
        set_active_store(None)
        client.close()
