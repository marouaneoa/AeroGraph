"""Tests for the FastAPI backend."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from aerograph.api.main import app
from aerograph.api.routes import set_active_store
from aerograph.graph.store import LocalGraphStore, build_and_populate_local_graph


@pytest.fixture(scope="module")
def populated_store(tmp_path_factory: pytest.TempPathFactory) -> LocalGraphStore:
    path = tmp_path_factory.mktemp("api-graph") / "kg.json"
    store, _ = build_and_populate_local_graph(path)
    return store


@pytest.fixture
def client(populated_store: LocalGraphStore) -> Iterator[TestClient]:
    set_active_store(populated_store)
    with TestClient(app) as test_client:
        yield test_client
    set_active_store(None)


class TestRootEndpoints:
    """Test root and health endpoints."""

    def test_root(self, client: TestClient) -> None:
        response = client.get("/")
        assert response.status_code == 200
        data = response.json()
        assert data["name"] == "AeroGraph API"
        assert "version" in data

    def test_health(self, client: TestClient) -> None:
        response = client.get("/health")
        assert response.status_code == 200
        assert response.json()["status"] == "healthy"


class TestTaxonomyEndpoints:
    """Test taxonomy listing endpoints."""

    def test_list_cictt_codes(self, client: TestClient) -> None:
        response = client.get("/api/v1/taxonomy/cictt")
        assert response.status_code == 200
        codes = response.json()
        assert len(codes) == 29
        code_values = {c["code"] for c in codes}
        assert "LOC-I" in code_values
        assert "CFIT" in code_values

    def test_list_hfacs_categories(self, client: TestClient) -> None:
        response = client.get("/api/v1/taxonomy/hfacs")
        assert response.status_code == 200
        categories = response.json()
        assert len(categories) == 19


class TestQueryEndpoints:
    """Test Graph-RAG query endpoints."""

    def test_query_abstains_when_empty_graph(self, client: TestClient) -> None:
        """System must abstain (fail-closed) when graph has no supporting evidence."""
        set_active_store(LocalGraphStore())
        response = client.post(
            "/api/v1/query",
            json={
                "question": "What are the common causes of LOC-I accidents?",
                "max_hops": 3,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_abstention"] is True
        assert data["abstention_reason"] is not None

    def test_query_returns_citations_when_populated(self, client: TestClient) -> None:
        """Populated graph returns a citation that resolves to the pinned source."""
        response = client.post(
            "/api/v1/query",
            json={
                "question": ("What caused DCA24MA063?"),
                "max_hops": 3,
            },
        )
        assert response.status_code == 200
        data = response.json()
        assert data["is_abstention"] is False
        assert len(data["citations"]) >= 1
        citation = data["citations"][0]
        assert citation["source_id"] == "DCA24MA063"
        evidence = client.get(f"/api/v1/evidence/DCA24MA063/{citation['span_id']}").json()
        assert evidence["citation"] == citation
        assert (
            evidence["section_text"][citation["char_start"] : citation["char_end"]]
            == citation["verbatim_quote"]
        )

    def test_query_abstains_on_unanswerable_question(self, client: TestClient) -> None:
        """Out-of-scope question triggers fail-closed abstention."""
        response = client.post(
            "/api/v1/query",
            json={"question": "What caused the 2099 Mars Orbital Shuttle crash?"},
        )
        assert response.status_code == 200
        assert response.json()["is_abstention"] is True

    def test_query_validation_short_question(self, client: TestClient) -> None:
        """Questions that are too short should be rejected."""
        response = client.post(
            "/api/v1/query",
            json={"question": "hi"},
        )
        assert response.status_code == 422

    def test_get_causal_path(self, client: TestClient) -> None:
        response = client.get("/api/v1/query/causal-path?occurrence_code=LOC-I&max_depth=3")
        assert response.status_code == 200
        paths = response.json()
        assert isinstance(paths, list)
        assert len(paths) >= 1


class TestInvestigationEndpoints:
    """Test investigation CRUD endpoints."""

    def test_list_investigations_empty_store(self, client: TestClient) -> None:
        set_active_store(LocalGraphStore())
        response = client.get("/api/v1/investigations")
        assert response.status_code == 200
        assert response.json() == []

    def test_get_investigation_found_and_not_found(self, client: TestClient) -> None:
        resp_ok = client.get("/api/v1/investigations/DCA24MA063")
        assert resp_ok.status_code == 200
        assert resp_ok.json()["ntsb_id"] == "DCA24MA063"

        resp_missing = client.get("/api/v1/investigations/NONEXISTENT")
        assert resp_missing.status_code == 404


class TestStatsEndpoint:
    """Test graph statistics endpoint."""

    def test_get_stats(self, client: TestClient) -> None:
        response = client.get("/api/v1/stats")
        assert response.status_code == 200
        data = response.json()
        assert data["total_investigations"] == 11
        assert data["total_incident_reports"] >= 60


class TestIngestionEndpoints:
    """Test ingestion trigger endpoints."""

    def test_trigger_ingestion(self, client: TestClient) -> None:
        response = client.post("/api/v1/ingest/trigger?source=ntsb&start_year=2020&end_year=2023")
        assert response.status_code == 200
        assert response.json()["status"] == "completed"
        stats = response.json()["stats"]
        assert stats["total_incident_reports"] == 0
        assert stats["total_investigations"] == 2
        assert client.get("/api/v1/investigations/DCA24MA063").status_code == 404


def test_explorer_and_readiness(client: TestClient) -> None:
    assert client.get("/ready").json() == {"status": "ready"}
    page = client.get("/explorer")
    assert page.status_code == 200
    assert "Aviation safety explorer" in page.text
    assert client.get("/explorer/assets/vendor/cytoscape.min.js").status_code == 200
