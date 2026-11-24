"""Tests for the FastAPI backend."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from aerograph.api.main import app


@pytest.fixture
def client() -> TestClient:
    """Create a test client for the FastAPI app."""
    return TestClient(app)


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
        assert len(codes) == 29  # All CICTT codes
        code_values = {c["code"] for c in codes}
        assert "LOC-I" in code_values
        assert "CFIT" in code_values

    def test_list_hfacs_categories(self, client: TestClient) -> None:
        response = client.get("/api/v1/taxonomy/hfacs")
        assert response.status_code == 200
        categories = response.json()
        assert len(categories) == 19  # All HFACS categories


class TestQueryEndpoints:
    """Test Graph-RAG query endpoints."""

    def test_query_abstains_when_not_configured(self, client: TestClient) -> None:
        """System should abstain (fail-closed) when not configured."""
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

    def test_query_validation_short_question(self, client: TestClient) -> None:
        """Questions that are too short should be rejected."""
        response = client.post(
            "/api/v1/query",
            json={"question": "hi"},
        )
        assert response.status_code == 422  # Validation error


class TestInvestigationEndpoints:
    """Test investigation CRUD endpoints."""

    def test_list_investigations_empty(self, client: TestClient) -> None:
        response = client.get("/api/v1/investigations")
        assert response.status_code == 200
        assert response.json() == []

    def test_get_investigation_not_found(self, client: TestClient) -> None:
        response = client.get("/api/v1/investigations/NONEXISTENT")
        assert response.status_code == 404


class TestStatsEndpoint:
    """Test graph statistics endpoint."""

    def test_get_stats(self, client: TestClient) -> None:
        response = client.get("/api/v1/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_investigations" in data
        assert "total_incident_reports" in data


class TestIngestionEndpoints:
    """Test ingestion trigger endpoints."""

    def test_trigger_ingestion(self, client: TestClient) -> None:
        response = client.post("/api/v1/ingest/trigger?source=ntsb&start_year=2020&end_year=2023")
        assert response.status_code == 200
        assert response.json()["status"] == "accepted"
