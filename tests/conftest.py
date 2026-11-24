"""Test configuration and fixtures for AeroGraph."""

from __future__ import annotations

import pytest

from aerograph.config import EmbeddingSettings, LLMSettings, Neo4jSettings, Settings


@pytest.fixture
def test_settings() -> Settings:
    """Provide test settings that don't require external services."""
    return Settings(
        environment="test",
        log_level="DEBUG",
        neo4j=Neo4jSettings(
            uri="bolt://localhost:7687",
            user="neo4j",
            password="test_password",
        ),
        llm=LLMSettings(
            provider="openai",
            model="gpt-4o-mini",
            api_key="test-key",
        ),
        embedding=EmbeddingSettings(
            model_name="all-MiniLM-L6-v2",
        ),
    )
