"""Tests for AeroGraph configuration module."""

from __future__ import annotations

from aerograph.config import Settings, Neo4jSettings, LLMSettings, get_settings


class TestSettings:
    """Test suite for Settings configuration."""

    def test_default_settings(self) -> None:
        """Test that default settings are created correctly."""
        settings = Settings()
        assert settings.environment == "development"
        assert settings.log_level == "INFO"
        assert settings.neo4j.uri == "bolt://localhost:7687"
        assert settings.neo4j.user == "neo4j"

    def test_neo4j_settings(self) -> None:
        """Test Neo4j settings with custom values."""
        neo4j = Neo4jSettings(uri="bolt://custom:7687", user="admin", password="secret")
        assert neo4j.uri == "bolt://custom:7687"
        assert neo4j.user == "admin"
        assert neo4j.password == "secret"

    def test_llm_settings_defaults(self) -> None:
        """Test LLM settings defaults."""
        llm = LLMSettings()
        assert llm.provider == "openai"
        assert llm.model == "gpt-4o"
        assert llm.temperature == 0.0

    def test_settings_ontology_dir(self) -> None:
        """Test that ontology directory path is set."""
        settings = Settings()
        assert settings.ontology_dir.name == "ontology"

    def test_settings_ingestion_years(self) -> None:
        """Test default ingestion year range."""
        settings = Settings()
        assert settings.ingestion.ntsb_start_year == 2010
        assert settings.ingestion.ntsb_end_year == 2025
