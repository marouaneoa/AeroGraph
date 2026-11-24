"""AeroGraph configuration management.

Loads settings from environment variables and .env files using pydantic-settings pattern.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel, Field

# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Neo4jSettings(BaseModel):
    """Neo4j database connection settings."""

    uri: str = Field(default="bolt://localhost:7687", description="Neo4j Bolt URI")
    user: str = Field(default="neo4j", description="Neo4j username")
    password: str = Field(default="aerograph_dev", description="Neo4j password")
    database: str = Field(default="neo4j", description="Neo4j database name")


class LLMSettings(BaseModel):
    """LLM provider settings."""

    provider: str = Field(
        default="local",
        description="LLM provider: openai, anthropic, openai_compatible, or local",
    )
    model: str = Field(default="gpt-4o", description="Model name for extraction")
    api_key: str = Field(default="", description="API key for the LLM provider")
    base_url: str | None = Field(
        default=None, description="Optional base URL for local vLLM/Ollama OpenAI API"
    )
    temperature: float = Field(default=0.0, description="Sampling temperature")
    max_tokens: int = Field(default=4096, description="Max tokens per response")


class EmbeddingSettings(BaseModel):
    """Embedding model settings."""

    model_name: str = Field(
        default="all-MiniLM-L6-v2",
        description="Sentence-transformer model for embeddings",
    )
    dimension: int = Field(default=384, description="Embedding vector dimension")


class IngestionSettings(BaseModel):
    """Data ingestion configuration."""

    raw_data_dir: Path = Field(
        default=PROJECT_ROOT / "data" / "raw",
        description="Directory for raw data files",
    )
    processed_data_dir: Path = Field(
        default=PROJECT_ROOT / "data" / "processed",
        description="Directory for processed data files",
    )
    ntsb_start_year: int = Field(default=2010, description="NTSB data start year")
    ntsb_end_year: int = Field(default=2025, description="NTSB data end year")
    batch_size: int = Field(default=50, description="Batch size for ingestion")


class Settings(BaseModel):
    """Root application settings."""

    environment: str = Field(default="development", description="Runtime environment")
    log_level: str = Field(default="INFO", description="Logging level")
    neo4j: Neo4jSettings = Field(default_factory=Neo4jSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    ingestion: IngestionSettings = Field(default_factory=IngestionSettings)
    ontology_dir: Path = Field(
        default=PROJECT_ROOT / "ontology",
        description="Directory containing ontology files",
    )


@lru_cache
def get_settings() -> Settings:
    """Load and cache application settings from environment variables."""
    # Load from environment with prefix mapping
    neo4j = Neo4jSettings(
        uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        user=os.getenv("NEO4J_USER", "neo4j"),
        password=os.getenv("NEO4J_PASSWORD", "aerograph_dev"),
        database=os.getenv("NEO4J_DATABASE", "neo4j"),
    )
    openai_key = os.getenv("OPENAI_API_KEY", "")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    default_provider = "openai" if openai_key else ("anthropic" if anthropic_key else "local")

    llm = LLMSettings(
        provider=os.getenv("LLM_PROVIDER", default_provider),
        model=os.getenv("LLM_MODEL", "gpt-4o"),
        api_key=openai_key or anthropic_key,
        base_url=os.getenv("LLM_BASE_URL") or None,
        temperature=float(os.getenv("LLM_TEMPERATURE", "0.0")),
        max_tokens=int(os.getenv("LLM_MAX_TOKENS", "4096")),
    )
    embedding = EmbeddingSettings(
        model_name=os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2"),
    )

    return Settings(
        environment=os.getenv("ENVIRONMENT", "development"),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        neo4j=neo4j,
        llm=llm,
        embedding=embedding,
    )
