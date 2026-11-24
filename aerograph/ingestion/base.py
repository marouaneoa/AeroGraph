"""Base ingestion client with shared functionality."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from aerograph.config import get_settings
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)


class BaseIngestor(ABC):
    """Abstract base class for data source ingestors.

    Provides common functionality for downloading, caching, and
    parsing aviation safety data from various sources.
    """

    def __init__(self, raw_data_dir: Path | None = None) -> None:
        settings = get_settings()
        self.raw_data_dir = raw_data_dir or settings.ingestion.raw_data_dir
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def fetch(self, **kwargs: Any) -> list[dict[str, Any]]:
        """Fetch raw data from the source.

        Returns:
            List of raw records as dictionaries.
        """
        ...

    @abstractmethod
    def parse(self, raw_records: list[dict[str, Any]]) -> list[Any]:
        """Parse raw records into domain model instances.

        Args:
            raw_records: List of raw data dictionaries.

        Returns:
            List of parsed domain model instances.
        """
        ...

    def save_raw(self, records: list[dict[str, Any]], filename: str) -> Path:
        """Save raw records to a JSON file for reproducibility.

        Args:
            records: List of raw records.
            filename: Output filename.

        Returns:
            Path to the saved file.
        """
        filepath = self.raw_data_dir / filename
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(records, f, indent=2, default=str, ensure_ascii=False)
        logger.info(f"Saved {len(records)} raw records to {filepath}")
        return filepath

    def load_raw(self, filename: str) -> list[dict[str, Any]]:
        """Load previously saved raw records.

        Args:
            filename: Input filename.

        Returns:
            List of raw records.
        """
        filepath = self.raw_data_dir / filename
        if not filepath.exists():
            logger.warning(f"Raw data file not found: {filepath}")
            return []
        with open(filepath, encoding="utf-8") as f:
            records: list[dict[str, Any]] = json.load(f)
        logger.info(f"Loaded {len(records)} raw records from {filepath}")
        return records
