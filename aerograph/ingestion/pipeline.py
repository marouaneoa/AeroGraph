"""Data ingestion pipeline orchestrator.

Coordinates the ingestion of aviation safety data from multiple sources
(NTSB, ASRS, BEA) through a unified pipeline.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from aerograph.config import get_settings
from aerograph.ingestion.ntsb import NTSBIngestor
from aerograph.ingestion.asrs import ASRSIngestor
from aerograph.models.domain import DataSource, Investigation, IncidentReport
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)


class IngestionPipeline:
    """Orchestrates data ingestion from all supported sources.

    This pipeline:
    1. Fetches raw data from NTSB and ASRS sources
    2. Parses raw data into domain model instances
    3. Optionally validates against SHACL shapes
    4. Stores parsed data for downstream extraction
    """

    def __init__(self) -> None:
        settings = get_settings()
        self.ntsb = NTSBIngestor(settings.ingestion.raw_data_dir)
        self.asrs = ASRSIngestor(settings.ingestion.raw_data_dir)
        self.processed_dir = settings.ingestion.processed_data_dir
        self.processed_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        sources: list[str] | None = None,
        start_year: int = 2010,
        end_year: int = 2025,
    ) -> IngestionResult:
        """Run the full ingestion pipeline.

        Args:
            sources: List of sources to ingest ("ntsb", "asrs", or both).
                     Defaults to all sources.
            start_year: Start year for NTSB data.
            end_year: End year for NTSB data.

        Returns:
            IngestionResult with counts and any errors.
        """
        sources = sources or ["ntsb", "asrs"]
        result = IngestionResult()

        logger.info(f"Starting ingestion pipeline for sources: {sources}")

        if "ntsb" in sources:
            try:
                ntsb_result = self._ingest_ntsb(start_year, end_year)
                result.investigations = ntsb_result
                result.ntsb_count = len(ntsb_result)
                logger.info(f"NTSB ingestion complete: {len(ntsb_result)} investigations")
            except Exception as e:
                logger.error(f"NTSB ingestion failed: {e}")
                result.errors.append(f"NTSB: {e}")

        if "asrs" in sources:
            try:
                asrs_result = self._ingest_asrs()
                result.incident_reports = asrs_result
                result.asrs_count = len(asrs_result)
                logger.info(f"ASRS ingestion complete: {len(asrs_result)} reports")
            except Exception as e:
                logger.error(f"ASRS ingestion failed: {e}")
                result.errors.append(f"ASRS: {e}")

        logger.info(
            f"Ingestion pipeline complete: "
            f"{result.ntsb_count} NTSB + {result.asrs_count} ASRS records. "
            f"Errors: {len(result.errors)}"
        )
        return result

    def _ingest_ntsb(
        self,
        start_year: int,
        end_year: int,
    ) -> list[Investigation]:
        """Ingest NTSB data."""
        # First try to load from cached raw data
        cached_file = f"ntsb/ntsb_{start_year}_{end_year}_parts_121_135.json"
        raw_records = self.ntsb.load_raw(cached_file)

        if not raw_records:
            # Check for any CSV files from bulk download
            csv_files = list((self.ntsb.raw_data_dir / "ntsb").glob("*.csv"))
            if csv_files:
                logger.info(f"Found {len(csv_files)} NTSB CSV file(s)")
                for csv_file in csv_files:
                    raw_records.extend(self.ntsb.parse_csv(csv_file))
            else:
                # Fetch from API
                raw_records = self.ntsb.fetch(
                    start_year=start_year,
                    end_year=end_year,
                )

        return self.ntsb.parse(raw_records)

    def _ingest_asrs(self) -> list[IncidentReport]:
        """Ingest ASRS data."""
        raw_records = self.asrs.fetch()

        # Also check for PDF report sets
        pdf_files = list((self.asrs.raw_data_dir / "asrs").glob("*.pdf"))
        for pdf_file in pdf_files:
            pdf_records = self.asrs.parse_pdf_report_set(pdf_file)
            raw_records.extend(pdf_records)

        return self.asrs.parse(raw_records)

    def ingest_from_csv(self, csv_path: Path, source: str = "ntsb") -> int:
        """Ingest data from a specific CSV file.

        Args:
            csv_path: Path to the CSV file.
            source: Data source type ("ntsb" or "asrs").

        Returns:
            Number of records ingested.
        """
        if source == "ntsb":
            raw_records = self.ntsb.parse_csv(csv_path)
            investigations = self.ntsb.parse(raw_records)
            return len(investigations)
        elif source == "asrs":
            raw_records = self.asrs._parse_csv(csv_path)
            reports = self.asrs.parse(raw_records)
            return len(reports)
        else:
            raise ValueError(f"Unknown source: {source}")


class IngestionResult:
    """Result container for the ingestion pipeline."""

    def __init__(self) -> None:
        self.investigations: list[Investigation] = []
        self.incident_reports: list[IncidentReport] = []
        self.ntsb_count: int = 0
        self.asrs_count: int = 0
        self.errors: list[str] = []

    @property
    def total_count(self) -> int:
        return self.ntsb_count + self.asrs_count

    @property
    def has_errors(self) -> bool:
        return len(self.errors) > 0

    def __repr__(self) -> str:
        return (
            f"IngestionResult(ntsb={self.ntsb_count}, asrs={self.asrs_count}, "
            f"errors={len(self.errors)})"
        )
