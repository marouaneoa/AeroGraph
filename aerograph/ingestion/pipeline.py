"""Data ingestion pipeline orchestrator.

Coordinates the ingestion of aviation safety data from NTSB CAROL,
NASA ASRS Report Sets, and curated reproducible sample datasets.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aerograph.config import RESOURCE_ROOT, get_settings
from aerograph.ingestion.asrs import ASRSIngestor, ASRSRecordBundle
from aerograph.ingestion.ntsb import NTSBIngestor, NTSBRecordBundle
from aerograph.models.domain import IncidentReport, Investigation
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)

SAMPLES_DIR = RESOURCE_ROOT / "data" / "samples"


@dataclass
class IngestionResult:
    """Result container for the ingestion pipeline."""

    investigations: list[Investigation] = field(default_factory=list)
    incident_reports: list[IncidentReport] = field(default_factory=list)
    ntsb_bundles: list[NTSBRecordBundle] = field(default_factory=list)
    asrs_bundles: list[ASRSRecordBundle] = field(default_factory=list)
    ntsb_count: int = 0
    asrs_count: int = 0
    errors: list[str] = field(default_factory=list)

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


class IngestionPipeline:
    """Orchestrates data ingestion from all supported sources.

    Lookup priority per source:
    1. Raw files in `data/raw/{ntsb,asrs}/` (JSON, CSV, PDF)
    2. Live fetch from NTSB CAROL API or ASRS Report Set downloads (if requested)
    3. Legacy sample fixtures in `data/samples/` as fallback
    """

    def __init__(self, samples_dir: Path | None = None) -> None:
        settings = get_settings()
        self.ntsb = NTSBIngestor(settings.ingestion.raw_data_dir)
        self.asrs = ASRSIngestor(settings.ingestion.raw_data_dir)
        self.processed_dir = settings.ingestion.processed_data_dir
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.samples_dir = samples_dir or SAMPLES_DIR

    def run(
        self,
        sources: list[str] | None = None,
        start_year: int = 2010,
        end_year: int = 2025,
        use_samples: bool = True,
        fetch_remote: bool = False,
        asrs_topics: list[str] | None = None,
    ) -> IngestionResult:
        """Run the full ingestion pipeline."""
        sources = sources or ["ntsb", "asrs"]
        result = IngestionResult()

        logger.info(f"Starting ingestion pipeline for sources: {sources}")

        if "ntsb" in sources:
            try:
                bundles = self._ingest_ntsb(
                    start_year=start_year,
                    end_year=end_year,
                    use_samples=use_samples,
                    fetch_remote=fetch_remote,
                )
                result.ntsb_bundles = bundles
                result.investigations = [b.investigation for b in bundles]
                result.ntsb_count = len(bundles)
                logger.info(f"NTSB ingestion complete: {len(bundles)} investigations")
            except Exception as e:
                logger.error(f"NTSB ingestion failed: {e}")
                result.errors.append(f"NTSB: {e}")

        if "asrs" in sources:
            try:
                bundles_asrs = self._ingest_asrs(
                    use_samples=use_samples,
                    fetch_remote=fetch_remote,
                    topics=asrs_topics,
                )
                result.asrs_bundles = bundles_asrs
                result.incident_reports = [b.report for b in bundles_asrs]
                result.asrs_count = len(bundles_asrs)
                logger.info(f"ASRS ingestion complete: {len(bundles_asrs)} reports")
            except Exception as e:
                logger.error(f"ASRS ingestion failed: {e}")
                result.errors.append(f"ASRS: {e}")

        self._save_processed(result)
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
        use_samples: bool,
        fetch_remote: bool,
    ) -> list[NTSBRecordBundle]:
        """Ingest NTSB data from raw files, curated samples, or remote CAROL API."""
        raw_records: list[dict[str, Any]] = []

        # 1. Check raw JSON or CSV files
        ntsb_raw_dir = self.ntsb.raw_data_dir / "ntsb"
        for json_file in sorted(ntsb_raw_dir.glob("*.json")):
            raw_records.extend(self.ntsb.parse_json_file(json_file))
        for csv_file in sorted(ntsb_raw_dir.glob("*.csv")):
            raw_records.extend(self.ntsb.parse_csv(csv_file))

        # 2. Fetch remotely if requested
        if not raw_records and fetch_remote:
            raw_records = self.ntsb.fetch(start_year=start_year, end_year=end_year)

        # 3. Fallback to curated sample dataset
        sample_file = self.samples_dir / "ntsb_investigations.json"
        if not raw_records and use_samples and sample_file.exists():
            logger.info(f"Loading curated NTSB sample dataset from {sample_file}")
            raw_records = self.ntsb.parse_json_file(sample_file)

        bundles = self.ntsb.parse_bundles(raw_records)
        return [
            bundle
            for bundle in bundles
            if start_year <= bundle.investigation.event_date.year <= end_year
        ]

    def _ingest_asrs(
        self,
        use_samples: bool,
        fetch_remote: bool,
        topics: list[str] | None,
    ) -> list[ASRSRecordBundle]:
        """Ingest ASRS data from raw files, remote PDFs, or curated samples."""
        raw_records = self.asrs.fetch(topics=topics if fetch_remote else None)

        sample_file = self.samples_dir / "asrs_incidents.json"
        if not raw_records and use_samples and sample_file.exists():
            logger.info(f"Loading curated ASRS sample dataset from {sample_file}")
            raw_records = self.asrs._parse_json(sample_file)

        return self.asrs.parse_bundles(raw_records)

    def _save_processed(self, result: IngestionResult) -> None:
        """Persist parsed records to data/processed/ for downstream pipeline stages."""
        if result.investigations:
            inv_path = self.processed_dir / "investigations.json"
            with open(inv_path, "w", encoding="utf-8") as f:
                json.dump(
                    [inv.model_dump(mode="json") for inv in result.investigations],
                    f,
                    indent=2,
                )

        if result.incident_reports:
            asrs_path = self.processed_dir / "incident_reports.json"
            with open(asrs_path, "w", encoding="utf-8") as f:
                json.dump(
                    [rep.model_dump(mode="json") for rep in result.incident_reports],
                    f,
                    indent=2,
                )

    def ingest_from_csv(self, csv_path: Path, source: str = "ntsb") -> int:
        """Ingest data from a specific CSV file."""
        if source == "ntsb":
            raw_records = self.ntsb.parse_csv(csv_path)
            return len(self.ntsb.parse(raw_records))
        if source == "asrs":
            raw_records = self.asrs._parse_csv(csv_path)
            return len(self.asrs.parse(raw_records))
        raise ValueError(f"Unknown source: {source}")
