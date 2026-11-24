"""NASA ASRS data ingestion from the Aviation Safety Reporting System.

Supports:
1. Parsing ASRS Report Sets (curated PDF collections)
2. Parsing ASRS database exports (CSV)
3. Converting to AeroGraph IncidentReport domain models
"""

from __future__ import annotations

import csv
from datetime import date, datetime
from pathlib import Path
from typing import Any

from aerograph.ingestion.base import BaseIngestor
from aerograph.models.domain import IncidentReport
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)


class ASRSIngestor(BaseIngestor):
    """Ingests NASA ASRS near-miss and incident report data.

    The ASRS database (https://asrs.arc.nasa.gov/search/database.html)
    contains 2M+ voluntary, de-identified incident narratives from
    pilots, ATC, and maintenance personnel.

    Supports two data formats:
    1. Report Sets: Pre-screened topic PDFs (50 records each)
    2. Database Exports: CSV batch downloads from the online query tool
    """

    def __init__(self, raw_data_dir: Path | None = None) -> None:
        super().__init__(raw_data_dir)
        self.asrs_dir = self.raw_data_dir / "asrs"
        self.asrs_dir.mkdir(parents=True, exist_ok=True)

    def fetch(self, **kwargs: Any) -> list[dict[str, Any]]:
        """Fetch ASRS data.

        Note: ASRS does not provide a public REST API for bulk downloads.
        Data must be manually exported from the database search tool or
        downloaded as Report Sets. This method looks for locally available
        CSV exports.

        Returns:
            List of raw ASRS records.
        """
        all_records: list[dict[str, Any]] = []

        # Look for CSV exports in the ASRS data directory
        csv_files = list(self.asrs_dir.glob("*.csv"))
        for csv_file in csv_files:
            records = self._parse_csv(csv_file)
            all_records.extend(records)
            logger.info(f"Loaded {len(records)} records from {csv_file.name}")

        if not csv_files:
            logger.warning(
                "No ASRS CSV files found. Download from: "
                "https://asrs.arc.nasa.gov/search/database.html"
            )

        return all_records

    def _parse_csv(self, csv_path: Path) -> list[dict[str, Any]]:
        """Parse an ASRS database export CSV file.

        Args:
            csv_path: Path to the CSV file.

        Returns:
            List of raw records.
        """
        records = []
        try:
            with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    records.append(dict(row))
        except Exception as e:
            logger.error(f"Error parsing ASRS CSV {csv_path}: {e}")
        return records

    def parse_pdf_report_set(self, pdf_path: Path) -> list[dict[str, Any]]:
        """Parse an ASRS Report Set PDF into individual reports.

        ASRS Report Sets are curated collections of 50 reports on specific
        topics (e.g., Mode Confusion, Runway Incursions, Maintenance HF).

        Args:
            pdf_path: Path to the Report Set PDF.

        Returns:
            List of parsed report records.
        """
        try:
            import pdfplumber
        except ImportError:
            logger.error("pdfplumber is required for PDF parsing: pip install pdfplumber")
            return []

        records = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                current_report: dict[str, Any] = {}
                current_text = ""

                for page in pdf.pages:
                    text = page.extract_text() or ""
                    lines = text.split("\n")

                    for line in lines:
                        line = line.strip()

                        # Detect report boundary (ACN number pattern)
                        if self._is_acn_line(line):
                            # Save previous report
                            if current_report and current_text:
                                current_report["narrative"] = current_text.strip()
                                records.append(current_report)

                            # Start new report
                            acn = self._extract_acn(line)
                            current_report = {"acn": acn}
                            current_text = ""

                        elif "Synopsis:" in line or "SYNOPSIS:" in line:
                            # Mark the start of synopsis section
                            current_report["synopsis_start"] = True
                            synopsis_text = line.split(":", 1)[-1].strip()
                            if synopsis_text:
                                current_report["synopsis"] = synopsis_text

                        elif "Primary Problem:" in line:
                            current_report["primary_problem"] = (
                                line.split(":", 1)[-1].strip()
                            )

                        elif "Reporter:" in line:
                            current_report["reporter_type"] = (
                                line.split(":", 1)[-1].strip()
                            )

                        else:
                            current_text += line + " "

                # Don't forget the last report
                if current_report and current_text:
                    current_report["narrative"] = current_text.strip()
                    records.append(current_report)

            logger.info(
                f"Parsed {len(records)} reports from PDF: {pdf_path.name}"
            )
        except Exception as e:
            logger.error(f"Error parsing ASRS PDF {pdf_path}: {e}")

        return records

    def parse(self, raw_records: list[dict[str, Any]]) -> list[IncidentReport]:
        """Parse raw ASRS records into IncidentReport domain models.

        Args:
            raw_records: List of raw ASRS data dictionaries.

        Returns:
            List of IncidentReport instances.
        """
        reports = []
        for record in raw_records:
            try:
                report = self._parse_record(record)
                if report:
                    reports.append(report)
            except Exception as e:
                acn = record.get("acn", record.get("ACN", "unknown"))
                logger.warning(f"Failed to parse ASRS record {acn}: {e}")

        logger.info(
            f"Parsed {len(reports)} incident reports "
            f"from {len(raw_records)} raw records"
        )
        return reports

    def _parse_record(self, record: dict[str, Any]) -> IncidentReport | None:
        """Parse a single ASRS record into an IncidentReport model."""
        # Handle different field naming conventions
        acn = (
            record.get("acn")
            or record.get("ACN")
            or record.get("Accession Number")
        )
        if not acn:
            return None

        synopsis = (
            record.get("synopsis")
            or record.get("Synopsis")
            or record.get("Report Synopsis")
            or ""
        )
        if not synopsis:
            # Try to extract from narrative
            narrative = record.get("narrative", record.get("Narrative", ""))
            synopsis = narrative[:200] + "..." if len(narrative) > 200 else narrative

        if not synopsis:
            return None

        # Parse date
        report_date = self._parse_date(
            record.get("Date", record.get("date", record.get("Event Date")))
        )

        narrative = (
            record.get("narrative")
            or record.get("Narrative")
            or record.get("Report Narrative")
        )

        primary_problem = (
            record.get("primary_problem")
            or record.get("Primary Problem")
            or record.get("PrimaryProblem")
        )

        reporter_type = (
            record.get("reporter_type")
            or record.get("Reporter")
            or record.get("Person Type")
        )

        return IncidentReport(
            asrs_acn=str(acn),
            date=report_date,
            synopsis=synopsis,
            narrative=narrative,
            primary_problem=primary_problem,
            reporter_type=reporter_type,
        )

    @staticmethod
    def _is_acn_line(line: str) -> bool:
        """Check if a line contains an ACN (Accession Number)."""
        import re

        return bool(re.match(r"^ACN[\s:]*\d+", line, re.IGNORECASE))

    @staticmethod
    def _extract_acn(line: str) -> str:
        """Extract the ACN number from a line."""
        import re

        match = re.search(r"\d+", line)
        return match.group(0) if match else "unknown"

    @staticmethod
    def _parse_date(date_str: str | None) -> date | None:
        """Parse various ASRS date formats."""
        if not date_str:
            return None
        for fmt in ("%m/%Y", "%Y-%m", "%m/%d/%Y", "%Y-%m-%d", "%B %Y"):
            try:
                return datetime.strptime(date_str.strip(), fmt).date()
            except (ValueError, AttributeError):
                continue
        return None
