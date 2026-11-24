"""NASA ASRS data ingestion from the Aviation Safety Reporting System.

Supports:
1. Downloading curated ASRS Report Sets (PDF) from NASA ASRS
2. Parsing ASRS Report Set PDFs (Report Narratives & Synopses sections)
3. Parsing ASRS database exports (CSV and JSON)
4. Converting to AeroGraph IncidentReport domain models
"""

from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx

from aerograph.ingestion.base import BaseIngestor
from aerograph.models.domain import IncidentReport
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)

# Curated NASA ASRS Report Sets catalog (https://asrs.arc.nasa.gov/search/reportsets.html)
ASRS_REPORT_SETS: dict[str, str] = {
    "rwy_incur": "https://asrs.arc.nasa.gov/docs/rpsts/rwy_incur.pdf",
    "mechanic": "https://asrs.arc.nasa.gov/docs/rpsts/mechanic.pdf",
    "upsets": "https://asrs.arc.nasa.gov/docs/rpsts/upsets.pdf",
    "cftt": "https://asrs.arc.nasa.gov/docs/rpsts/cftt.pdf",
    "icing": "https://asrs.arc.nasa.gov/docs/rpsts/icing.pdf",
    "crm": "https://asrs.arc.nasa.gov/docs/rpsts/crm.pdf",
    "chklist": "https://asrs.arc.nasa.gov/docs/rpsts/chklist.pdf",
    "fuel": "https://asrs.arc.nasa.gov/docs/rpsts/fuel.pdf",
    "acr_fatg": "https://asrs.arc.nasa.gov/docs/rpsts/acr_fatg.pdf",
    "altdev": "https://asrs.arc.nasa.gov/docs/rpsts/altdev.pdf",
}


@dataclass
class ASRSRecordBundle:
    """Rich parsed ASRS incident record with extracted metadata."""

    report: IncidentReport
    flight_phase: str | None = None
    aircraft_model: str | None = None
    far_part: str | None = None
    human_factors: list[str] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)


class ASRSIngestor(BaseIngestor):
    """Ingests NASA ASRS near-miss and incident report data.

    Supports:
    1. Downloading curated ASRS Report Sets from asrs.arc.nasa.gov
    2. Parsing ASRS Report Set PDFs (50 screened records per PDF)
    3. Parsing CSV and JSON exports from ASRS Database Online
    """

    def __init__(self, raw_data_dir: Path | None = None) -> None:
        super().__init__(raw_data_dir)
        self.asrs_dir = self.raw_data_dir / "asrs"
        self.asrs_dir.mkdir(parents=True, exist_ok=True)

    def download_report_set(self, topic: str, overwrite: bool = False) -> Path | None:
        """Download a curated NASA ASRS Report Set PDF by topic key.

        Args:
            topic: Key from ASRS_REPORT_SETS (e.g., 'rwy_incur', 'mechanic', 'upsets').
            overwrite: Re-download even if cached locally.

        Returns:
            Path to downloaded PDF or None if download fails.
        """
        if topic not in ASRS_REPORT_SETS:
            raise ValueError(
                f"Unknown ASRS topic '{topic}'. Choose from: {sorted(ASRS_REPORT_SETS)}"
            )

        dest = self.asrs_dir / f"{topic}.pdf"
        if dest.exists() and not overwrite:
            logger.info(f"Using cached ASRS PDF: {dest}")
            return dest

        url = ASRS_REPORT_SETS[topic]
        logger.info(f"Downloading ASRS Report Set '{topic}' from {url}")
        try:
            with httpx.Client(timeout=120.0, follow_redirects=True) as client:
                response = client.get(url)
                response.raise_for_status()
                dest.write_bytes(response.content)
            logger.info(f"Downloaded {dest.name} ({len(response.content)} bytes)")
            return dest
        except httpx.HTTPError as e:
            logger.error(f"Failed to download ASRS Report Set {topic}: {e}")
            return None

    def fetch(self, topics: list[str] | None = None, **kwargs: Any) -> list[dict[str, Any]]:
        """Load local ASRS CSV/JSON/PDF files or optionally download topic PDFs.

        Args:
            topics: Optional list of ASRS_REPORT_SETS topic keys to download.

        Returns:
            List of raw ASRS records.
        """
        if topics:
            for topic in topics:
                self.download_report_set(topic)

        all_records: list[dict[str, Any]] = []
        seen_acns: set[str] = set()

        for csv_file in sorted(self.asrs_dir.glob("*.csv")):
            records = self._parse_csv(csv_file)
            self._append_unique(records, all_records, seen_acns)
            logger.info(f"Loaded {len(records)} records from {csv_file.name}")

        for json_file in sorted(self.asrs_dir.glob("*.json")):
            records = self._parse_json(json_file)
            self._append_unique(records, all_records, seen_acns)
            logger.info(f"Loaded {len(records)} records from {json_file.name}")

        for pdf_file in sorted(self.asrs_dir.glob("*.pdf")):
            records = self.parse_pdf_report_set(pdf_file)
            self._append_unique(records, all_records, seen_acns)

        if not all_records:
            logger.warning(
                "No ASRS CSV/JSON/PDF files found. Download Report Sets or export from "
                "https://asrs.arc.nasa.gov/search/database.html"
            )

        return all_records

    @staticmethod
    def _append_unique(
        new_records: list[dict[str, Any]],
        target: list[dict[str, Any]],
        seen_acns: set[str],
    ) -> None:
        """Append records while deduplicating by ACN."""
        for rec in new_records:
            acn = str(rec.get("acn") or rec.get("ACN") or rec.get("asrs_acn") or "").strip()
            if acn and acn in seen_acns:
                continue
            if acn:
                seen_acns.add(acn)
            target.append(rec)

    def _parse_csv(self, csv_path: Path) -> list[dict[str, Any]]:
        """Parse an ASRS database export CSV file."""
        records: list[dict[str, Any]] = []
        try:
            with open(csv_path, encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    records.append(dict(row))
        except Exception as e:
            logger.error(f"Error parsing ASRS CSV {csv_path}: {e}")
        return records

    def _parse_json(self, json_path: Path) -> list[dict[str, Any]]:
        """Parse an ASRS JSON export file."""
        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                return data
        except Exception as e:
            logger.error(f"Error parsing ASRS JSON {json_path}: {e}")
        return []

    def parse_pdf_report_set(self, pdf_path: Path) -> list[dict[str, Any]]:
        """Parse a NASA ASRS Report Set PDF into structured report dicts.

        ASRS Report Set PDFs have two sections:
        - Report Synopses (quick list of 50 synopses)
        - Report Narratives (full metadata, Narrative: 1, and Synopsis per ACN)

        This parser targets the complete `Report Narratives` section and falls
        back to `Report Synopses` if `Report Narratives` is absent.
        """
        try:
            import pdfplumber
        except ImportError:
            logger.error("pdfplumber is required for PDF parsing: pip install pdfplumber")
            return []

        records: list[dict[str, Any]] = []
        try:
            with pdfplumber.open(pdf_path) as pdf:
                full_text = "\n".join((page.extract_text() or "") for page in pdf.pages)

            marker = "Report Narratives"
            idx = full_text.find(marker)
            section = full_text[idx + len(marker) :] if idx != -1 else full_text

            chunks = re.split(r"(?=^ACN:\s*\d+)", section, flags=re.MULTILINE)
            seen_acns: set[str] = set()

            for chunk in chunks:
                acn_match = re.match(r"^ACN:\s*(\d+)", chunk.strip())
                if not acn_match:
                    continue
                acn = acn_match.group(1)
                if acn in seen_acns:
                    continue
                seen_acns.add(acn)

                record = self._parse_pdf_chunk(acn, chunk)
                records.append(record)

            logger.info(f"Parsed {len(records)} reports from PDF: {pdf_path.name}")
        except Exception as e:
            logger.error(f"Error parsing ASRS PDF {pdf_path}: {e}")

        return records

    @staticmethod
    def _parse_pdf_chunk(acn: str, chunk: str) -> dict[str, Any]:
        """Parse one ACN block from an ASRS Report Set PDF."""
        rec: dict[str, Any] = {
            "acn": acn,
            "human_factors": [],
            "anomalies": [],
        }

        narr_split = re.split(r"\bNarrative:\s*1?\b", chunk, maxsplit=1)
        meta_block = narr_split[0]
        rest = narr_split[1] if len(narr_split) > 1 else ""

        syn_split = re.split(r"\nSynopsis\s*\n", rest, maxsplit=1)
        narrative = " ".join(syn_split[0].split()) if syn_split[0] else ""
        synopsis = " ".join(syn_split[1].split()) if len(syn_split) > 1 else ""

        # If chunk came from synopses-only section
        if not narrative and not synopsis:
            syn_only = re.split(r"\nSynopsis\s*\n", meta_block, maxsplit=1)
            if len(syn_only) > 1:
                synopsis = " ".join(syn_only[1].split())
                meta_block = syn_only[0]

        rec["narrative"] = narrative
        rec["synopsis"] = synopsis

        for raw_line in meta_block.splitlines():
            line = raw_line.strip()
            if " : " not in line:
                continue
            key, val = line.split(" : ", 1)
            key = key.strip()
            val = val.strip()

            if key == "Date":
                rec["date"] = val
            elif key == "Primary Problem":
                rec["primary_problem"] = val
            elif key == "Flight Phase":
                rec["flight_phase"] = val
            elif key == "Make Model Name":
                rec["aircraft_model"] = val
            elif key == "Operating Under FAR Part":
                rec["far_part"] = val
            elif key == "Human Factors":
                rec["human_factors"].append(val)
            elif key.startswith("Anomaly."):
                rec["anomalies"].append(f"{key}: {val}")
            elif key.startswith("Function.") and "reporter_type" not in rec:
                rec["reporter_type"] = val

        return rec

    def parse(self, raw_records: list[dict[str, Any]]) -> list[IncidentReport]:
        """Parse raw ASRS records into IncidentReport domain models."""
        reports: list[IncidentReport] = []
        for record in raw_records:
            try:
                report = self._parse_record(record)
                if report:
                    reports.append(report)
            except Exception as e:
                acn = record.get("acn", record.get("ACN", "unknown"))
                logger.warning(f"Failed to parse ASRS record {acn}: {e}")

        logger.info(f"Parsed {len(reports)} incident reports from {len(raw_records)} raw records")
        return reports

    def parse_bundles(self, raw_records: list[dict[str, Any]]) -> list[ASRSRecordBundle]:
        """Parse raw ASRS records into rich bundles preserving metadata."""
        bundles: list[ASRSRecordBundle] = []
        for record in raw_records:
            report = self._parse_record(record)
            if not report:
                continue
            bundles.append(
                ASRSRecordBundle(
                    report=report,
                    flight_phase=record.get("flight_phase"),
                    aircraft_model=record.get("aircraft_model"),
                    far_part=record.get("far_part"),
                    human_factors=list(record.get("human_factors", [])),
                    anomalies=list(record.get("anomalies", [])),
                )
            )
        return bundles

    def _parse_record(self, record: dict[str, Any]) -> IncidentReport | None:
        """Parse a single ASRS record into an IncidentReport model."""
        acn = (
            record.get("acn")
            or record.get("ACN")
            or record.get("asrs_acn")
            or record.get("Accession Number")
        )
        if not acn:
            return None

        narrative = (
            record.get("narrative") or record.get("Narrative") or record.get("Report Narrative")
        )

        synopsis = (
            record.get("synopsis") or record.get("Synopsis") or record.get("Report Synopsis") or ""
        )
        if not synopsis and narrative:
            synopsis = narrative[:200] + "..." if len(narrative) > 200 else narrative

        if not synopsis:
            return None

        report_date = self._parse_date(
            record.get("Date", record.get("date", record.get("Event Date")))
        )

        primary_problem = (
            record.get("primary_problem")
            or record.get("Primary Problem")
            or record.get("PrimaryProblem")
        )

        reporter_type = (
            record.get("reporter_type") or record.get("Reporter") or record.get("Person Type")
        )

        return IncidentReport(
            asrs_acn=str(acn).strip(),
            date=report_date,
            synopsis=str(synopsis).strip(),
            narrative=str(narrative).strip() if narrative else None,
            primary_problem=str(primary_problem).strip() if primary_problem else None,
            reporter_type=str(reporter_type).strip() if reporter_type else None,
        )

    @staticmethod
    def _is_acn_line(line: str) -> bool:
        """Check if a line contains an ACN (Accession Number)."""
        return bool(re.match(r"^ACN[\s:]*\d+", line, re.IGNORECASE))

    @staticmethod
    def _extract_acn(line: str) -> str:
        """Extract the ACN number from a line."""
        match = re.search(r"\d+", line)
        return match.group(0) if match else "unknown"

    @staticmethod
    def _parse_date(date_str: str | None) -> date | None:
        """Parse various ASRS date formats including YYYYMM."""
        if not date_str:
            return None
        cleaned = str(date_str).strip()
        for fmt in ("%Y%m", "%m/%Y", "%Y-%m", "%m/%d/%Y", "%Y-%m-%d", "%B %Y"):
            try:
                return datetime.strptime(cleaned, fmt).date()
            except (ValueError, AttributeError):
                continue
        return None
