"""NTSB data ingestion from the CAROL database and downloadable datasets.

Supports:
1. Fetching from the NTSB CAROL API (via ntsb-api or direct HTTP)
2. Parsing NTSB bulk CSV/Access exports
3. Converting to AeroGraph Investigation domain models
"""

from __future__ import annotations

import csv
import json
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx

from aerograph.ingestion.base import BaseIngestor
from aerograph.models.domain import (
    Aircraft,
    AircraftCategory,
    Investigation,
    PropulsionType,
    Severity,
)
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)

# NTSB CAROL API endpoints
NTSB_API_BASE = "https://data.ntsb.gov/carol-repgen/api/main"
NTSB_AVDATA_BASE = "https://data.ntsb.gov/avdata"


class NTSBIngestor(BaseIngestor):
    """Ingests NTSB aviation investigation data.

    Supports two ingestion modes:
    1. API mode: Fetch from NTSB CAROL via HTTP requests
    2. CSV mode: Parse bulk downloadable dataset CSV files
    """

    def __init__(self, raw_data_dir: Path | None = None) -> None:
        super().__init__(raw_data_dir)
        self.ntsb_dir = self.raw_data_dir / "ntsb"
        self.ntsb_dir.mkdir(parents=True, exist_ok=True)

    def fetch(
        self,
        start_year: int = 2010,
        end_year: int = 2025,
        far_parts: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Fetch NTSB investigation records via HTTP.

        Args:
            start_year: Start year for the query range.
            end_year: End year for the query range.
            far_parts: FAR parts to filter (e.g., ["121", "135"]).

        Returns:
            List of raw NTSB investigation records.
        """
        far_parts = far_parts or ["121", "135"]
        all_records: list[dict[str, Any]] = []

        logger.info(
            f"Fetching NTSB records for years {start_year}-{end_year}, "
            f"FAR parts: {far_parts}"
        )

        try:
            with httpx.Client(timeout=60.0) as client:
                for year in range(start_year, end_year + 1):
                    for part in far_parts:
                        records = self._fetch_year_part(client, year, part)
                        all_records.extend(records)
                        logger.info(
                            f"  Year {year}, Part {part}: {len(records)} records"
                        )
        except httpx.HTTPError as e:
            logger.error(f"HTTP error fetching NTSB data: {e}")
            logger.info("Falling back to cached/sample data if available")

        if all_records:
            self.save_raw(
                all_records,
                f"ntsb/ntsb_{start_year}_{end_year}_parts_{'_'.join(far_parts)}.json",
            )

        logger.info(f"Total NTSB records fetched: {len(all_records)}")
        return all_records

    def _fetch_year_part(
        self,
        client: httpx.Client,
        year: int,
        far_part: str,
    ) -> list[dict[str, Any]]:
        """Fetch records for a specific year and FAR part."""
        try:
            # Try the NTSB CAROL API query endpoint
            params = {
                "StartDate": f"01/01/{year}",
                "EndDate": f"12/31/{year}",
                "FARPart": far_part,
                "format": "json",
            }
            response = client.get(
                f"{NTSB_API_BASE}/query",
                params=params,
            )
            response.raise_for_status()
            data = response.json()
            return data if isinstance(data, list) else data.get("results", [])
        except (httpx.HTTPError, json.JSONDecodeError) as e:
            logger.debug(f"API fetch failed for {year}/Part {far_part}: {e}")
            return []

    def parse_csv(self, csv_path: Path) -> list[dict[str, Any]]:
        """Parse an NTSB bulk downloadable CSV file.

        The NTSB provides bulk data at https://data.ntsb.gov/avdata
        in CSV format with standardized column names.

        Args:
            csv_path: Path to the CSV file.

        Returns:
            List of parsed records as dictionaries.
        """
        records = []
        try:
            with open(csv_path, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    records.append(dict(row))
            logger.info(f"Parsed {len(records)} records from {csv_path}")
        except Exception as e:
            logger.error(f"Error parsing CSV {csv_path}: {e}")
        return records

    def parse(self, raw_records: list[dict[str, Any]]) -> list[Investigation]:
        """Parse raw NTSB records into Investigation domain models.

        Args:
            raw_records: List of raw NTSB data dictionaries.

        Returns:
            List of Investigation instances.
        """
        investigations = []
        for record in raw_records:
            try:
                inv = self._parse_record(record)
                if inv:
                    investigations.append(inv)
            except Exception as e:
                ntsb_id = record.get("EventId", record.get("ev_id", "unknown"))
                logger.warning(f"Failed to parse NTSB record {ntsb_id}: {e}")

        logger.info(
            f"Parsed {len(investigations)} investigations "
            f"from {len(raw_records)} raw records"
        )
        return investigations

    def _parse_record(self, record: dict[str, Any]) -> Investigation | None:
        """Parse a single NTSB record into an Investigation model."""
        # Handle different field naming conventions from NTSB data
        ntsb_id = (
            record.get("EventId")
            or record.get("ev_id")
            or record.get("NTSB_No")
            or record.get("ntsb_no")
        )
        if not ntsb_id:
            return None

        # Parse event date
        event_date = self._parse_date(
            record.get("EventDate")
            or record.get("ev_date")
            or record.get("EventDate")
        )
        if not event_date:
            return None

        # Parse location
        city = record.get("City", record.get("ev_city", ""))
        state = record.get("State", record.get("ev_state", ""))
        country = record.get("Country", record.get("ev_country", "United States"))
        location = ", ".join(filter(None, [city, state, country]))

        # Parse severity
        severity = self._parse_severity(
            record.get("InjurySeverity")
            or record.get("inj_tot_f")
            or record.get("HighestInjury")
        )

        # Parse probable cause
        probable_cause = (
            record.get("ProbableCause")
            or record.get("probable_cause")
            or record.get("narr_cause")
        )

        # Parse coordinates
        latitude = self._parse_float(
            record.get("Latitude", record.get("latitude"))
        )
        longitude = self._parse_float(
            record.get("Longitude", record.get("longitude"))
        )

        # FAR Part
        far_part = record.get("FARPart", record.get("far_part"))

        return Investigation(
            ntsb_id=ntsb_id,
            event_date=event_date,
            location=location or "Unknown",
            latitude=latitude,
            longitude=longitude,
            severity=severity,
            probable_cause_text=probable_cause,
            far_part=far_part,
            report_url=f"https://data.ntsb.gov/carol-main-public/basic-search",
        )

    def parse_aircraft(self, raw_records: list[dict[str, Any]]) -> list[Aircraft]:
        """Parse aircraft information from NTSB records.

        Args:
            raw_records: List of raw NTSB data dictionaries.

        Returns:
            List of Aircraft instances.
        """
        aircraft_list = []
        for record in raw_records:
            try:
                make = record.get("Make", record.get("acft_make", ""))
                model = record.get("Model", record.get("acft_model", ""))
                if not make or not model:
                    continue

                category = self._parse_aircraft_category(
                    record.get("AircraftCategory", record.get("acft_category", ""))
                )
                propulsion = self._parse_propulsion(
                    record.get("EngineType", record.get("type_eng", ""))
                )
                registration = record.get("Registration", record.get("regis_no"))

                ac = Aircraft(
                    make=make,
                    model=model,
                    category=category,
                    propulsion_type=propulsion,
                    registration=registration,
                )
                aircraft_list.append(ac)
            except Exception as e:
                logger.debug(f"Failed to parse aircraft: {e}")

        return aircraft_list

    @staticmethod
    def _parse_date(date_str: str | None) -> date | None:
        """Parse various NTSB date formats."""
        if not date_str:
            return None
        for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m-%d-%Y", "%Y/%m/%d"):
            try:
                return datetime.strptime(date_str.strip(), fmt).date()
            except (ValueError, AttributeError):
                continue
        return None

    @staticmethod
    def _parse_severity(value: str | None) -> Severity:
        """Map NTSB severity values to Severity enum."""
        if not value:
            return Severity.NONE
        value_lower = str(value).lower().strip()
        if "fatal" in value_lower or value_lower.isdigit() and int(value_lower) > 0:
            return Severity.FATAL
        if "serious" in value_lower:
            return Severity.SERIOUS
        if "minor" in value_lower:
            return Severity.MINOR
        if "incident" in value_lower:
            return Severity.INCIDENT
        return Severity.NONE

    @staticmethod
    def _parse_float(value: Any) -> float | None:
        """Safely parse a float value."""
        if value is None:
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _parse_aircraft_category(value: str) -> AircraftCategory:
        """Map NTSB aircraft category to AircraftCategory enum."""
        value_lower = str(value).lower().strip()
        mapping = {
            "airplane": AircraftCategory.AIRPLANE,
            "helicopter": AircraftCategory.HELICOPTER,
            "glider": AircraftCategory.GLIDER,
            "balloon": AircraftCategory.BALLOON,
            "gyrocraft": AircraftCategory.GYROPLANE,
            "gyroplane": AircraftCategory.GYROPLANE,
        }
        return mapping.get(value_lower, AircraftCategory.OTHER)

    @staticmethod
    def _parse_propulsion(value: str) -> PropulsionType:
        """Map NTSB engine type to PropulsionType enum."""
        value_lower = str(value).lower().strip()
        if "reciprocating" in value_lower:
            return PropulsionType.RECIPROCATING
        if "turbo prop" in value_lower or "turboprop" in value_lower:
            return PropulsionType.TURBO_PROP
        if "turbo fan" in value_lower or "turbofan" in value_lower:
            return PropulsionType.TURBO_FAN
        if "turbo jet" in value_lower or "turbojet" in value_lower:
            return PropulsionType.TURBO_JET
        if "turbo shaft" in value_lower or "turboshaft" in value_lower:
            return PropulsionType.TURBO_SHAFT
        if "electric" in value_lower:
            return PropulsionType.ELECTRIC
        return PropulsionType.UNKNOWN
