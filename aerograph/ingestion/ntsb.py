"""NTSB data ingestion from the CAROL database and downloadable datasets.

Supports:
1. Fetching from the NTSB CAROL FileExport API (ZIP/JSON) or local ntsb-api proxy
2. Parsing NTSB CAROL JSON records (including cm_vehicles, cm_events, narratives)
3. Parsing NTSB bulk CSV exports
4. Converting to AeroGraph Investigation, Aircraft, FlightPhase, and OccurrenceCategory models
"""

from __future__ import annotations

import csv
import html
import io
import json
import zipfile
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import httpx

from aerograph.ingestion.base import BaseIngestor
from aerograph.models.domain import (
    Aircraft,
    AircraftCategory,
    CICTTCode,
    FlightPhase,
    FlightPhaseCode,
    Investigation,
    OccurrenceCategory,
    PropulsionType,
    Severity,
)
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)

# Real NTSB CAROL FileExport endpoint (used by Amineharrabi/NTSB_api)
NTSB_FILE_EXPORT_URL = "https://data.ntsb.gov/carol-main-public/api/Query/FileExport"
NTSB_AVDATA_BASE = "https://data.ntsb.gov/avdata"
NTSB_REPORT_BASE = "https://data.ntsb.gov/carol-main-public/basic-search"

# Mapping from NTSB CAROL cicttEventSOEGroup strings to standardized CICTT codes
CAROL_CICTT_MAPPING: dict[str, CICTTCode] = {
    "abnormal runway contact": CICTTCode.ARC,
    "birdstrike": CICTTCode.BIRD,
    "cfit": CICTTCode.CFIT,
    "controlled flight into terrain": CICTTCode.CFIT,
    "collision on takeoff or landing": CICTTCode.CTOL,
    "evacuation": CICTTCode.EVAC,
    "external load": CICTTCode.EXTL,
    "fire": CICTTCode.F_POST,
    "fire/smoke (non-impact)": CICTTCode.F_NI,
    "fire/smoke (post-impact)": CICTTCode.F_POST,
    "ground collision": CICTTCode.GCOL,
    "glider towing": CICTTCode.GTOW,
    "icing": CICTTCode.ICE,
    "loss of control (ground)": CICTTCode.LOC_G,
    "loss of control - ground": CICTTCode.LOC_G,
    "loss of control (inflight)": CICTTCode.LOC_I,
    "loss of control - inflight": CICTTCode.LOC_I,
    "low altitude operations": CICTTCode.LALT,
    "medical": CICTTCode.MED,
    "midair": CICTTCode.OTHR,
    "navigation error": CICTTCode.NAV,
    "navigation errors": CICTTCode.NAV,
    "other": CICTTCode.OTHR,
    "runway excursion": CICTTCode.RE,
    "runway incursion": CICTTCode.RI,
    "security related": CICTTCode.SEC,
    "system/component failure (non-powerplant)": CICTTCode.SCF_NP,
    "system/component failure (powerplant)": CICTTCode.SCF_PP,
    "turbulence": CICTTCode.TURB,
    "turbulence encounter": CICTTCode.TURB,
    "undershoot/overshoot": CICTTCode.USOS,
    "unintended flight into imc": CICTTCode.UIMC,
    "unknown": CICTTCode.UNK,
    "wildlife": CICTTCode.WILD,
    "windshear/thunderstorm": CICTTCode.WSTRW,
    "weather": CICTTCode.WSTRW,
    "fuel": CICTTCode.SCF_PP,
    "abrupt maneuver": CICTTCode.LOC_I,
}

# Mapping from NTSB CAROL cicttPhaseSOEGroup strings to ADREP flight phase codes
CAROL_PHASE_MAPPING: dict[str, FlightPhaseCode] = {
    "standing": FlightPhaseCode.STANDING,
    "taxi": FlightPhaseCode.TAXI,
    "takeoff": FlightPhaseCode.TAKEOFF,
    "initial climb": FlightPhaseCode.INITIAL_CLIMB,
    "enroute": FlightPhaseCode.EN_ROUTE,
    "en route": FlightPhaseCode.EN_ROUTE,
    "cruise": FlightPhaseCode.CRUISE,
    "descent": FlightPhaseCode.DESCENT,
    "emergency descent": FlightPhaseCode.DESCENT,
    "uncontrolled descent": FlightPhaseCode.DESCENT,
    "approach": FlightPhaseCode.APPROACH,
    "landing": FlightPhaseCode.LANDING,
    "maneuvering": FlightPhaseCode.MANEUVERING,
    "post-impact": FlightPhaseCode.UNKNOWN,
    "unknown": FlightPhaseCode.UNKNOWN,
}


@dataclass
class NTSBRecordBundle:
    """Rich parsed bundle from a single NTSB CAROL record."""

    investigation: Investigation
    narrative_text: str = ""
    prelim_narrative: str = ""
    aircraft: list[Aircraft] = field(default_factory=list)
    flight_phases: list[FlightPhase] = field(default_factory=list)
    occurrence_categories: list[OccurrenceCategory] = field(default_factory=list)


class NTSBIngestor(BaseIngestor):
    """Ingests NTSB aviation investigation data.

    Supports:
    1. Direct NTSB CAROL FileExport POST endpoint (ZIP -> JSON)
    2. Local ntsb-api proxy server (http://localhost:8000/api/v1/cases)
    3. Local CAROL JSON exports
    4. Bulk downloadable CSV files
    """

    def __init__(
        self,
        raw_data_dir: Path | None = None,
        proxy_url: str | None = None,
    ) -> None:
        super().__init__(raw_data_dir)
        self.ntsb_dir = self.raw_data_dir / "ntsb"
        self.ntsb_dir.mkdir(parents=True, exist_ok=True)
        self.proxy_url = proxy_url
        self._unmapped_event_terms: set[tuple[str, str]] = set()

    def fetch(
        self,
        start_year: int = 2010,
        end_year: int = 2025,
        far_parts: list[str] | None = None,
        **kwargs: Any,
    ) -> list[dict[str, Any]]:
        """Fetch NTSB investigation records via proxy or CAROL FileExport API.

        Args:
            start_year: Start year for the query range.
            end_year: End year for the query range.
            far_parts: Optional FAR parts to keep (e.g., ["121", "135"]).

        Returns:
            List of raw NTSB investigation records.
        """
        far_parts_set = set(far_parts) if far_parts else None
        all_records: list[dict[str, Any]] = []

        logger.info(
            f"Fetching NTSB records for years {start_year}-{end_year}, "
            f"FAR parts: {far_parts or 'all'}"
        )

        try:
            with httpx.Client(timeout=60.0) as client:
                if self.proxy_url:
                    all_records = self._fetch_via_proxy(client, start_year, end_year)
                else:
                    for year in range(start_year, end_year + 1):
                        records = self._fetch_carol_year(client, year)
                        all_records.extend(records)
                        logger.info(f"  Year {year}: {len(records)} raw records")
        except httpx.HTTPError as e:
            logger.error(f"HTTP error fetching NTSB data: {e}")
            logger.info("Falling back to cached/sample data if available")

        if far_parts_set and all_records:
            all_records = [
                rec for rec in all_records if self._matches_far_parts(rec, far_parts_set)
            ]

        if all_records:
            suffix = "_".join(sorted(far_parts_set)) if far_parts_set else "all"
            self.save_raw(
                all_records,
                f"ntsb/ntsb_{start_year}_{end_year}_parts_{suffix}.json",
            )

        logger.info(f"Total NTSB records fetched: {len(all_records)}")
        return all_records

    def _fetch_via_proxy(
        self,
        client: httpx.Client,
        start_year: int,
        end_year: int,
    ) -> list[dict[str, Any]]:
        """Fetch records from a local ntsb-api proxy instance."""
        response = client.get(
            f"{self.proxy_url}/api/v1/cases",
            params={
                "start_date": f"{start_year}-01-01",
                "end_date": f"{end_year}-12-31",
                "mode": "Aviation",
                "limit": 500,
            },
        )
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, dict):
            data = payload.get("data", [])
            return list(data) if isinstance(data, list) else []
        return list(payload) if isinstance(payload, list) else []

    def _fetch_carol_year(
        self,
        client: httpx.Client,
        year: int,
    ) -> list[dict[str, Any]]:
        """Fetch records for a given year from NTSB CAROL FileExport."""
        payload = self._build_carol_payload(
            start_date=f"{year}-01-01",
            end_date=f"{year}-12-31",
        )
        try:
            response = client.post(
                NTSB_FILE_EXPORT_URL,
                headers={
                    "Accept": "*/*",
                    "Content-Type": "application/json",
                    "Origin": "https://data.ntsb.gov",
                    "User-Agent": "AeroGraph/0.1.0",
                },
                json=payload,
            )
            response.raise_for_status()
            return self._extract_json_from_zip(response.content)
        except (httpx.HTTPError, zipfile.BadZipFile, json.JSONDecodeError) as e:
            logger.debug(f"CAROL FileExport failed for {year}: {e}")
            return []

    @staticmethod
    def _build_carol_payload(
        start_date: str,
        end_date: str,
        mode: str = "Aviation",
        result_size: int = 500,
    ) -> dict[str, Any]:
        """Build the NTSB CAROL FileExport JSON payload."""
        date_option = {
            "FieldName": "EventDate",
            "DisplayText": "Event date",
            "Columns": ["Event.EventDate"],
            "Selectable": True,
            "InputType": "Date",
            "RuleType": 0,
            "Options": None,
            "TargetCollection": "cases",
            "UnderDevelopment": True,
        }
        mode_option = {
            "FieldName": "Mode",
            "DisplayText": "Investigation mode",
            "Columns": ["Event.Mode"],
            "Selectable": True,
            "InputType": "Dropdown",
            "RuleType": 0,
            "Options": None,
            "TargetCollection": "cases",
            "UnderDevelopment": True,
        }
        return {
            "QueryGroups": [
                {
                    "QueryRules": [
                        {
                            "RuleType": "Simple",
                            "Values": [start_date],
                            "Columns": ["Event.EventDate"],
                            "Operator": "is on or after",
                            "overrideColumn": "",
                            "selectedOption": date_option,
                        },
                        {
                            "RuleType": "Simple",
                            "Values": [end_date],
                            "Columns": ["Event.EventDate"],
                            "Operator": "is on or before",
                            "overrideColumn": "",
                            "selectedOption": date_option,
                        },
                        {
                            "RuleType": "Simple",
                            "Values": [mode],
                            "Columns": ["Event.Mode"],
                            "Operator": "is",
                            "overrideColumn": "",
                            "selectedOption": mode_option,
                        },
                    ],
                    "AndOr": "and",
                    "inLastSearch": False,
                    "editedSinceLastSearch": False,
                }
            ],
            "AndOr": "and",
            "TargetCollection": "cases",
            "ExportFormat": "data",
            "SessionId": 227230,
            "ResultSetSize": result_size,
            "SortDescending": True,
        }

    @staticmethod
    def _extract_json_from_zip(raw_bytes: bytes) -> list[dict[str, Any]]:
        """Extract JSON records from an NTSB CAROL FileExport ZIP archive."""
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            for name in zf.namelist():
                if name.lower().endswith(".json"):
                    data = json.loads(zf.read(name).decode("utf-8"))
                    if isinstance(data, list):
                        return data
        return []

    @staticmethod
    def _matches_far_parts(record: dict[str, Any], far_parts: set[str]) -> bool:
        """Check if a record involves any vehicle operated under target FAR parts."""
        top_part = str(record.get("FARPart", record.get("far_part", ""))).strip()
        if any(part in top_part for part in far_parts):
            return True
        for vehicle in record.get("cm_vehicles", []):
            reg = str(vehicle.get("regulationFlightConductedUnder", "")).strip()
            if reg in far_parts:
                return True
        return False

    def parse_json_file(self, json_path: Path) -> list[dict[str, Any]]:
        """Load raw NTSB CAROL JSON records from a local JSON file."""
        try:
            with open(json_path, encoding="utf-8") as f:
                data = json.load(f)
            if isinstance(data, list):
                logger.info(f"Loaded {len(data)} NTSB JSON records from {json_path}")
                return data
            if isinstance(data, dict) and isinstance(data.get("data"), list):
                records = list(data["data"])
                logger.info(f"Loaded {len(records)} NTSB JSON records from {json_path}")
                return records
        except Exception as e:
            logger.error(f"Error reading JSON {json_path}: {e}")
        return []

    def parse_csv(self, csv_path: Path) -> list[dict[str, Any]]:
        """Parse an NTSB bulk downloadable CSV file.

        Args:
            csv_path: Path to the CSV file.

        Returns:
            List of parsed records as dictionaries.
        """
        records: list[dict[str, Any]] = []
        try:
            with open(csv_path, encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    records.append(dict(row))
            logger.info(f"Parsed {len(records)} records from {csv_path}")
        except Exception as e:
            logger.error(f"Error parsing CSV {csv_path}: {e}")
        return records

    def parse(self, raw_records: list[dict[str, Any]]) -> list[Investigation]:
        """Parse raw NTSB records into Investigation domain models."""
        investigations: list[Investigation] = []
        for record in raw_records:
            try:
                inv = self._parse_record(record)
                if inv:
                    investigations.append(inv)
            except Exception as e:
                ntsb_id = record.get(
                    "cm_ntsbNum", record.get("EventId", record.get("ev_id", "unknown"))
                )
                logger.warning(f"Failed to parse NTSB record {ntsb_id}: {e}")

        logger.info(
            f"Parsed {len(investigations)} investigations from {len(raw_records)} raw records"
        )
        return investigations

    def parse_bundles(self, raw_records: list[dict[str, Any]]) -> list[NTSBRecordBundle]:
        """Parse raw NTSB CAROL or legacy records into rich bundles."""
        bundles: list[NTSBRecordBundle] = []
        for record in raw_records:
            try:
                inv = self._parse_record(record)
                if not inv:
                    continue

                aircraft = self.parse_aircraft([record])
                phases, occurrences = self.parse_events(record)
                narrative_parts = [
                    self._clean_text(record.get("factualNarrative")),
                    self._clean_text(record.get("analysisNarrative")),
                    self._clean_text(record.get("narrative")),
                ]
                narrative_text = "\n\n".join(p for p in narrative_parts if p)
                prelim_narrative = self._clean_text(record.get("prelimNarrative"))

                bundles.append(
                    NTSBRecordBundle(
                        investigation=inv,
                        narrative_text=narrative_text or prelim_narrative,
                        prelim_narrative=prelim_narrative,
                        aircraft=aircraft,
                        flight_phases=phases,
                        occurrence_categories=occurrences,
                    )
                )
            except Exception as e:
                ntsb_id = record.get(
                    "cm_ntsbNum", record.get("EventId", record.get("ev_id", "unknown"))
                )
                logger.warning(f"Failed to parse NTSB bundle {ntsb_id}: {e}")
        return bundles

    def _parse_record(self, record: dict[str, Any]) -> Investigation | None:
        """Parse a single NTSB CAROL or legacy CSV record into an Investigation."""
        ntsb_id = (
            record.get("cm_ntsbNum")
            or record.get("EventId")
            or record.get("ev_id")
            or record.get("NTSB_No")
            or record.get("ntsb_no")
        )
        if not ntsb_id:
            return None

        event_date = self._parse_date(
            record.get("cm_eventDate") or record.get("EventDate") or record.get("ev_date")
        )
        if not event_date:
            return None

        city = record.get("cm_city") or record.get("City") or record.get("ev_city") or ""
        state = record.get("cm_state") or record.get("State") or record.get("ev_state") or ""
        country = (
            record.get("cm_country")
            or record.get("Country")
            or record.get("ev_country")
            or "United States"
        )
        location = ", ".join(filter(None, [str(city), str(state), str(country)]))

        severity = self._parse_severity(
            record.get("cm_highestInjury")
            or record.get("InjurySeverity")
            or record.get("inj_tot_f")
            or record.get("HighestInjury")
        )

        probable_cause = (
            self._clean_text(
                record.get("cm_probableCause")
                or record.get("ProbableCause")
                or record.get("probable_cause")
                or record.get("narr_cause")
            )
            or None
        )

        latitude = self._parse_float(
            record.get("cm_Latitude", record.get("Latitude", record.get("latitude")))
        )
        longitude = self._parse_float(
            record.get("cm_Longitude", record.get("Longitude", record.get("longitude")))
        )

        far_part = self._extract_far_part(record)
        report_status = self._parse_report_status(record)

        mkey = record.get("cm_mkey")
        report_url = (
            f"https://data.ntsb.gov/carol-repgen/api/Aviation/ReportMain/GenerateNewestReport/{mkey}/pdf"
            if mkey
            else record.get("report_url", NTSB_REPORT_BASE)
        )

        return Investigation(
            ntsb_id=str(ntsb_id).strip(),
            event_date=event_date,
            location=location or "Unknown",
            latitude=latitude,
            longitude=longitude,
            severity=severity,
            probable_cause_text=probable_cause,
            report_url=str(report_url),
            report_status=report_status,
            far_part=far_part,
        )

    def parse_aircraft(self, raw_records: list[dict[str, Any]]) -> list[Aircraft]:
        """Parse aircraft information from CAROL `cm_vehicles` or legacy flat fields."""
        aircraft_list: list[Aircraft] = []
        for record in raw_records:
            vehicles = record.get("cm_vehicles")
            if isinstance(vehicles, list) and vehicles:
                for vehicle in vehicles:
                    ac = self._parse_single_vehicle(vehicle)
                    if ac:
                        aircraft_list.append(ac)
            else:
                ac = self._parse_single_vehicle(record)
                if ac:
                    aircraft_list.append(ac)
        return aircraft_list

    def _parse_single_vehicle(self, data: dict[str, Any]) -> Aircraft | None:
        """Parse one vehicle dict from CAROL or flat record."""
        make = data.get("make") or data.get("Make") or data.get("acft_make") or ""
        model = data.get("model") or data.get("Model") or data.get("acft_model") or ""
        if not make or not model:
            return None

        category = self._parse_aircraft_category(
            str(
                data.get("aircraftCategory")
                or data.get("AircraftCategory")
                or data.get("acft_category")
                or ""
            )
        )
        propulsion = self._parse_propulsion(
            str(data.get("propulsionType") or data.get("EngineType") or data.get("type_eng") or "")
        )
        registration = (
            data.get("registrationNumber") or data.get("Registration") or data.get("regis_no")
        )
        serial_number = data.get("SerialNumber") or data.get("serial_number")

        return Aircraft(
            make=str(make).strip(),
            model=str(model).strip(),
            category=category,
            propulsion_type=propulsion,
            registration=str(registration).strip() if registration else None,
            serial_number=str(serial_number).strip() if serial_number else None,
        )

    def parse_events(
        self, record: dict[str, Any]
    ) -> tuple[list[FlightPhase], list[OccurrenceCategory]]:
        """Extract standardized FlightPhase and OccurrenceCategory lists from CAROL cm_events."""
        phases: dict[FlightPhaseCode, FlightPhase] = {}
        occurrences: dict[CICTTCode, OccurrenceCategory] = {}

        for vehicle in record.get("cm_vehicles", []):
            for event in vehicle.get("cm_events", []):
                raw_phase = str(event.get("cicttPhaseSOEGroup", "")).lower().strip()
                if raw_phase in CAROL_PHASE_MAPPING:
                    phase_code = CAROL_PHASE_MAPPING[raw_phase]
                    phases[phase_code] = FlightPhase(
                        adrep_phase=phase_code,
                        description=event.get("cm_tier1Name"),
                    )
                elif raw_phase:
                    self._report_unmapped_term("flight phase", raw_phase)

                raw_occ = str(event.get("cicttEventSOEGroup", "")).lower().strip()
                if raw_occ in CAROL_CICTT_MAPPING:
                    cictt_code = CAROL_CICTT_MAPPING[raw_occ]
                    occurrences[cictt_code] = OccurrenceCategory(
                        cictt_code=cictt_code,
                        description=event.get("cm_tier2Name"),
                    )
                elif raw_occ:
                    self._report_unmapped_term("occurrence", raw_occ)

        # Also support pre-annotated occurrence_categories / flight_phases in curated records
        for code_str in record.get("occurrence_categories", []):
            try:
                cictt_code = CICTTCode(code_str)
                occurrences[cictt_code] = OccurrenceCategory(cictt_code=cictt_code)
            except ValueError:
                self._report_unmapped_term("occurrence code", code_str)

        for phase_str in record.get("flight_phases", []):
            try:
                phase_code = FlightPhaseCode(phase_str)
                phases[phase_code] = FlightPhase(adrep_phase=phase_code)
            except ValueError:
                self._report_unmapped_term("flight phase code", phase_str)

        return list(phases.values()), list(occurrences.values())

    def _report_unmapped_term(self, field: str, value: str) -> None:
        key = (field, value)
        if key not in self._unmapped_event_terms:
            self._unmapped_event_terms.add(key)
            logger.warning("Unmapped NTSB %s: %s", field, value)

    @staticmethod
    def _clean_text(value: Any) -> str:
        """Unescape HTML entities and normalize whitespace."""
        if not value:
            return ""
        text = html.unescape(str(value))
        return " ".join(text.split())

    @staticmethod
    def _extract_far_part(record: dict[str, Any]) -> str | None:
        """Extract FAR part from top-level fields or cm_vehicles."""
        top = record.get("FARPart") or record.get("far_part")
        if top:
            return str(top).strip()
        for vehicle in record.get("cm_vehicles", []):
            reg = vehicle.get("regulationFlightConductedUnder")
            if reg and str(reg).strip() not in ("None", "UNK", ""):
                val = str(reg).strip()
                return f"Part {val}" if not val.lower().startswith("part") else val
        return None

    @staticmethod
    def _parse_report_status(record: dict[str, Any]) -> str:
        """Infer report status (preliminary, factual, final) from CAROL metadata."""
        if record.get("report_status"):
            return str(record["report_status"]).lower().strip()
        report_type = str(record.get("cm_mostRecentReportType", "")).lower().strip()
        completion = str(record.get("cm_completionStatus", "")).lower().strip()
        if "prelim" in report_type or completion == "in work":
            return "preliminary"
        if "factual" in report_type:
            return "factual"
        return "final"

    @staticmethod
    def _parse_date(date_str: str | None) -> date | None:
        """Parse ISO timestamps and various NTSB date formats."""
        if not date_str:
            return None
        cleaned = str(date_str).strip()
        if "T" in cleaned:
            try:
                return datetime.fromisoformat(cleaned.replace("Z", "+00:00")).date()
            except ValueError:
                cleaned = cleaned.split("T", 1)[0]
        for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m-%d-%Y", "%Y/%m/%d"):
            try:
                return datetime.strptime(cleaned, fmt).date()
            except (ValueError, AttributeError):
                continue
        return None

    @staticmethod
    def _parse_severity(value: str | None) -> Severity:
        """Map NTSB severity values to Severity enum."""
        if not value:
            return Severity.NONE
        value_lower = str(value).lower().strip()
        if "fatal" in value_lower or (value_lower.isdigit() and int(value_lower) > 0):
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
        if value is None or value == "":
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None

    @staticmethod
    def _parse_aircraft_category(value: str) -> AircraftCategory:
        """Map NTSB aircraft category codes to AircraftCategory enum."""
        value_lower = str(value).lower().strip()
        mapping = {
            "air": AircraftCategory.AIRPLANE,
            "airplane": AircraftCategory.AIRPLANE,
            "heli": AircraftCategory.HELICOPTER,
            "helicopter": AircraftCategory.HELICOPTER,
            "gli": AircraftCategory.GLIDER,
            "glider": AircraftCategory.GLIDER,
            "balloon": AircraftCategory.BALLOON,
            "gyrocraft": AircraftCategory.GYROPLANE,
            "gyroplane": AircraftCategory.GYROPLANE,
            "unmanned": AircraftCategory.UAV,
            "uav": AircraftCategory.UAV,
        }
        return mapping.get(value_lower, AircraftCategory.OTHER)

    @staticmethod
    def _parse_propulsion(value: str) -> PropulsionType:
        """Map NTSB engine type to PropulsionType enum."""
        normalized = str(value).lower().replace("_", " ").strip()
        mapping = {
            "reciprocating": PropulsionType.RECIPROCATING,
            "turboprop": PropulsionType.TURBO_PROP,
            "turbo prop": PropulsionType.TURBO_PROP,
            "turbofan": PropulsionType.TURBO_FAN,
            "turbo fan": PropulsionType.TURBO_FAN,
            "turbojet": PropulsionType.TURBO_JET,
            "turbo jet": PropulsionType.TURBO_JET,
            "turboshaft": PropulsionType.TURBO_SHAFT,
            "turbo shaft": PropulsionType.TURBO_SHAFT,
            "electric": PropulsionType.ELECTRIC,
        }
        for key, propulsion in mapping.items():
            if key in normalized:
                return propulsion
        return PropulsionType.UNKNOWN
