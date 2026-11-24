"""Tests for the data ingestion pipeline."""

from __future__ import annotations

import json
import tempfile
from datetime import date
from pathlib import Path

from aerograph.models.domain import (
    AircraftCategory,
    CICTTCode,
    FlightPhaseCode,
    PropulsionType,
    Severity,
)

from aerograph.ingestion.asrs import ASRSIngestor
from aerograph.ingestion.ntsb import NTSBIngestor
from aerograph.ingestion.pipeline import IngestionPipeline


class TestNTSBIngestor:
    """Test NTSB data ingestion and parsing."""

    def test_parse_date_formats(self) -> None:
        """Test various NTSB date format parsing."""
        assert NTSBIngestor._parse_date("01/15/2023") == date(2023, 1, 15)
        assert NTSBIngestor._parse_date("2023-01-15") == date(2023, 1, 15)
        assert NTSBIngestor._parse_date("01-15-2023") == date(2023, 1, 15)
        assert NTSBIngestor._parse_date(None) is None
        assert NTSBIngestor._parse_date("invalid") is None

    def test_parse_severity(self) -> None:
        """Test severity mapping."""
        assert NTSBIngestor._parse_severity("Fatal(1)") == Severity.FATAL
        assert NTSBIngestor._parse_severity("Serious") == Severity.SERIOUS
        assert NTSBIngestor._parse_severity("Minor") == Severity.MINOR
        assert NTSBIngestor._parse_severity("Incident") == Severity.INCIDENT
        assert NTSBIngestor._parse_severity(None) == Severity.NONE

    def test_parse_aircraft_category(self) -> None:
        """Test aircraft category mapping."""
        assert NTSBIngestor._parse_aircraft_category("Airplane") == AircraftCategory.AIRPLANE
        assert NTSBIngestor._parse_aircraft_category("Helicopter") == AircraftCategory.HELICOPTER
        assert NTSBIngestor._parse_aircraft_category("unknown") == AircraftCategory.OTHER

    def test_parse_propulsion(self) -> None:
        """Test propulsion type mapping."""
        assert NTSBIngestor._parse_propulsion("Reciprocating") == PropulsionType.RECIPROCATING
        assert NTSBIngestor._parse_propulsion("Turbo Fan") == PropulsionType.TURBO_FAN
        assert NTSBIngestor._parse_propulsion("Turbo Prop") == PropulsionType.TURBO_PROP

    def test_parse_records(self) -> None:
        """Test parsing raw NTSB records into Investigation models."""
        raw_records = [
            {
                "EventId": "CEN23FA123",
                "EventDate": "05/15/2023",
                "City": "Dallas",
                "State": "TX",
                "Country": "United States",
                "InjurySeverity": "Fatal(2)",
                "ProbableCause": "The pilot's failure to maintain airspeed.",
                "FARPart": "Part 121",
            },
            {
                "EventId": "WPR24IA001",
                "EventDate": "01/01/2024",
                "City": "Los Angeles",
                "State": "CA",
                "InjurySeverity": "Incident",
            },
        ]

        ingestor = NTSBIngestor(raw_data_dir=Path(tempfile.mkdtemp()))
        investigations = ingestor.parse(raw_records)

        assert len(investigations) == 2
        assert investigations[0].ntsb_id == "CEN23FA123"
        assert investigations[0].severity == Severity.FATAL
        assert investigations[1].severity == Severity.INCIDENT

    def test_parse_csv(self) -> None:
        """Test parsing NTSB CSV files."""
        csv_content = (
            "EventId,EventDate,City,State,Country,InjurySeverity,ProbableCause\n"
            'CEN23FA123,05/15/2023,Dallas,TX,United States,Fatal(2),"Pilot error"\n'
        )

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".csv", delete=False, encoding="utf-8"
        ) as f:
            f.write(csv_content)
            csv_path = Path(f.name)

        ingestor = NTSBIngestor(raw_data_dir=Path(tempfile.mkdtemp()))
        records = ingestor.parse_csv(csv_path)
        assert len(records) == 1
        assert records[0]["EventId"] == "CEN23FA123"

        csv_path.unlink()

    def test_save_and_load_raw(self) -> None:
        """Test saving and loading raw data."""
        tmpdir = Path(tempfile.mkdtemp())
        ingestor = NTSBIngestor(raw_data_dir=tmpdir)
        records = [{"EventId": "TEST001", "data": "test"}]

        filepath = ingestor.save_raw(records, "test_data.json")
        assert filepath.exists()

        loaded = ingestor.load_raw("test_data.json")
        assert len(loaded) == 1
        assert loaded[0]["EventId"] == "TEST001"

    def test_parse_carol_bundle_with_events_and_aircraft(self) -> None:
        """Test parsing native NTSB CAROL JSON records with cm_vehicles and cm_events."""
        carol_record = {
            "cm_mkey": 200063,
            "cm_ntsbNum": "CEN25LA163",
            "cm_eventDate": "2025-04-12T22:15:00Z",
            "cm_city": "Houston",
            "cm_state": "TX",
            "cm_country": "USA",
            "cm_highestInjury": "Serious",
            "cm_completionStatus": "Completed",
            "cm_mostRecentReportType": "Final",
            "cm_probableCause": "The pilot&#x27;s failure to maintain directional control.",
            "analysisNarrative": "The flight was conducted at night&#x0D;\nunder Part 135.",
            "cm_vehicles": [
                {
                    "make": "BELL",
                    "model": "407",
                    "aircraftCategory": "HELI",
                    "propulsionType": "Turbo Shaft",
                    "registrationNumber": "N407AM",
                    "regulationFlightConductedUnder": "135",
                    "cm_events": [
                        {
                            "cicttEventSOEGroup": "Collision on Takeoff or Landing",
                            "cicttPhaseSOEGroup": "Initial Climb",
                            "cm_tier1Name": "Initial climb",
                            "cm_tier2Name": "Collision during takeoff/land",
                        }
                    ],
                }
            ],
        }

        ingestor = NTSBIngestor(raw_data_dir=Path(tempfile.mkdtemp()))
        bundles = ingestor.parse_bundles([carol_record])
        assert len(bundles) == 1
        b = bundles[0]
        assert b.investigation.ntsb_id == "CEN25LA163"
        assert b.investigation.event_date == date(2025, 4, 12)
        assert b.investigation.severity == Severity.SERIOUS
        assert b.investigation.far_part == "Part 135"
        assert b.investigation.report_status == "final"
        assert "pilot's failure" in (b.investigation.probable_cause_text or "")
        assert "&#x0D;" not in b.narrative_text
        assert len(b.aircraft) == 1
        assert b.aircraft[0].category == AircraftCategory.HELICOPTER
        assert b.aircraft[0].propulsion_type == PropulsionType.TURBO_SHAFT
        assert b.flight_phases[0].adrep_phase == FlightPhaseCode.INITIAL_CLIMB
        assert b.occurrence_categories[0].cictt_code == CICTTCode.CTOL


class TestASRSIngestor:
    """Test ASRS data ingestion and parsing."""

    def test_parse_records(self) -> None:
        """Test parsing raw ASRS records into IncidentReport models."""
        raw_records = [
            {
                "ACN": "1234567",
                "Synopsis": "Runway incursion during taxi at busy airport.",
                "Primary Problem": "Communication Breakdown",
                "Reporter": "Pilot",
                "Date": "01/2023",
            },
        ]

        ingestor = ASRSIngestor(raw_data_dir=Path(tempfile.mkdtemp()))
        reports = ingestor.parse(raw_records)

        assert len(reports) == 1
        assert reports[0].asrs_acn == "1234567"
        assert "Runway incursion" in reports[0].synopsis

    def test_parse_date_formats(self) -> None:
        """Test various ASRS date format parsing including YYYYMM."""
        assert ASRSIngestor._parse_date("202403") == date(2024, 3, 1)
        assert ASRSIngestor._parse_date("01/2023") == date(2023, 1, 1)
        assert ASRSIngestor._parse_date("2023-01") == date(2023, 1, 1)
        assert ASRSIngestor._parse_date(None) is None

    def test_parse_pdf_chunk(self) -> None:
        """Test parsing a structured ASRS Report Narratives PDF block."""
        sample_chunk = """ACN: 2093064
(1 of 50)
Time / Day
Date : 202403
Operating Under FAR Part : Part 121
Flight Phase : Taxi
Make Model Name : Widebody Transport
Function.Flight Crew : Captain
Human Factors : Situational Awareness
Human Factors : Communication Breakdown
Primary Problem : Procedure
Narrative: 1
We were cleared to taxi on A1 and hold short of Runway 19.
Except for the red stop bar there was no indication.
Synopsis
Air carrier Captain reported a lack of indication at holding point.
"""
        rec = ASRSIngestor._parse_pdf_chunk("2093064", sample_chunk)
        assert rec["acn"] == "2093064"
        assert rec["date"] == "202403"
        assert rec["flight_phase"] == "Taxi"
        assert rec["primary_problem"] == "Procedure"
        assert rec["reporter_type"] == "Captain"
        assert "Situational Awareness" in rec["human_factors"]
        assert "hold short of Runway 19" in rec["narrative"]
        assert "lack of indication" in rec["synopsis"]

    def test_is_acn_line(self) -> None:
        """Test ACN line detection for PDF parsing."""
        assert ASRSIngestor._is_acn_line("ACN: 1234567")
        assert ASRSIngestor._is_acn_line("ACN 1234567")
        assert not ASRSIngestor._is_acn_line("This is not an ACN line")

    def test_extract_acn(self) -> None:
        """Test ACN extraction from lines."""
        assert ASRSIngestor._extract_acn("ACN: 1234567") == "1234567"
        assert ASRSIngestor._extract_acn("ACN 9876543") == "9876543"


class TestIngestionPipeline:
    """Test IngestionPipeline orchestration."""

    def test_pipeline_runs_with_samples(self, tmp_path: Path) -> None:
        samples_dir = tmp_path / "samples"
        samples_dir.mkdir()
        (samples_dir / "ntsb_investigations.json").write_text(
            json.dumps(
                [
                    {
                        "cm_ntsbNum": "DCA24MA063",
                        "cm_eventDate": "2024-01-05T17:12:00Z",
                        "cm_city": "Portland",
                        "cm_state": "OR",
                        "cm_country": "USA",
                        "cm_highestInjury": "Minor",
                        "cm_probableCause": "Door plug separation during climb.",
                        "cm_vehicles": [
                            {
                                "make": "BOEING",
                                "model": "737-9",
                                "aircraftCategory": "AIR",
                                "regulationFlightConductedUnder": "121",
                                "cm_events": [
                                    {
                                        "cicttEventSOEGroup": (
                                            "System/Component Failure (Non-Powerplant)"
                                        ),
                                        "cicttPhaseSOEGroup": "Initial Climb",
                                    }
                                ],
                            }
                        ],
                    }
                ]
            ),
            encoding="utf-8",
        )
        (samples_dir / "asrs_incidents.json").write_text(
            json.dumps(
                [
                    {
                        "acn": "2069879",
                        "date": "202401",
                        "synopsis": "Maintenance crew reported missing procedure documentation.",
                        "narrative": "Technician found incomplete sign-off for torque check.",
                        "primary_problem": "Procedure",
                    }
                ]
            ),
            encoding="utf-8",
        )

        pipeline = IngestionPipeline(samples_dir=samples_dir)
        pipeline.ntsb.raw_data_dir = tmp_path / "raw"
        pipeline.asrs.raw_data_dir = tmp_path / "raw"
        (tmp_path / "raw" / "ntsb").mkdir(parents=True)
        (tmp_path / "raw" / "asrs").mkdir(parents=True)
        pipeline.processed_dir = tmp_path / "processed"
        pipeline.processed_dir.mkdir()

        result = pipeline.run(use_samples=True, fetch_remote=False)
        assert not result.has_errors
        assert result.ntsb_count == 1
        assert result.asrs_count == 1
        assert (pipeline.processed_dir / "investigations.json").exists()
        assert (pipeline.processed_dir / "incident_reports.json").exists()
