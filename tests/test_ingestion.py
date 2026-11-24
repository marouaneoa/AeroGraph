"""Tests for the data ingestion pipeline."""

from __future__ import annotations

import json
import tempfile
from datetime import date
from pathlib import Path

import pytest

from aerograph.ingestion.ntsb import NTSBIngestor
from aerograph.ingestion.asrs import ASRSIngestor
from aerograph.models.domain import Severity, AircraftCategory, PropulsionType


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
        """Test various ASRS date format parsing."""
        assert ASRSIngestor._parse_date("01/2023") == date(2023, 1, 1)
        assert ASRSIngestor._parse_date("2023-01") == date(2023, 1, 1)
        assert ASRSIngestor._parse_date(None) is None

    def test_is_acn_line(self) -> None:
        """Test ACN line detection for PDF parsing."""
        assert ASRSIngestor._is_acn_line("ACN: 1234567")
        assert ASRSIngestor._is_acn_line("ACN 1234567")
        assert not ASRSIngestor._is_acn_line("This is not an ACN line")

    def test_extract_acn(self) -> None:
        """Test ACN extraction from lines."""
        assert ASRSIngestor._extract_acn("ACN: 1234567") == "1234567"
        assert ASRSIngestor._extract_acn("ACN 9876543") == "9876543"
