"""Tests for domain models — Pydantic schemas and taxonomy enumerations."""

from __future__ import annotations

from datetime import date

import pytest
from pydantic import ValidationError

from aerograph.models.domain import (
    Aircraft,
    AircraftCategory,
    CausalTriple,
    CICTTCode,
    Claim,
    ClaimStatus,
    DataSource,
    EvidenceSpan,
    ExtractionResult,
    FlightPhaseCode,
    HFACSCategory,
    HFACSFactor,
    HFACSLevel,
    IncidentReport,
    Investigation,
    PropulsionType,
    Severity,
)


class TestEnumerations:
    """Test taxonomy enumerations contain expected values."""

    def test_cictt_codes_count(self) -> None:
        """CICTT taxonomy should have 29 occurrence categories."""
        assert len(CICTTCode) == 29

    def test_cictt_loci_code(self) -> None:
        """LOC-I should be a valid CICTT code."""
        assert CICTTCode.LOC_I.value == "LOC-I"

    def test_cictt_cfit_code(self) -> None:
        """CFIT should be a valid CICTT code."""
        assert CICTTCode.CFIT.value == "CFIT"

    def test_hfacs_levels(self) -> None:
        """HFACS should have 4 levels."""
        assert len(HFACSLevel) == 4
        assert HFACSLevel.ORGANIZATIONAL_INFLUENCES.value == 4
        assert HFACSLevel.UNSAFE_ACTS.value == 1

    def test_hfacs_categories_count(self) -> None:
        """HFACS should have 19 detailed categories."""
        assert len(HFACSCategory) == 19

    def test_flight_phase_codes(self) -> None:
        """Flight phases should include standard ADREP phases."""
        phases = {p.value for p in FlightPhaseCode}
        assert "takeoff" in phases
        assert "cruise" in phases
        assert "approach" in phases
        assert "landing" in phases

    def test_severity_values(self) -> None:
        """Severity should include standard classifications."""
        assert Severity.FATAL.value == "fatal"
        assert Severity.SERIOUS.value == "serious"
        assert Severity.INCIDENT.value == "incident"


class TestInvestigation:
    """Test Investigation model."""

    def test_create_investigation(self) -> None:
        inv = Investigation(
            ntsb_id="CEN23FA123",
            event_date=date(2023, 5, 15),
            location="Dallas, TX, United States",
            severity=Severity.FATAL,
            probable_cause_text="The pilot's failure to maintain airspeed.",
        )
        assert inv.ntsb_id == "CEN23FA123"
        assert inv.severity == Severity.FATAL
        assert inv.source == DataSource.NTSB

    def test_investigation_optional_fields(self) -> None:
        inv = Investigation(
            ntsb_id="WPR24IA001",
            event_date=date(2024, 1, 1),
            location="Los Angeles, CA",
            severity=Severity.INCIDENT,
        )
        assert inv.probable_cause_text is None
        assert inv.report_url is None
        assert inv.latitude is None


class TestIncidentReport:
    """Test IncidentReport model."""

    def test_create_incident_report(self) -> None:
        report = IncidentReport(
            asrs_acn="ACN-1234567",
            synopsis="Runway incursion during taxi at busy airport.",
            primary_problem="Communication Breakdown",
        )
        assert report.asrs_acn == "ACN-1234567"
        assert report.source == DataSource.ASRS


class TestAircraft:
    """Test Aircraft model."""

    def test_create_aircraft(self) -> None:
        ac = Aircraft(
            make="Boeing",
            model="737-800",
            category=AircraftCategory.AIRPLANE,
            propulsion_type=PropulsionType.TURBO_FAN,
        )
        assert ac.make == "Boeing"
        assert ac.category == AircraftCategory.AIRPLANE


class TestHFACSFactor:
    """Test HFACSFactor model."""

    def test_create_hfacs_factor(self) -> None:
        factor = HFACSFactor(
            level=HFACSLevel.UNSAFE_ACTS,
            code=HFACSCategory.ACT_DECISION_ERROR,
            label="Decision Error",
            description="Intentional behavior with poor plan.",
        )
        assert factor.level.value == 1
        assert factor.code.value == "ACT-DE"


class TestClaim:
    """Test Claim model."""

    def test_create_claim(self) -> None:
        claim = Claim(
            statement="Pilot fatigue contributed to loss of situational awareness.",
            status=ClaimStatus.ACTIVE,
            confidence=0.92,
        )
        assert claim.confidence == 0.92
        assert claim.status == ClaimStatus.ACTIVE

    def test_claim_confidence_bounds(self) -> None:
        """Confidence must be between 0 and 1."""
        with pytest.raises(ValidationError):
            Claim(statement="Test claim", confidence=1.5)


class TestEvidenceSpan:
    """Test EvidenceSpan model."""

    def test_create_evidence_span(self) -> None:
        span = EvidenceSpan(
            source_doc_id="CEN23FA123",
            section="Probable Cause",
            verbatim_quote="The pilot's failure to maintain adequate airspeed...",
            source=DataSource.NTSB,
        )
        assert span.source == DataSource.NTSB
        assert len(span.verbatim_quote) > 0


class TestCausalTriple:
    """Test CausalTriple model."""

    def test_create_causal_triple(self) -> None:
        triple = CausalTriple(
            subject_type="HFACSFactor",
            subject_id="ACT-DE",
            predicate="CONTRIBUTED_TO",
            object_type="OccurrenceCategory",
            object_id="LOC-I",
            confidence=0.85,
        )
        assert triple.predicate == "CONTRIBUTED_TO"
        assert triple.confidence == 0.85


class TestExtractionResult:
    """Test ExtractionResult model."""

    def test_empty_extraction_result(self) -> None:
        result = ExtractionResult(
            source_id="CEN23FA123",
            source_type=DataSource.NTSB,
        )
        assert len(result.investigations) == 0
        assert len(result.causal_triples) == 0
        assert result.extraction_timestamp is not None
