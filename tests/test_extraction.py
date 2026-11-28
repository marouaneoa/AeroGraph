"""Tests for ontology-grounded extraction pipeline."""

from __future__ import annotations

from datetime import date

from aerograph.extraction.pipeline import ExtractionPipeline
from aerograph.models.domain import (
    Aircraft,
    AircraftCategory,
    CICTTCode,
    ClaimStatus,
    FlightPhase,
    FlightPhaseCode,
    Investigation,
    OccurrenceCategory,
    Severity,
)


class TestExtractionPipeline:
    """Test extraction pipeline in ontology-grounded local mode."""

    def test_extract_candidate_taxonomy_and_grounding(self) -> None:
        pipeline = ExtractionPipeline()
        narrative = (
            "Execuflight flight 1526 impacted an apartment building during a localizer approach. "
            "Contributing organizational factors included the operator casual attitude toward "
            "standard operating procedure compliance, inadequate hiring and operational oversight, "
            "and absence of a formal safety program. The flight crew made multiple deviations from "
            "standard operating procedures leading to an unstabilized approach and aerodynamic "
            "stall."
        )
        probable_cause = (
            "The flight crew mismanagement of the approach and multiple deviations from standard "
            "operating procedures leading to an unstabilized approach and aerodynamic stall."
        )

        result = pipeline.extract_from_investigation(
            ntsb_id="CEN16MA036",
            narrative_text=narrative,
            probable_cause=probable_cause,
        )

        hfacs_codes = {f.code.value for f in result.hfacs_factors}
        assert "ORG-OP" in hfacs_codes or "ORG-OC" in hfacs_codes
        assert "SUP-IS" in hfacs_codes
        assert "ACT-DE" in hfacs_codes or "ACT-RV" in hfacs_codes

        cictt_codes = {o.cictt_code for o in result.occurrence_categories}
        assert CICTTCode.LOC_I in cictt_codes

        enables_triples = [t for t in result.causal_triples if t.predicate == "ENABLES"]
        assert not enables_triples

        # Verify verbatim EvidenceSpan grounding
        assert len(result.evidence_spans) >= 1
        assert result.evidence_spans[0].char_start is not None
        assert result.evidence_spans[0].char_end is not None

    def test_extract_preliminary_superseding_claim(self) -> None:
        pipeline = ExtractionPipeline()
        result = pipeline.extract_from_investigation(
            ntsb_id="DCA24MA063",
            narrative_text=(
                "Organizational process breakdowns in manufacturing rework documentation "
                "and inadequate quality control supervision failed to detect missing bolts."
            ),
            probable_cause=(
                "In-flight separation of the left mid exit door plug due to missing bolts."
            ),
            prelim_narrative=(
                "Preliminary report noted four retaining bolts were missing prior to departure."
            ),
        )
        statuses = {c.status for c in result.claims}
        assert ClaimStatus.ACTIVE in statuses
        assert ClaimStatus.SUPERSEDED in statuses

    def test_extract_and_validate_passes_shacl(self) -> None:
        pipeline = ExtractionPipeline()
        inv = Investigation(
            ntsb_id="DCA24MA063",
            event_date=date(2024, 1, 5),
            location="Portland, OR, USA",
            severity=Severity.MINOR,
            probable_cause_text=(
                "In-flight separation of the left mid exit door plug due to inadequate "
                "training and oversight."
            ),
        )
        result = pipeline.extract_from_investigation(
            ntsb_id="DCA24MA063",
            narrative_text="Organizational process failures in rework documentation.",
            probable_cause=inv.probable_cause_text,
            seed_occurrences=[OccurrenceCategory(cictt_code=CICTTCode.SCF_NP)],
            seed_phases=[FlightPhase(adrep_phase=FlightPhaseCode.INITIAL_CLIMB)],
        )
        result.investigations = [inv]
        result.aircraft = [
            Aircraft(make="BOEING", model="737-9", category=AircraftCategory.AIRPLANE)
        ]

        source_text = (
            f"Probable Cause: {inv.probable_cause_text}\n\n"
            "Analysis Narrative: Organizational process failures in rework documentation."
        )
        report = pipeline.extract_and_validate(result, source_text=source_text)
        assert report.validation_result.is_valid
        assert report.rejected_count == 0

    def test_extract_from_asrs_keeps_taxonomy_without_causal_links(self) -> None:
        pipeline = ExtractionPipeline()
        result = pipeline.extract_from_incident_report(
            asrs_acn="2093064",
            synopsis="Air carrier Captain reported runway incursion risk at ILS hold short line.",
            narrative_text=(
                "Communication breakdown between flight crew and ATC during taxi in low visibility "
                "near the hold short line."
            ),
            human_factors_hint=["Situational Awareness", "Communication Breakdown"],
        )
        precursors = [t for t in result.causal_triples if t.predicate == "PRECURSOR_FOR"]
        assert not precursors
        assert CICTTCode.RI in {item.cictt_code for item in result.occurrence_categories}
        hfacs_codes = {f.code.value for f in result.hfacs_factors}
        assert "PRE-CRM" in hfacs_codes
        assert "PRE-AMS" in hfacs_codes
