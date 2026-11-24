"""Tests for neuro-symbolic OWL/SHACL validation gate."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from rdflib import RDF, XSD, Graph, Literal, URIRef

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
    HFACSCategory,
    HFACSFactor,
    HFACSLevel,
    Investigation,
    OccurrenceCategory,
    PropulsionType,
    Severity,
)
from aerograph.ontology.validator import AERO, OntologyManager


def _valid_extraction_result() -> ExtractionResult:
    """Create a valid ExtractionResult spanning HFACS Levels 4->2->1."""
    inv = Investigation(
        ntsb_id="DCA24MA063",
        event_date=date(2024, 1, 5),
        location="Portland, OR, USA",
        severity=Severity.MINOR,
        probable_cause_text="In-flight separation of the left mid exit door plug.",
    )
    ac = Aircraft(
        make="BOEING",
        model="737-9",
        category=AircraftCategory.AIRPLANE,
        propulsion_type=PropulsionType.TURBO_FAN,
    )
    occ = OccurrenceCategory(cictt_code=CICTTCode.SCF_NP)
    org = HFACSFactor(
        level=HFACSLevel.ORGANIZATIONAL_INFLUENCES,
        code=HFACSCategory.ORG_ORGANIZATIONAL_PROCESS,
        label="Organizational Process",
    )
    sup = HFACSFactor(
        level=HFACSLevel.UNSAFE_SUPERVISION,
        code=HFACSCategory.SUP_INADEQUATE_SUPERVISION,
        label="Inadequate Supervision",
    )
    span = EvidenceSpan(
        source_doc_id="DCA24MA063",
        section="Probable Cause",
        verbatim_quote="In-flight separation of the left mid exit door plug.",
        source=DataSource.NTSB,
    )
    claim = Claim(
        statement="Organizational process and oversight failures led to missing door plug bolts.",
        status=ClaimStatus.ACTIVE,
        confidence=0.92,
        source_investigation_id="DCA24MA063",
    )
    return ExtractionResult(
        source_id="DCA24MA063",
        source_type=DataSource.NTSB,
        investigations=[inv],
        aircraft=[ac],
        occurrence_categories=[occ],
        hfacs_factors=[org, sup],
        evidence_spans=[span],
        claims=[claim],
        causal_triples=[
            CausalTriple(
                subject_type="HFACSFactor",
                subject_id="ORG-OP",
                predicate="ENABLES",
                object_type="HFACSFactor",
                object_id="SUP-IS",
            ),
            CausalTriple(
                subject_type="HFACSFactor",
                subject_id="SUP-IS",
                predicate="CONTRIBUTED_TO",
                object_type="OccurrenceCategory",
                object_id="SCF-NP",
            ),
        ],
    )


class TestSHACLValidation:
    """Test suite for SHACL ontology validation."""

    def test_valid_extraction_passes_shacl(self) -> None:
        manager = OntologyManager()
        result = _valid_extraction_result()
        report = manager.validate_extraction_result(
            result,
            source_text="In-flight separation of the left mid exit door plug.",
        )
        assert report.validation_result.is_valid
        assert report.rejected_count == 0
        assert report.accepted_count == 2

    def test_shacl_sparql_rejects_reverse_causal_direction(self) -> None:
        """Level 1 ACT-DE enabling Level 4 ORG-RM violates SHACL-SPARQL rule."""
        manager = OntologyManager()
        g = Graph()
        g.bind("aero", AERO)

        act_node = URIRef("http://aerograph.dev/data/hfacs/ACT-DE")
        g.add((act_node, RDF.type, AERO.HFACSFactor))
        g.add((act_node, AERO.hfacs_level, Literal(1, datatype=XSD.integer)))
        g.add((act_node, AERO.hfacs_code, Literal("ACT-DE")))
        g.add((act_node, AERO.label, Literal("Decision Error")))

        org_node = URIRef("http://aerograph.dev/data/hfacs/ORG-RM")
        g.add((org_node, RDF.type, AERO.HFACSFactor))
        g.add((org_node, AERO.hfacs_level, Literal(4, datatype=XSD.integer)))
        g.add((org_node, AERO.hfacs_code, Literal("ORG-RM")))
        g.add((org_node, AERO.label, Literal("Resource Management")))

        # Invalid reverse causal direction: Level 1 -> Level 4
        g.add((act_node, AERO.enables, org_node))

        validation = manager.validate_data_graph(g)
        assert not validation.is_valid
        assert any("Invalid causal direction" in v.message for v in validation.violations)

    def test_shacl_rejects_untyped_cictt_code(self) -> None:
        """OccurrenceCategory with invalid code should fail SHACL."""
        manager = OntologyManager()
        g = Graph()
        g.bind("aero", AERO)

        occ = URIRef("http://aerograph.dev/data/cictt/FAKE")
        g.add((occ, RDF.type, AERO.OccurrenceCategory))
        g.add((occ, AERO.cictt_code, Literal("FAKE-CODE")))

        validation = manager.validate_data_graph(g)
        assert not validation.is_valid

    def test_validation_gate_quarantines_invalid_triples_and_logs(self, tmp_path: Path) -> None:
        """Invalid causal triples and ungrounded claims are quarantined and logged."""
        manager = OntologyManager()
        result = _valid_extraction_result()
        result.causal_triples.extend(
            [
                CausalTriple(
                    subject_type="HFACSFactor",
                    subject_id="ACT-DE",
                    predicate="ENABLES",
                    object_type="HFACSFactor",
                    object_id="ORG-OP",
                ),
                CausalTriple(
                    subject_type="HFACSFactor",
                    subject_id="ACT-DE",
                    predicate="CONTRIBUTED_TO",
                    object_type="OccurrenceCategory",
                    object_id="INVALID_CAT",
                ),
            ]
        )

        log_path = tmp_path / "rejected_triples.jsonl"
        report = manager.validate_extraction_result(
            result,
            source_text="In-flight separation of the left mid exit door plug.",
            rejection_log_path=log_path,
        )
        assert report.accepted_count == 2
        assert len(report.rejected_triples) == 2
        assert log_path.exists()
        log_lines = log_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(log_lines) == 2

    def test_claim_without_source_evidence_is_rejected(self) -> None:
        """Claims referencing fabricated verbatim quotes fail grounding check."""
        manager = OntologyManager()
        result = _valid_extraction_result()
        report = manager.validate_extraction_result(
            result,
            source_text="Completely unrelated text with no door plug mention.",
        )
        assert len(report.validated_result.evidence_spans) == 0
        assert len(report.rejected_claims) == 1
