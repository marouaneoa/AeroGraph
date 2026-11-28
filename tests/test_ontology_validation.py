"""Tests for neuro-symbolic OWL/SHACL validation gate."""

from __future__ import annotations

from pathlib import Path

import pytest
from rdflib import RDF, XSD, Graph, Literal, URIRef

from aerograph.ingestion.corpus import release_extractions
from aerograph.models.domain import (
    CausalTriple,
    ExtractionResult,
)
from aerograph.ontology.validator import AERO, OntologyManager


def _valid_extraction_result() -> ExtractionResult:
    return next(
        result
        for result in release_extractions(["ntsb"], 2024, 2024)
        if result.source_id == "DCA24MA063"
    )


class TestSHACLValidation:
    """Test suite for SHACL ontology validation."""

    def test_valid_extraction_passes_shacl(self) -> None:
        manager = OntologyManager()
        result = _valid_extraction_result()
        report = manager.validate_extraction_result(
            result,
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
            rejection_log_path=log_path,
        )
        assert report.accepted_count == 2
        assert len(report.rejected_triples) == 2
        assert log_path.exists()
        log_lines = log_path.read_text(encoding="utf-8").strip().splitlines()
        assert len(log_lines) == 2

    def test_claim_with_unrelated_linked_quote_is_rejected(self) -> None:
        manager = OntologyManager()
        result = _valid_extraction_result()
        result.claims[0].statement = "Weather caused this accident."
        report = manager.validate_extraction_result(result)
        assert len(report.rejected_claims) == 1
        assert "Weather caused" in report.rejected_claims[0]

    def test_mismatched_offsets_are_rejected(self) -> None:
        result = _valid_extraction_result()
        result.evidence_spans[0].char_end = 5
        report = OntologyManager().validate_extraction_result(result)
        assert len(report.validated_result.evidence_spans) == len(result.evidence_spans) - 1
        assert len(report.rejected_claims) == 1

    def test_missing_shapes_fail_closed(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="SHACL"):
            OntologyManager(shapes_path=tmp_path / "missing.ttl")
