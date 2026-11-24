"""Tests for Knowledge Graph backends (Local & Neo4j) and Cross-Dataset Linker."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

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
    FlightPhase,
    FlightPhaseCode,
    HFACSCategory,
    HFACSFactor,
    HFACSLevel,
    IncidentReport,
    Investigation,
    OccurrenceCategory,
    Severity,
)

from aerograph.extraction.pipeline import ExtractionPipeline
from aerograph.graph.client import GraphClient, GraphIngestor
from aerograph.graph.linker import CrossDatasetLinker
from aerograph.graph.store import LocalGraphStore, build_and_populate_local_graph


class TestLocalGraphStore:
    """Test LocalGraphStore ingestion, causal traversal, and persistence."""

    def test_ingest_extraction_and_causal_paths(self, tmp_path: Path) -> None:
        store = LocalGraphStore()
        result = ExtractionResult(
            source_id="CEN16MA036",
            source_type=DataSource.NTSB,
            investigations=[
                Investigation(
                    ntsb_id="CEN16MA036",
                    event_date=date(2015, 11, 10),
                    location="Akron, OH, USA",
                    severity=Severity.FATAL,
                    probable_cause_text="Unstabilized approach leading to stall.",
                )
            ],
            aircraft=[
                Aircraft(make="BAE", model="HS 125-700A", category=AircraftCategory.AIRPLANE)
            ],
            flight_phases=[FlightPhase(adrep_phase=FlightPhaseCode.APPROACH)],
            occurrence_categories=[OccurrenceCategory(cictt_code=CICTTCode.LOC_I)],
            hfacs_factors=[
                HFACSFactor(
                    level=HFACSLevel.ORGANIZATIONAL_INFLUENCES,
                    code=HFACSCategory.ORG_ORGANIZATIONAL_PROCESS,
                    label="Organizational Process",
                ),
                HFACSFactor(
                    level=HFACSLevel.UNSAFE_SUPERVISION,
                    code=HFACSCategory.SUP_INADEQUATE_SUPERVISION,
                    label="Inadequate Supervision",
                ),
                HFACSFactor(
                    level=HFACSLevel.UNSAFE_ACTS,
                    code=HFACSCategory.ACT_DECISION_ERROR,
                    label="Decision Error",
                ),
            ],
            evidence_spans=[
                EvidenceSpan(
                    source_doc_id="CEN16MA036",
                    section="Probable Cause",
                    verbatim_quote="Unstabilized approach leading to stall.",
                    source=DataSource.NTSB,
                )
            ],
            claims=[
                Claim(
                    statement="Crew deviated from SOP during localizer approach.",
                    status=ClaimStatus.ACTIVE,
                    confidence=0.9,
                    source_investigation_id="CEN16MA036",
                ),
                Claim(
                    statement="Preliminary report noted approach descent.",
                    status=ClaimStatus.SUPERSEDED,
                    confidence=0.6,
                    source_investigation_id="CEN16MA036",
                ),
            ],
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
                    predicate="ENABLES",
                    object_type="HFACSFactor",
                    object_id="ACT-DE",
                ),
                CausalTriple(
                    subject_type="HFACSFactor",
                    subject_id="ACT-DE",
                    predicate="CONTRIBUTED_TO",
                    object_type="OccurrenceCategory",
                    object_id="LOC-I",
                ),
            ],
        )

        store.ingest_extraction_result(result)
        stats = store.get_stats()
        assert stats["total_investigations"] == 1
        assert stats["total_aircraft"] == 1
        assert stats["total_claims"] == 2
        assert any(e["type"] == "SUPERSEDED_BY" for e in store.edges)

        paths = store.get_causal_paths("LOC-I", max_depth=3)
        assert len(paths) >= 1
        chain_codes = [node["code"] for node in paths[0]["hfacs_chain"]]
        assert chain_codes == ["ORG-OP", "SUP-IS", "ACT-DE"]

        save_path = tmp_path / "kg.json"
        store.save(save_path)
        reloaded = LocalGraphStore(persist_path=save_path)
        assert reloaded.get_stats()["total_investigations"] == 1
        subgraph = reloaded.get_subgraph(center_id="CEN16MA036")
        assert len(subgraph["nodes"]) >= 3
        assert len(subgraph["edges"]) >= 2

    def test_build_and_populate_local_graph_from_samples(self, tmp_path: Path) -> None:
        graph_path = tmp_path / "kg.json"
        store, stats = build_and_populate_local_graph(persist_path=graph_path)
        assert stats["total_investigations"] == 35
        assert stats["total_incident_reports"] == 60
        assert stats["cross_dataset_links"] >= 10
        assert graph_path.exists()
        assert store.get_investigation("DCA24MA063") is not None


class TestCrossDatasetLinker:
    """Test CrossDatasetLinker connecting ASRS near-misses to NTSB occurrences."""

    def test_links_asrs_runway_incursion_to_ntsb_ri(self) -> None:
        ext = ExtractionPipeline()
        asrs = ext.extract_from_incident_report(
            asrs_acn="2093064",
            synopsis="Air carrier Captain reported runway incursion risk at hold short line.",
            narrative_text=(
                "Communication breakdown with ATC in low visibility near the active runway "
                "hold short line caused loss of situational awareness."
            ),
            human_factors_hint=["Situational Awareness", "Communication Breakdown"],
        )
        asrs.incident_reports = [
            IncidentReport(
                asrs_acn="2093064",
                synopsis="Runway incursion risk at hold short line.",
                narrative="Communication breakdown with ATC in low visibility.",
            )
        ]

        ntsb = ext.extract_from_investigation(
            ntsb_id="DCA23FA149",
            narrative_text=(
                "Controller expectation bias and loss of situational awareness in low visibility "
                "fog caused loss of separation on the runway."
            ),
            probable_cause="Controller incorrect assumption resulting in runway incursion.",
            seed_occurrences=[OccurrenceCategory(cictt_code=CICTTCode.RI)],
        )
        ntsb.investigations = [
            Investigation(
                ntsb_id="DCA23FA149",
                event_date=date(2023, 2, 4),
                location="Austin, TX, USA",
                severity=Severity.NONE,
                probable_cause_text="Runway incursion loss of separation.",
            )
        ]

        links = CrossDatasetLinker(min_score=0.2).link([asrs], [ntsb])
        assert len(links) >= 1
        assert any(lnk.target_cictt_code == "RI" for lnk in links)
        assert "DCA23FA149" in links[0].linked_ntsb_ids


class TestNeo4jIngestorMocked:
    """Test Neo4j GraphIngestor Cypher calls with mocked GraphClient."""

    def test_ingest_extraction_result_executes_cypher(self) -> None:
        mock_client = MagicMock(spec=GraphClient)
        ingestor = GraphIngestor(mock_client)

        res = ExtractionResult(
            source_id="DCA18MA142",
            source_type=DataSource.NTSB,
            investigations=[
                Investigation(
                    ntsb_id="DCA18MA142",
                    event_date=date(2018, 4, 17),
                    location="Philadelphia, PA, USA",
                    severity=Severity.FATAL,
                )
            ],
            occurrence_categories=[OccurrenceCategory(cictt_code=CICTTCode.SCF_PP)],
            evidence_spans=[
                EvidenceSpan(
                    source_doc_id="DCA18MA142",
                    verbatim_quote="Low-cycle fatigue crack in fan blade.",
                    source=DataSource.NTSB,
                )
            ],
            claims=[
                Claim(
                    statement="Fatigue crack fractured fan blade.",
                    status=ClaimStatus.ACTIVE,
                )
            ],
        )

        ingestor.ingest_extraction_result(res)
        assert mock_client.run_write.call_count >= 5
