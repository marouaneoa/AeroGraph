"""Tests for Knowledge Graph backends (Local & Neo4j) and Cross-Dataset Linker."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from aerograph.extraction.pipeline import ExtractionPipeline
from aerograph.graph.linker import CrossDatasetLinker
from aerograph.graph.store import LocalGraphStore, build_and_populate_local_graph
from aerograph.models.domain import (
    CICTTCode,
    IncidentReport,
    Investigation,
    OccurrenceCategory,
    Severity,
)


class TestLocalGraphStore:
    """Test LocalGraphStore ingestion, causal traversal, and persistence."""

    def test_paths_remain_scoped_after_persistence(self, tmp_path: Path) -> None:
        store, _ = build_and_populate_local_graph(tmp_path / "kg.json")
        case = "DCA23FA149"
        paths = store.get_causal_paths("RI", max_depth=3, source_id=case)
        assert [node["code"] for node in paths[0]["hfacs_chain"]] == ["PRE-AMS", "ACT-DE"]
        assert all(path["source_id"] == case for path in paths)
        assert all(path["evidence_span_ids"] for path in paths)

        other = next(edge for edge in store.edges if edge["type"] == "ENABLES")
        other_span = next(
            span
            for span in store.evidence_spans.values()
            if span["source_doc_id"] == "DCA24MA063" and span["section"] == "What We Found"
        )
        fake = {
            "source_doc_id": "DCA24MA063",
            "document_version": other_span["document_version"],
            "evidence_span_ids": [other_span["span_id"]],
        }
        store._add_edge("HFACSFactor", "SUP-IS", "ENABLES", "HFACSFactor", "PRE-AMS", fake)
        assert store.get_causal_paths("RI", source_id=case) == paths

        span = store.evidence_spans[other["props"]["evidence_span_ids"][0]]
        store.evidence_spans["fixture"] = {
            **span,
            "span_id": "fixture",
            "document_version": "f" * 64,
        }
        fake_version = {
            **other["props"],
            "document_version": "f" * 64,
            "evidence_span_ids": ["fixture"],
        }
        store._add_edge("HFACSFactor", "SUP-IS", "ENABLES", "HFACSFactor", "PRE-AMS", fake_version)
        assert store.get_causal_paths("RI", source_id=case) == paths
        assert store.get_causal_paths("RI", source_id="DCA24MA063") == []
        store.save()
        reloaded = LocalGraphStore(store.persist_path)
        assert reloaded.get_causal_paths("RI", source_id=case) == paths

    def test_build_and_populate_local_graph_from_samples(self, tmp_path: Path) -> None:
        graph_path = tmp_path / "kg.json"
        store, stats = build_and_populate_local_graph(persist_path=graph_path)
        assert stats["total_investigations"] == 11
        assert stats["total_incident_reports"] == 60
        assert stats["related_report_links"] >= 10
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
