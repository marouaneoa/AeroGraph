"""Regression tests for evidence gating and the benchmark."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from aerograph.evaluation.benchmark import HOLDOUT_BENCHMARK_PATH, BenchmarkRunner
from aerograph.graph.store import LocalGraphStore, build_and_populate_local_graph
from aerograph.ingestion.corpus import attach_source_sections, release_extractions
from aerograph.rag.engine import GraphRAGEngine, NaiveVectorRAG


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> LocalGraphStore:
    graph_path = tmp_path_factory.mktemp("rag") / "graph.json"
    return build_and_populate_local_graph(graph_path)[0]


def test_empty_graph_abstains() -> None:
    answer = GraphRAGEngine(LocalGraphStore()).query("What caused DCA24MA063?")
    assert answer.is_abstention
    assert not answer.citations


def test_reviewed_multi_hop_path(store: LocalGraphStore) -> None:
    answer = GraphRAGEngine(store).query("Show reviewed causal paths for DCA23FA149.")
    assert not answer.is_abstention
    path = answer.causal_path[0]
    assert [node["code"] for node in path["hfacs_chain"]] == ["PRE-AMS", "ACT-DE"]
    assert path["target_code"] == "RI"
    assert {item["source_id"] for item in answer.citations} == {"DCA23FA149"}
    assert set(path["evidence_span_ids"]) <= {item["span_id"] for item in answer.citations}


@pytest.mark.parametrize(
    "question",
    [
        "What caused the 2099 Mars Orbital Shuttle crash?",
        "What caused DCA99MA999?",
        "What caused the door plug failure in DCA99MA999?",
        "What caused DCA24MA063 and who was on board?",
        "What caused ENG25LA053?",
    ],
)
def test_out_of_scope_queries_abstain(store: LocalGraphStore, question: str) -> None:
    answer = GraphRAGEngine(store).query(question)
    assert answer.is_abstention
    assert not answer.citations


def test_conflicting_final_versions_abstain() -> None:
    result = next(
        r for r in release_extractions(["ntsb"], 2024, 2024) if r.source_id == "DCA24MA063"
    )
    original = next(s for s in result.source_sections if s.section == "What We Found")
    text = "A conflicting final source attributes the incident to a separate cause."
    conflict = original.model_copy(
        update={
            "text": text,
            "text_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "document_version": "f" * 64,
        }
    )
    updated = result.model_copy(update={"claims": [], "evidence_spans": [], "causal_triples": []})
    attach_source_sections(updated, [original, conflict])
    local = LocalGraphStore()
    local.ingest_extraction_result(updated)
    answer = GraphRAGEngine(local).query("What caused DCA24MA063?")
    assert answer.is_abstention
    assert answer.abstention_reason and "conflict" in answer.abstention_reason.lower()


def test_preliminary_and_final_are_kept_distinct(store: LocalGraphStore) -> None:
    graph = GraphRAGEngine(store)
    final = graph.query("What caused DCA24MA063?")
    revision = graph.query("Compare preliminary and final reports for DCA24MA063.")
    assert [item["section"] for item in final.citations] == ["What We Found"]
    assert [item["section"] for item in revision.citations] == [
        "Preliminary Report",
        "What We Found",
    ]
    assert len({item["document_version"] for item in revision.citations}) == 2
    assert revision.superseded_notes


def test_text_baseline_does_not_return_graph_paths(store: LocalGraphStore) -> None:
    answer = NaiveVectorRAG(store).query("Show reviewed causal paths for DCA23FA149.")
    assert not answer.is_abstention
    assert not answer.causal_path


@pytest.mark.parametrize(("path", "size"), [(None, 50), (HOLDOUT_BENCHMARK_PATH, 20)])
def test_benchmark(store: LocalGraphStore, path: Path | None, size: int) -> None:
    runner = BenchmarkRunner(store, path)
    results = runner.run()
    graph = results["graph_rag"]
    text = results["text_rag"]
    assert graph.total_questions == size
    assert graph.provenance_precision == 1.0
    assert graph.whole_path_recall > text.whole_path_recall
    assert graph.correct_abstentions == graph.unanswerable_count
    assert graph.supported_answers >= 0.8 * graph.answerable_count
    assert graph.unsupported_answers == 0
    assert "TF-IDF text-only" in runner.format_markdown_table(results)
