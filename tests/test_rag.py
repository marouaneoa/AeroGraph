"""Tests for Hybrid Graph-RAG, fail-closed abstention, and Benchmark suite."""

from __future__ import annotations

from aerograph.evaluation.benchmark import BenchmarkRunner
from aerograph.graph.store import LocalGraphStore, build_and_populate_local_graph
from aerograph.rag.engine import GraphRAGEngine, NaiveVectorRAG


class TestGraphRAGEngine:
    """Test GraphRAGEngine retrieval, grounding, and fail-closed abstention."""

    def test_abstains_on_empty_graph(self) -> None:
        engine = GraphRAGEngine(store=LocalGraphStore())
        resp = engine.query("What caused LOC-I accidents?")
        assert resp.is_abstention is True
        assert resp.abstention_reason is not None

    def test_grounded_multihop_answer_with_citations(self) -> None:
        store, _ = build_and_populate_local_graph()
        engine = GraphRAGEngine(store=store)
        resp = engine.query(
            "Trace HFACS organizational and supervisory causes of LOC-I in CEN16MA036."
        )
        assert resp.is_abstention is False
        assert len(resp.citations) >= 1
        assert len(resp.causal_path) >= 1
        assert any(c["source_id"] == "CEN16MA036" for c in resp.citations)

    def test_abstains_on_out_of_scope_query(self) -> None:
        store, _ = build_and_populate_local_graph()
        engine = GraphRAGEngine(store=store)
        resp = engine.query("What caused the 2099 Mars Orbital Shuttle crash?")
        assert resp.is_abstention is True

    def test_naive_vector_rag_baseline_does_not_abstain(self) -> None:
        store, _ = build_and_populate_local_graph()
        baseline = NaiveVectorRAG(store=store)
        resp = baseline.query("What caused the 2099 Mars Orbital Shuttle crash?")
        assert resp.is_abstention is False
        assert resp.causal_path == []


class TestBenchmarkRunner:
    """Test quantitative Graph-RAG vs Naive Vector RAG evaluation benchmark."""

    def test_benchmark_50_questions(self) -> None:
        store, _ = build_and_populate_local_graph()
        runner = BenchmarkRunner(store=store)
        results = runner.run()

        g = results["graph_rag"]
        n = results["naive_rag"]

        assert g.total_questions == 50
        assert g.multihop_causal_recall > n.multihop_causal_recall
        assert g.abstention_accuracy > n.abstention_accuracy
        assert g.hallucination_rate < n.hallucination_rate

        table = runner.format_markdown_table(results)
        assert "AeroGraph Graph-RAG" in table
        assert "Naive Vector RAG" in table
