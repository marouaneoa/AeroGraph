"""Quantitative evaluation benchmark: Naive Vector RAG vs. AeroGraph Graph-RAG.

Evaluates both systems across a curated aviation safety QA benchmark covering:
1. Single-hop factual investigation queries
2. Multi-hop organizational-to-cockpit causal chain queries (HFACS -> CICTT)
3. Cross-dataset precursor queries (ASRS -> NTSB)
4. Unanswerable / out-of-scope queries testing fail-closed abstention
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aerograph.config import PROJECT_ROOT
from aerograph.graph.store import GraphStore, get_graph_store
from aerograph.rag.engine import GraphRAGEngine, NaiveVectorRAG, RAGResponse
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_BENCHMARK_PATH = PROJECT_ROOT / "data" / "benchmark" / "qa_benchmark.json"


@dataclass
class BenchmarkMetrics:
    """Aggregate comparison metrics for a RAG system."""

    system_name: str
    total_questions: int
    answerable_count: int
    unanswerable_count: int
    multihop_causal_recall: float
    citation_precision: float
    hallucination_rate: float
    abstention_accuracy: float
    answer_recall: float
    details: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_name": self.system_name,
            "total_questions": self.total_questions,
            "answerable_count": self.answerable_count,
            "unanswerable_count": self.unanswerable_count,
            "multihop_causal_recall": round(self.multihop_causal_recall, 4),
            "citation_precision": round(self.citation_precision, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "abstention_accuracy": round(self.abstention_accuracy, 4),
            "answer_recall": round(self.answer_recall, 4),
        }


class BenchmarkRunner:
    """Runs quantitative evaluation comparing Naive Vector RAG vs. AeroGraph Graph-RAG."""

    def __init__(
        self,
        store: GraphStore | None = None,
        benchmark_path: Path | None = None,
    ) -> None:
        self.store = store or get_graph_store(prefer_neo4j=False)
        self.benchmark_path = benchmark_path or DEFAULT_BENCHMARK_PATH

    def load_questions(self) -> list[dict[str, Any]]:
        """Load benchmark QA items from JSON."""
        data = json.loads(self.benchmark_path.read_text(encoding="utf-8"))
        return list(data)

    def run(self) -> dict[str, BenchmarkMetrics]:
        """Run evaluation on both NaiveVectorRAG and GraphRAGEngine."""
        questions = self.load_questions()
        graph_rag = GraphRAGEngine(store=self.store)
        naive_rag = NaiveVectorRAG(store=self.store)

        graph_metrics = self._evaluate_system("AeroGraph Graph-RAG", graph_rag, questions)
        naive_metrics = self._evaluate_system("Naive Vector RAG", naive_rag, questions)

        logger.info(
            f"Benchmark complete ({len(questions)} questions): "
            f"Graph-RAG causal={graph_metrics.multihop_causal_recall:.2%}, "
            f"Naive causal={naive_metrics.multihop_causal_recall:.2%}"
        )
        return {
            "graph_rag": graph_metrics,
            "naive_rag": naive_metrics,
        }

    def _evaluate_system(
        self,
        name: str,
        engine: GraphRAGEngine | NaiveVectorRAG,
        questions: list[dict[str, Any]],
    ) -> BenchmarkMetrics:
        """Score one RAG system across all benchmark questions."""
        answerable = [q for q in questions if not q.get("should_abstain", False)]
        unanswerable = [q for q in questions if q.get("should_abstain", False)]

        answer_recalls: list[float] = []
        causal_recalls: list[float] = []
        citation_precisions: list[float] = []
        hallucinations = 0
        correct_abstentions = 0
        details: list[dict[str, Any]] = []

        for q in questions:
            resp: RAGResponse = engine.query(q["question"])
            should_abstain = bool(q.get("should_abstain", False))

            if should_abstain:
                if resp.is_abstention:
                    correct_abstentions += 1
                else:
                    # Answering an unanswerable query with fabricated relevance is a hallucination
                    hallucinations += 1
                details.append(
                    {
                        "id": q["id"],
                        "category": q["category"],
                        "should_abstain": True,
                        "abstained": resp.is_abstention,
                    }
                )
                continue

            # Answerable question scoring
            if resp.is_abstention:
                answer_recalls.append(0.0)
                if q.get("expected_hfacs") or q["category"] in ("multi_hop", "cross_dataset"):
                    causal_recalls.append(0.0)
                citation_precisions.append(0.0)
                continue

            # Check answer keyword recall
            expected_kws = [kw.lower() for kw in q.get("expected_keywords", [])]
            ans_low = resp.answer.lower()
            if expected_kws:
                hits = sum(1 for kw in expected_kws if kw in ans_low)
                answer_recalls.append(hits / len(expected_kws))

            # Check multi-hop HFACS / precursor causal recall
            expected_hfacs = set(q.get("expected_hfacs", []))
            if expected_hfacs or q["category"] in ("multi_hop", "cross_dataset"):
                found_hfacs: set[str] = set()
                for path in resp.causal_path:
                    for node in path.get("hfacs_chain", []):
                        found_hfacs.add(node.get("code", ""))
                for code in expected_hfacs:
                    if code.lower() in ans_low:
                        found_hfacs.add(code)

                if expected_hfacs:
                    causal_recalls.append(len(found_hfacs & expected_hfacs) / len(expected_hfacs))
                elif q["category"] == "cross_dataset":
                    has_cross = resp.precursor_count > 0 or "asrs" in ans_low
                    causal_recalls.append(1.0 if has_cross else 0.0)

            # Check citation precision against expected source_ids & verbatim grounding
            expected_sources = set(q.get("expected_sources", []))
            cited_sources = [c.get("source_id", "") for c in resp.citations]
            if cited_sources:
                if expected_sources:
                    relevant_cits = sum(1 for s in cited_sources if s in expected_sources)
                    cit_prec = relevant_cits / len(cited_sources)
                else:
                    cit_prec = 1.0
                citation_precisions.append(cit_prec)
                # Verify verbatim evidence span presence (no fabricated quotes)
                if not any(len(c.get("verbatim_quote", "")) >= 10 for c in resp.citations):
                    hallucinations += 1
            else:
                citation_precisions.append(0.0)
                hallucinations += 1

            details.append(
                {
                    "id": q["id"],
                    "category": q["category"],
                    "should_abstain": False,
                    "abstained": resp.is_abstention,
                    "cited_sources": cited_sources[:4],
                }
            )

        # Total hallucination rate across all evaluated queries
        total_n = max(1, len(questions))
        return BenchmarkMetrics(
            system_name=name,
            total_questions=len(questions),
            answerable_count=len(answerable),
            unanswerable_count=len(unanswerable),
            multihop_causal_recall=sum(causal_recalls) / max(1, len(causal_recalls)),
            citation_precision=sum(citation_precisions) / max(1, len(citation_precisions)),
            hallucination_rate=hallucinations / total_n,
            abstention_accuracy=correct_abstentions / max(1, len(unanswerable)),
            answer_recall=sum(answer_recalls) / max(1, len(answer_recalls)),
            details=details,
        )

    @staticmethod
    def format_markdown_table(results: dict[str, BenchmarkMetrics]) -> str:
        """Render evaluation metrics as a GitHub-flavored Markdown comparison table."""
        g = results["graph_rag"]
        n = results["naive_rag"]
        lines = [
            f"| Metric ({g.total_questions}-Question Benchmark) "
            "| Naive Vector RAG | AeroGraph Graph-RAG |",
            "| :--- | :---: | :---: |",
            f"| **Answer Keyword Recall** | {n.answer_recall:.1%} | {g.answer_recall:.1%} |",
            (
                f"| **Multi-Hop Causal Recall** | {n.multihop_causal_recall:.1%} "
                f"| {g.multihop_causal_recall:.1%} |"
            ),
            (
                f"| **Citation Precision** | {n.citation_precision:.1%} "
                f"| {g.citation_precision:.1%} |"
            ),
            (
                f"| **Hallucination / Unsupported Rate** | {n.hallucination_rate:.1%} "
                f"| {g.hallucination_rate:.1%} |"
            ),
            (
                f"| **Fail-Closed Abstention Accuracy** | {n.abstention_accuracy:.1%} "
                f"| {g.abstention_accuracy:.1%} |"
            ),
        ]
        return "\n".join(lines)
