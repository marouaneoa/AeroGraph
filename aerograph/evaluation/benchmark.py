"""Evaluate verified claims, citation provenance, complete paths, and abstention."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from aerograph.config import RESOURCE_ROOT
from aerograph.graph.store import GraphStore, get_graph_store
from aerograph.ingestion.corpus import read_corpus
from aerograph.models.domain import DataSource, SourceSection
from aerograph.rag.engine import GraphRAGEngine, NaiveVectorRAG, RAGResponse

BENCHMARK_DIR = RESOURCE_ROOT / "data" / "benchmark"
DEFAULT_BENCHMARK_PATH = BENCHMARK_DIR / "qa_benchmark.json"
HOLDOUT_BENCHMARK_PATH = BENCHMARK_DIR / "qa_holdout.json"


class ExpectedClaim(BaseModel):
    source_id: str
    section: str
    contains: str = Field(min_length=5)

    def matches(self, citation: dict[str, Any]) -> bool:
        return (
            citation["source_id"] == self.source_id
            and citation["section"] == self.section
            and self.contains.casefold() in citation["verbatim_quote"].casefold()
        )


class BenchmarkQuestion(BaseModel):
    id: str
    question: str
    category: Literal["findings", "narrative", "causal_path", "related", "revision", "abstention"]
    should_abstain: bool = False
    expected_claims: list[ExpectedClaim] = Field(default_factory=list)
    expected_paths: list[list[str]] = Field(default_factory=list)
    related_ids: list[str] = Field(default_factory=list)
    source_id: str | None = None


@dataclass
class BenchmarkMetrics:
    system_name: str
    total_questions: int
    answerable_count: int
    unanswerable_count: int
    supported_answers: int
    correct_abstentions: int
    unsupported_answers: int
    claim_recall: float
    provenance_precision: float
    citation_precision: float
    whole_path_recall: float
    whole_path_precision: float
    details: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BenchmarkRunner:
    def __init__(
        self,
        store: GraphStore | None = None,
        benchmark_path: Path | None = None,
    ) -> None:
        self.store = store if store is not None else get_graph_store(prefer_neo4j=False)
        self.benchmark_path = benchmark_path or DEFAULT_BENCHMARK_PATH
        self.corpus = read_corpus()

    def load_questions(self) -> list[BenchmarkQuestion]:
        data = json.loads(self.benchmark_path.read_text(encoding="utf-8"))
        questions = [BenchmarkQuestion.model_validate(item) for item in data]
        if len({question.id for question in questions}) != len(questions):
            raise ValueError("Duplicate question IDs in the benchmark.")
        for question in questions:
            if not question.should_abstain and not (
                question.expected_claims or question.related_ids or question.expected_paths
            ):
                raise ValueError(f"Benchmark question {question.id} has no gold evidence.")
        return questions

    def run(self) -> dict[str, BenchmarkMetrics]:
        questions = self.load_questions()
        return {
            "graph_rag": self._evaluate(
                "AeroGraph Graph-RAG", GraphRAGEngine(self.store), questions
            ),
            "text_rag": self._evaluate("TF-IDF text-only", NaiveVectorRAG(self.store), questions),
        }

    def _evaluate(
        self,
        label: str,
        engine: GraphRAGEngine | NaiveVectorRAG,
        questions: list[BenchmarkQuestion],
    ) -> BenchmarkMetrics:
        details = [self._score(question, engine.query(question.question)) for question in questions]
        return BenchmarkMetrics(
            system_name=label,
            total_questions=len(questions),
            answerable_count=sum(not question.should_abstain for question in questions),
            unanswerable_count=sum(question.should_abstain for question in questions),
            supported_answers=sum(row["supported_answer"] for row in details),
            correct_abstentions=sum(row["correct_abstention"] for row in details),
            unsupported_answers=sum(row["unsupported_answer"] for row in details),
            claim_recall=ratio(details, "claims_supported", "claims_expected"),
            provenance_precision=ratio(details, "citations_verified", "citations_total"),
            citation_precision=ratio(details, "citations_relevant", "citations_total"),
            whole_path_recall=ratio(details, "paths_correct", "paths_expected"),
            whole_path_precision=ratio(details, "paths_correct", "paths_returned"),
            details=details,
        )

    def _score(self, question: BenchmarkQuestion, result: RAGResponse) -> dict[str, Any]:
        verified = {
            item["span_id"]: item for item in result.citations if verify_citation(item, self.corpus)
        }
        expected = {tuple(path) for path in question.expected_paths}
        paths = {
            (*[node["code"] for node in path["hfacs_chain"]], path["target_code"])
            for path in result.causal_path
            if valid_path_scope(path, question, verified)
        }
        report_ids = {row["asrs_acn"] for row in result.related_reports}
        related_verified = {
            row["asrs_acn"]
            for row in result.related_reports
            if row["ntsb_id"] == question.source_id
            and row["span_id"] in verified
            and verified[row["span_id"]]["source_id"] == row["asrs_acn"]
            and verified[row["span_id"]]["section"] == "Synopsis"
        }
        matched_claims = sum(
            any(claim.matches(item) for item in verified.values())
            for claim in question.expected_claims
        )
        relevant = sum(
            any(claim.matches(item) for claim in question.expected_claims)
            or (item["source_id"] in related_verified and item["source_id"] in question.related_ids)
            or (
                any(
                    item["span_id"] in path["evidence_span_ids"]
                    and (*[node["code"] for node in path["hfacs_chain"]], path["target_code"])
                    in expected
                    and valid_path_scope(path, question, verified)
                    for path in result.causal_path
                )
            )
            for item in verified.values()
        )

        correct_abstention = question.should_abstain and result.is_abstention
        related_ok = (
            bool(report_ids)
            and report_ids == related_verified
            and report_ids <= set(question.related_ids)
            if question.related_ids
            else not report_ids
        )
        if question.category in {"findings", "narrative"}:
            _, separator, quote = result.answer.partition("\n\n")
            answer_grounded = bool(separator) and any(
                quote == item["verbatim_quote"] for item in verified.values()
            )
        else:
            answer_grounded = bool(result.answer)
        supported = (
            not question.should_abstain
            and not result.is_abstention
            and answer_grounded
            and len(verified) == len(result.citations) > 0
            and relevant == len(result.citations)
            and matched_claims == len(question.expected_claims)
            and paths == expected
            and len(result.causal_path) == len(paths)
            and related_ok
        )
        return {
            "id": question.id,
            "question": question.question,
            "category": question.category,
            "should_abstain": question.should_abstain,
            "abstained": result.is_abstention,
            "correct_abstention": correct_abstention,
            "supported_answer": supported,
            "unsupported_answer": not result.is_abstention and not supported,
            "claims_expected": len(question.expected_claims),
            "claims_supported": matched_claims,
            "citations_total": len(result.citations),
            "citations_verified": len(verified),
            "citations_relevant": relevant,
            "paths_expected": len(expected),
            "paths_returned": len(result.causal_path),
            "paths_correct": len(expected & paths),
            "cited_sources": sorted({item["source_id"] for item in result.citations}),
        }

    @staticmethod
    def format_markdown_table(results: dict[str, BenchmarkMetrics]) -> str:
        graph, text = results["graph_rag"], results["text_rag"]
        lines = [
            f"| Metric ({graph.total_questions} questions) | {text.system_name} "
            f"| {graph.system_name} |",
            "| :--- | ---: | ---: |",
        ]
        for title, field, total in (
            ("Fully supported answers", "supported_answers", "answerable_count"),
            ("Correct abstentions", "correct_abstentions", "unanswerable_count"),
            ("Unsupported answers", "unsupported_answers", "total_questions"),
        ):
            lines.append(
                f"| {title} | {getattr(text, field)}/{getattr(text, total)} "
                f"| {getattr(graph, field)}/{getattr(graph, total)} |"
            )
        for title, field in (
            ("Claim evidence recall", "claim_recall"),
            ("Exact citation provenance", "provenance_precision"),
            ("Relevant citations", "citation_precision"),
            ("Whole-path recall", "whole_path_recall"),
            ("Whole-path precision", "whole_path_precision"),
        ):
            lines.append(f"| {title} | {getattr(text, field):.1%} | {getattr(graph, field):.1%} |")
        return "\n".join(lines)


def ratio(rows: list[dict[str, Any]], numerator: str, denominator: str) -> float:
    total = sum(row[denominator] for row in rows)
    return sum(row[numerator] for row in rows) / total if total else 0.0


def verify_citation(
    item: dict[str, Any], corpus: dict[str, tuple[DataSource, list[SourceSection]]]
) -> bool:
    record = corpus.get(item["source_id"])
    if record is None or record[0].value != item["source_type"]:
        return False
    start, end = item["char_start"], item["char_end"]
    for section in record[1]:
        if (
            str(section.source_url) == item["source_url"]
            and section.document_version == item["document_version"]
            and section.section == item["section"]
            and section.page == item["page"]
            and 0 <= start < end <= len(section.text)
            and section.text[start:end] == item["verbatim_quote"]
            and section.locate(item["source_id"], record[0], item["verbatim_quote"]).span_id
            == item["span_id"]
        ):
            return True
    return False


def valid_path_scope(
    path: dict[str, Any], question: BenchmarkQuestion, verified: dict[str, dict[str, Any]]
) -> bool:
    return (
        path["source_id"] == question.source_id
        and bool(path["evidence_span_ids"])
        and all(
            span_id in verified
            and verified[span_id]["source_id"] == path["source_id"]
            and verified[span_id]["document_version"] == path["document_version"]
            and any(claim.matches(verified[span_id]) for claim in question.expected_claims)
            for span_id in path["evidence_span_ids"]
        )
    )
