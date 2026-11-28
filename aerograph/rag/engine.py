"""Evidence-gated, deterministic Graph-RAG for the portfolio corpus."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Literal

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from aerograph.graph.store import GraphStore, get_graph_store
from aerograph.ingestion.corpus import FINDINGS_SECTIONS, NARRATIVE_SECTIONS
from aerograph.models.domain import ClaimStatus

NTSB_ID = r"[A-Z]{3}\d{2}[A-Z]{2}\d{3}"
ASRS_ID = r"\d{6,8}"
EXPLICIT_ID = re.compile(rf"\b({NTSB_ID}|{ASRS_ID})\b", re.IGNORECASE)
EVIDENCE_BUDGET = 8
Intent = Literal["findings", "narrative", "hfacs", "related", "revision"]

CASE = r"(?:(?:ntsb (?:case |investigation )?|case )?\{id\})"
REPORT = r"(?:asrs (?:acn |report )?\{id\}|(?:acn |report )?\{id\})"
INTENT_PATTERNS: dict[Intent, tuple[str, ...]] = {
    "findings": (
        rf"what (?:was|is) the (?:official |ntsb )?probable cause (?:of|for|in) {CASE}",
        rf"what caused {CASE}",
        r"(?:give me |show |quote |summarize )?(?:the )?(?:final )?"
        rf"(?:findings|probable cause) (?:for|of|in) {CASE}",
        rf"what (?:did the ntsb find|did investigators determine) (?:in|for) {CASE}",
    ),
    "narrative": (
        rf"what happened (?:in|on|during) {CASE}",
        rf"(?:describe|summarize|show me the narrative for) {CASE}",
        rf"what (?:did|does) {REPORT} (?:report|say|describe)",
        rf"(?:summarize|show|quote) {REPORT}",
    ),
    "hfacs": (
        r"(?:show|trace|list|give me) (?:the )?(?:verified |reviewed )?"
        rf"(?:hfacs )?causal (?:paths|chains) (?:for|in) {CASE}",
        rf"what hfacs factors (?:contributed to|are documented for) {CASE}",
        rf"which hfacs factors (?:are recorded|were identified) (?:in|for) {CASE}",
    ),
    "related": (
        r"(?:show|list|find) (?:me )?(?:the )?(?:related |similar )?"
        rf"asrs reports (?:for|related to) {CASE}",
        rf"which asrs reports (?:are related to|resemble) {CASE}",
    ),
    "revision": (
        rf"(?:show|compare) (?:the )?preliminary and final (?:reports|findings) (?:for|in) {CASE}",
        r"what changed between (?:the )?preliminary and final "
        rf"(?:reports|findings) (?:for|in) {CASE}",
    ),
}


@dataclass
class RAGResponse:
    answer: str
    confidence: float
    citations: list[dict[str, Any]] = field(default_factory=list)
    causal_path: list[dict[str, Any]] = field(default_factory=list)
    is_abstention: bool = False
    abstention_reason: str | None = None
    related_reports: list[dict[str, Any]] = field(default_factory=list)
    superseded_notes: list[str] = field(default_factory=list)


def abstain(reason: str) -> RAGResponse:
    return RAGResponse(answer="", confidence=0.0, is_abstention=True, abstention_reason=reason)


def requested_intent(question: str, source_id: str) -> Intent | None:
    normalized = " ".join(question.strip().rstrip("?.!").casefold().split())
    normalized = normalized.replace(source_id.casefold(), "{id}", 1)
    for intent, patterns in INTENT_PATTERNS.items():
        if any(re.fullmatch(pattern, normalized) for pattern in patterns):
            return intent
    return None


def citation(span: dict[str, Any]) -> dict[str, Any] | None:
    required = (
        "span_id",
        "source_doc_id",
        "source_url",
        "document_version",
        "section",
        "verbatim_quote",
    )
    if any(not span.get(key) for key in required):
        return None
    start, end = span.get("char_start"), span.get("char_end")
    if not isinstance(start, int) or not isinstance(end, int):
        return None
    if start < 0 or end - start != len(span["verbatim_quote"]):
        return None
    return {
        "source_id": span["source_doc_id"],
        "source_type": span["source"],
        "span_id": span["span_id"],
        "source_url": span["source_url"],
        "document_version": span["document_version"],
        "section": span["section"],
        "page": span.get("page"),
        "char_start": start,
        "char_end": end,
        "verbatim_quote": span["verbatim_quote"],
        "confidence": 1.0,
    }


def cited_claims(
    context: dict[str, Any], sections: frozenset[str], statuses: frozenset[str]
) -> list[dict[str, Any]]:
    spans = {span["span_id"]: span for span in context["evidence_spans"]}
    matches: list[dict[str, Any]] = []
    for claim in context["claims"]:
        if claim["status"] not in statuses:
            continue
        for span_id in claim["evidence_span_ids"]:
            span = spans.get(span_id)
            if (
                span
                and span["section"] in sections
                and claim["statement"] == span["verbatim_quote"]
            ):
                rendered = citation(span)
                if rendered:
                    matches.append(rendered)
    return sorted(
        matches,
        key=lambda item: (
            item["section"] != "Synopsis",
            item["page"] or 0,
            item["span_id"],
        ),
    )


def active_findings(context: dict[str, Any]) -> list[dict[str, Any]]:
    return cited_claims(context, FINDINGS_SECTIONS, frozenset({ClaimStatus.ACTIVE}))


def contested_findings(findings: list[dict[str, Any]]) -> bool:
    return (
        len({item["document_version"] for item in findings}) > 1
        and len({item["verbatim_quote"] for item in findings}) > 1
    )


class GraphRAGEngine:
    """Answer supported single-case requests only when their evidence is available."""

    def __init__(self, store: GraphStore | None = None) -> None:
        self.store = store if store is not None else get_graph_store()

    def query(
        self,
        question: str,
        max_hops: int = 3,
        min_confidence: float = 0.25,
        require_evidence: bool = True,
    ) -> RAGResponse:
        # These parameters remain compatible with CLI/API callers. Evidence is always required.
        if not 0.0 <= min_confidence <= 1.0:
            raise ValueError("Minimum confidence must be within [0, 1].")
        ids = set(EXPLICIT_ID.findall(question.upper()))
        if len(ids) != 1:
            return abstain("Ask about one NTSB investigation ID or NASA ASRS accession number.")
        source_id = ids.pop()
        intent = requested_intent(question, source_id)
        context = self.store.get_causal_context_for_docs(
            [source_id], max_hops if intent == "hfacs" else 0
        )
        if not context["evidence_spans"]:
            return abstain(f"{source_id} is outside the verified corpus.")
        if intent is None:
            return abstain(
                "The verified corpus cannot answer this request. Try findings or a case summary."
            )
        findings = active_findings(context)
        if contested_findings(findings):
            return abstain("The available final findings conflict across source versions.")
        if intent == "findings":
            return self._extractive(findings, "NTSB findings")
        if intent == "narrative":
            narratives = cited_claims(
                context,
                NARRATIVE_SECTIONS,
                frozenset({ClaimStatus.ACTIVE, ClaimStatus.PRELIMINARY}),
            )
            label = (
                "NASA ASRS reporter account"
                if source_id.isdecimal()
                else "NTSB investigation narrative"
            )
            if narratives and narratives[0]["section"] == "Preliminary Narrative":
                label = "NTSB preliminary narrative"
            return self._extractive(narratives, label)
        if intent == "hfacs":
            return self._paths(context)
        if intent == "related":
            return self._related(source_id, context)
        return self._revision(context)

    @staticmethod
    def _extractive(citations: list[dict[str, Any]], label: str) -> RAGResponse:
        if not citations:
            return abstain(f"No supporting {label.lower()} is available in the verified corpus.")
        item = citations[0]
        return RAGResponse(
            answer=f"{label} [{item['source_id']}]\n\n{item['verbatim_quote']}",
            confidence=1.0,
            citations=[item],
        )

    @staticmethod
    def _paths(context: dict[str, Any]) -> RAGResponse:
        available = {}
        for span in context["evidence_spans"]:
            if rendered := citation(span):
                available[rendered["span_id"]] = rendered
        paths = []
        evidence: dict[str, dict[str, Any]] = {}
        for path in context["causal_paths"]:
            span_ids = path["evidence_span_ids"]
            if not span_ids or len(set(evidence) | set(span_ids)) > EVIDENCE_BUDGET:
                continue
            if any(
                span_id not in available
                or available[span_id]["source_id"] != path["source_id"]
                or available[span_id]["document_version"] != path["document_version"]
                for span_id in span_ids
            ):
                continue
            paths.append(path)
            evidence.update((span_id, available[span_id]) for span_id in span_ids)
        if not paths:
            return abstain(
                "No reviewed causal path with source evidence is available for this case."
            )
        lines = [
            " → ".join(
                [
                    *(f"{node['label']} ({node['code']})" for node in path["hfacs_chain"]),
                    path["target_code"],
                ]
            )
            for path in paths
        ]
        return RAGResponse(
            answer="AeroGraph HFACS annotations of NTSB findings\n\n" + "\n".join(lines),
            confidence=1.0,
            citations=list(evidence.values()),
            causal_path=paths,
        )

    def _related(self, source_id: str, context: dict[str, Any]) -> RAGResponse:
        links = context["related_reports"][:3]
        related_context = self.store.get_causal_context_for_docs(
            [edge["source_id"] for edge in links], max_hops=0
        )
        synopses = {
            item["source_id"]: item
            for item in cited_claims(
                related_context, frozenset({"Synopsis"}), frozenset({ClaimStatus.ACTIVE})
            )
        }
        reports = [
            {
                "asrs_acn": edge["source_id"],
                "ntsb_id": source_id,
                "score": edge["props"]["score"],
                "span_id": synopses[edge["source_id"]]["span_id"],
            }
            for edge in links
            if edge["source_id"] in synopses
        ]
        if not reports:
            return abstain(
                "No ASRS similarity links with source citations are available for this case."
            )
        ids = ", ".join(item["asrs_acn"] for item in reports)
        return RAGResponse(
            answer=f"Textually similar NASA ASRS reports for {source_id}. "
            f"These are voluntary reporter accounts.\n\nASRS {ids}.",
            confidence=1.0,
            citations=[synopses[item["asrs_acn"]] for item in reports],
            related_reports=reports,
        )

    @staticmethod
    def _revision(context: dict[str, Any]) -> RAGResponse:
        spans = {span["span_id"]: span for span in context["evidence_spans"]}
        for pair in context["superseded_revisions"]:
            items = []
            for key in ("superseded_claim", "active_claim"):
                claim = pair[key]
                for span_id in claim["evidence_span_ids"]:
                    span = spans.get(span_id)
                    if (
                        span
                        and claim["statement"] == span["verbatim_quote"]
                        and (item := citation(span))
                    ):
                        items.append(item)
                        break
            if len(items) == 2:
                note = "The later final findings supersede the preliminary report."
                return RAGResponse(
                    answer=f"{note}\n\nSee the preliminary and final excerpts.",
                    confidence=1.0,
                    citations=items,
                    superseded_notes=[note],
                )
        return abstain(
            "No linked preliminary and final source versions are available for this case."
        )


class NaiveVectorRAG:
    """TF-IDF search over the same pinned spans, without graph relationships."""

    def __init__(self, store: GraphStore | None = None) -> None:
        self.store = store if store is not None else get_graph_store(prefer_neo4j=False)
        self._spans = [
            span
            for doc in self.store.get_searchable_documents()
            for span in doc["evidence_spans"]
            if citation(span)
        ]
        self._vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._matrix = (
            self._vectorizer.fit_transform(
                [
                    f"{span['source_doc_id']} {span['section']} {span['verbatim_quote']}"
                    for span in self._spans
                ]
            )
            if self._spans
            else None
        )

    def query(self, question: str, top_k: int = EVIDENCE_BUDGET) -> RAGResponse:
        if self._matrix is None:
            return abstain("No source text available.")
        vector = self._vectorizer.transform([question])
        scores = cosine_similarity(vector, self._matrix).ravel()
        ids = set(EXPLICIT_ID.findall(question.upper()))
        intent = requested_intent(question, next(iter(ids))) if len(ids) == 1 else None
        sections = (
            FINDINGS_SECTIONS
            if intent == "findings"
            else (NARRATIVE_SECTIONS if intent == "narrative" else frozenset())
        )
        candidates = sorted(
            range(len(self._spans)),
            key=lambda i: (-float(scores[i]), self._spans[i]["span_id"]),
        )
        citations: list[dict[str, Any]] = []
        for index in candidates:
            if len(citations) == min(top_k, EVIDENCE_BUDGET) or scores[index] <= 0:
                break
            span = self._spans[index]
            if sections and span["section"] not in sections:
                continue
            if (item := citation(span)) is not None:
                citations.append(item)
        if not citations:
            return abstain("No matching source text.")
        # Use the same one-excerpt answer budget as the graph's direct answers.
        return GraphRAGEngine._extractive(citations, "Top text match")
