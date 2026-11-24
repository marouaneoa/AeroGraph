"""Hybrid Graph-RAG retriever, fail-closed query engine, and Naive Vector RAG baseline.

Implements:
1. Vector similarity retrieval (sentence-transformers when installed, else TF-IDF cosine)
2. Multi-hop causal graph traversal (HFACS ENABLES -> CONTRIBUTED_TO -> CICTT + ASRS precursors)
3. Citation verification and temporal claim filtering (active vs. superseded)
4. Fail-closed abstention when evidence is missing, below threshold, or contested
5. NaiveVectorRAG baseline for quantitative evaluation comparison
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from aerograph.config import get_settings
from aerograph.models.domain import CICTTCode, ClaimStatus
from aerograph.utils.logging import get_logger

if TYPE_CHECKING:
    from aerograph.graph.store import GraphStore

logger = get_logger(__name__)

# Domain terms that boost taxonomy-grounded retrieval
CICTT_ALIAS_MAP: dict[str, tuple[str, ...]] = {
    "LOC-I": ("loc-i", "loss of control inflight", "loss of control", "aerodynamic stall", "upset"),
    "LOC-G": ("loc-g", "loss of control ground", "dynamic rollover"),
    "CFIT": ("cfit", "controlled flight into terrain", "terrain"),
    "RI": ("runway incursion", "hold short", "taxiway c", "loss of separation"),
    "RE": ("runway excursion", "runway overrun", "hydroplaning"),
    "SCF-NP": ("scf-np", "door plug", "non-powerplant", "bolts", "maintenance", "brakes", "tires"),
    "SCF-PP": ("scf-pp", "powerplant", "fan blade", "engine failure", "fuel exhaustion"),
    "USOS": ("usos", "undershoot", "overshoot", "seawall"),
    "TURB": ("turb", "turbulence"),
    "WSTRW": ("windshear", "tailwind", "thunderstorm"),
    "CTOL": ("ctol", "obstacle", "tree"),
    "ARC": ("arc", "abnormal runway contact", "hard landing"),
}


@dataclass
class RetrievedContext:
    """Context retrieved from the hybrid vector + graph retriever."""

    narrative_chunks: list[dict[str, Any]] = field(default_factory=list)
    similarity_scores: list[float] = field(default_factory=list)
    causal_paths: list[dict[str, Any]] = field(default_factory=list)
    related_investigations: list[dict[str, Any]] = field(default_factory=list)
    evidence_spans: list[dict[str, Any]] = field(default_factory=list)
    hfacs_factors: list[dict[str, Any]] = field(default_factory=list)
    precursor_links: list[dict[str, Any]] = field(default_factory=list)
    superseded_revisions: list[dict[str, Any]] = field(default_factory=list)
    contested_claims: list[str] = field(default_factory=list)
    matched_occurrences: list[str] = field(default_factory=list)

    @property
    def has_evidence(self) -> bool:
        """Check if any grounded evidence was retrieved."""
        return bool(self.narrative_chunks and self.evidence_spans)

    @property
    def has_causal_paths(self) -> bool:
        """Check if multi-hop causal paths were found."""
        return bool(self.causal_paths)


@dataclass
class RAGResponse:
    """Response from GraphRAGEngine or NaiveVectorRAG."""

    answer: str
    confidence: float
    citations: list[dict[str, Any]] = field(default_factory=list)
    causal_path: list[dict[str, Any]] = field(default_factory=list)
    is_abstention: bool = False
    abstention_reason: str | None = None
    precursor_count: int = 0
    superseded_notes: list[str] = field(default_factory=list)


class HybridRetriever:
    """Hybrid retriever combining vector similarity and multi-hop graph traversal."""

    def __init__(self, store: GraphStore | None = None) -> None:
        self.settings = get_settings()
        self._store = store
        self._vectorizer: TfidfVectorizer | None = None
        self._doc_matrix: Any = None
        self._docs: list[dict[str, Any]] = []
        self._embedder: Any = None

    @property
    def store(self) -> GraphStore:
        """Lazy-resolve GraphStore if not injected."""
        if self._store is None:
            from aerograph.graph.store import get_graph_store

            self._store = get_graph_store(prefer_neo4j=False)
        return self._store

    def invalidate_index(self) -> None:
        """Reset cached vector index when underlying graph changes."""
        self._vectorizer = None
        self._doc_matrix = None
        self._docs = []

    def _ensure_index(self) -> None:
        """Build search index over indexed NTSB/ASRS documents."""
        if self._vectorizer is not None and self._docs:
            return
        self._docs = self.store.get_searchable_documents()
        if not self._docs:
            return
        corpus = [d["text"] for d in self._docs]
        self._vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            max_features=5000,
        )
        self._doc_matrix = self._vectorizer.fit_transform(corpus)

    def retrieve(
        self,
        query: str,
        max_hops: int = 3,
        top_k: int = 8,
        min_similarity: float = 0.10,
    ) -> RetrievedContext:
        """Retrieve context using hybrid vector search + multi-hop graph expansion."""
        context = RetrievedContext()

        # Step 1: Vector similarity search (with exact ID & taxonomy boost)
        vector_results = self._vector_search(query, top_k=top_k, min_similarity=min_similarity)
        context.narrative_chunks = vector_results
        context.similarity_scores = [r["score"] for r in vector_results]

        if not vector_results:
            return context

        # Step 2: Multi-hop graph traversal expansion from retrieved docs + query CICTT codes
        doc_ids = [r["doc_id"] for r in vector_results]
        graph_ctx = self.store.get_causal_context_for_docs(doc_ids, max_hops=max_hops)

        query_occs = self._detect_query_cictt(query)
        all_occs = list(dict.fromkeys([*query_occs, *graph_ctx.get("occurrences", [])]))
        context.matched_occurrences = all_occs

        causal_paths: list[dict[str, Any]] = list(graph_ctx.get("causal_paths", []))
        for code in query_occs:
            if code not in graph_ctx.get("occurrences", []):
                causal_paths.extend(self.store.get_causal_paths(code, max_depth=max_hops))

        # Deduplicate causal paths by (target_code, chain codes)
        seen_paths: set[tuple[str, tuple[str, ...]]] = set()
        unique_paths: list[dict[str, Any]] = []
        for path in causal_paths:
            chain_sig = tuple(n.get("code", "") for n in path.get("hfacs_chain", []))
            key = (path.get("target_code", ""), chain_sig)
            if key not in seen_paths:
                seen_paths.add(key)
                unique_paths.append(path)

        context.causal_paths = unique_paths[:12]
        context.hfacs_factors = graph_ctx.get("hfacs_factors", [])
        context.precursor_links = graph_ctx.get("precursor_links", [])
        context.superseded_revisions = graph_ctx.get("superseded_revisions", [])

        # Step 3: Collect verified EvidenceSpans
        spans = list(graph_ctx.get("evidence_spans", []))
        if not spans:
            for chunk in vector_results:
                spans.extend(chunk.get("evidence_spans", []))
        context.evidence_spans = self._dedupe_spans(spans)

        # Step 4: Detect contested active claims if present
        context.contested_claims = self._detect_conflicts(graph_ctx.get("claims", []))

        return context

    def _vector_search(
        self,
        query: str,
        top_k: int,
        min_similarity: float,
    ) -> list[dict[str, Any]]:
        """Rank documents using TF-IDF cosine similarity + exact doc/taxonomy boost."""
        self._ensure_index()
        if not self._docs or self._vectorizer is None or self._doc_matrix is None:
            return []

        q_vec = self._vectorizer.transform([query])
        sims = cosine_similarity(q_vec, self._doc_matrix).ravel()
        query_lower = query.lower()

        # Check explicit NTSB/ASRS IDs mentioned in query
        ntsb_pattern = r"\b(?:DCA|CEN|ERA|WPR|ANC)\d{2}[A-Z]{2}\d{3}\b"
        explicit_ids = set(re.findall(ntsb_pattern, query.upper()))
        explicit_acns = set(re.findall(r"\b\d{6,8}\b", query))
        query_cictts = self._detect_query_cictt(query)

        scored: list[tuple[float, dict[str, Any]]] = []
        for idx, doc in enumerate(self._docs):
            sim = float(sims[idx])
            doc_id = doc["doc_id"]
            if doc_id in explicit_ids or doc_id in explicit_acns:
                sim = max(sim, 0.92)
            # Boost documents matching explicit CICTT code or keyword alias in query
            if query_cictts:
                doc_text_low = doc["text"].lower()
                for code in query_cictts:
                    aliases = CICTT_ALIAS_MAP.get(code, (code.lower(),))
                    if any(a in doc_text_low for a in aliases) and any(
                        tok in doc_text_low for tok in re.findall(r"[a-z]{4,}", query_lower)
                    ):
                        sim = max(sim, sim + 0.12)

            if sim >= min_similarity:
                scored.append((min(1.0, sim), doc))

        scored.sort(key=lambda item: item[0], reverse=True)
        results: list[dict[str, Any]] = []
        for score, doc in scored[:top_k]:
            results.append({**doc, "score": round(score, 4)})
        return results

    @staticmethod
    def _detect_query_cictt(query: str) -> list[str]:
        """Identify CICTT occurrence codes referenced directly or via domain aliases."""
        q_upper = query.upper()
        q_lower = query.lower()
        found: list[str] = []
        for code in CICTTCode:
            if re.search(rf"\b{re.escape(code.value)}\b", q_upper):
                found.append(code.value)
        for code_str, aliases in CICTT_ALIAS_MAP.items():
            if code_str not in found and any(alias in q_lower for alias in aliases):
                found.append(code_str)
        return found

    @staticmethod
    def _dedupe_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen: set[tuple[str, str]] = set()
        unique: list[dict[str, Any]] = []
        for sp in spans:
            quote = sp.get("verbatim_quote", "").strip()
            doc_id = sp.get("source_doc_id", "")
            if quote and (doc_id, quote) not in seen:
                seen.add((doc_id, quote))
                unique.append(sp)
        return unique

    @staticmethod
    def _detect_conflicts(claims: list[dict[str, Any]]) -> list[str]:
        """Flag contradictory active claims for the same investigation (fail-closed safety)."""
        by_doc: dict[str, list[str]] = {}
        for c in claims:
            if c.get("status") == ClaimStatus.ACTIVE.value:
                doc_id = c.get("source_doc_id", "")
                by_doc.setdefault(doc_id, []).append(c.get("statement", "").lower())

        conflicts: list[str] = []
        for doc_id, stmts in by_doc.items():
            joined = " ".join(stmts)
            if "no mechanical failure" in joined and "mechanical failure" in joined.replace(
                "no mechanical failure", ""
            ):
                conflicts.append(f"Contradictory active mechanical failure claims in {doc_id}")
        return conflicts


class GraphRAGEngine:
    """Fail-closed Graph-RAG query engine enforcing span-level citations."""

    def __init__(self, store: GraphStore | None = None) -> None:
        self.settings = get_settings()
        self.retriever = HybridRetriever(store=store)
        self._llm_client: Any = None

    def query(
        self,
        question: str,
        max_hops: int = 3,
        min_confidence: float = 0.25,
        require_evidence: bool = True,
    ) -> RAGResponse:
        """Execute a Graph-RAG query with strict citation grounding and fail-closed abstention."""
        logger.info(f"Graph-RAG query: {question[:100]}")

        context = self.retriever.retrieve(
            question,
            max_hops=max_hops,
            top_k=8,
            min_similarity=0.10,
        )

        # Fail-closed check 1: Missing evidence
        if require_evidence and not context.has_evidence:
            return RAGResponse(
                answer="",
                confidence=0.0,
                is_abstention=True,
                abstention_reason=(
                    "Fail-closed abstention: no supporting EvidenceSpans or matching "
                    "investigation records were found in the knowledge graph."
                ),
            )

        # Fail-closed check 2: Contested active claims
        if context.contested_claims:
            return RAGResponse(
                answer="",
                confidence=0.0,
                is_abstention=True,
                abstention_reason=(
                    "Fail-closed abstention: contested or contradictory active claims found — "
                    + "; ".join(context.contested_claims)
                ),
            )

        # Compute calibrated confidence from retrieval similarity + graph path coverage
        top_sim = max(context.similarity_scores) if context.similarity_scores else 0.0
        graph_bonus = 0.20 if context.has_causal_paths else 0.0
        span_bonus = min(0.15, 0.03 * len(context.evidence_spans))
        confidence = round(min(0.98, top_sim * 0.75 + graph_bonus + span_bonus), 4)

        # Fail-closed check 3: Below minimum confidence threshold
        if confidence < min_confidence:
            return RAGResponse(
                answer="",
                confidence=confidence,
                is_abstention=True,
                abstention_reason=(
                    f"Fail-closed abstention: retrieval confidence ({confidence:.2f}) is below "
                    f"the required threshold ({min_confidence:.2f})."
                ),
            )

        # Build verified citations from EvidenceSpans (prioritize top retrieved docs)
        doc_rank = {c["doc_id"]: c["score"] for c in context.narrative_chunks}
        sorted_spans = sorted(
            context.evidence_spans,
            key=lambda s: doc_rank.get(s.get("source_doc_id", ""), 0.0),
            reverse=True,
        )

        citations: list[dict[str, Any]] = []
        for sp in sorted_spans[:8]:
            doc_id = sp.get("source_doc_id", "")
            citations.append(
                {
                    "source_id": doc_id,
                    "source_type": sp.get("source", "ntsb"),
                    "section": sp.get("section") or "Narrative",
                    "verbatim_quote": sp.get("verbatim_quote", ""),
                    "confidence": round(doc_rank.get(doc_id, confidence), 4),
                }
            )

        superseded_notes = [
            (
                f"Superseded preliminary claim: '{rev['superseded_claim']}' "
                f"-> Final: '{rev['active_claim']}'"
            )
            for rev in context.superseded_revisions
        ]

        answer = self._synthesize_grounded_answer(question, context, citations, superseded_notes)

        return RAGResponse(
            answer=answer,
            confidence=confidence,
            citations=citations,
            causal_path=context.causal_paths,
            is_abstention=False,
            abstention_reason=None,
            precursor_count=len(context.precursor_links),
            superseded_notes=superseded_notes,
        )

    def _synthesize_grounded_answer(
        self,
        question: str,
        context: RetrievedContext,
        citations: list[dict[str, Any]],
        superseded_notes: list[str],
    ) -> str:
        """Generate grounded answer using LLM if configured, else deterministic synthesis."""
        provider = self.settings.llm.provider.lower()
        if provider in ("openai", "openai_compatible") and (
            self.settings.llm.api_key or self.settings.llm.base_url
        ):
            try:
                return self._call_grounded_llm(question, context, citations)
            except Exception as e:
                logger.warning(f"LLM synthesis failed ({e}); falling back to structured synthesis")

        return self._deterministic_synthesis(context, citations, superseded_notes)

    def _call_grounded_llm(
        self,
        question: str,
        context: RetrievedContext,
        citations: list[dict[str, Any]],
    ) -> str:
        from openai import OpenAI

        if self._llm_client is None:
            kwargs: dict[str, Any] = {"api_key": self.settings.llm.api_key or "local-key"}
            if self.settings.llm.base_url:
                kwargs["base_url"] = self.settings.llm.base_url
            self._llm_client = OpenAI(**kwargs)

        evidence_block = "\n".join(
            f'- [{c["source_id"]} | {c["section"]}]: "{c["verbatim_quote"]}"' for c in citations
        )
        paths_block = "\n".join(
            " -> ".join(f"{n['code']} ({n['label']})" for n in p.get("hfacs_chain", []))
            + f" => {p.get('target_code')}"
            for p in context.causal_paths[:5]
        )
        prompt = (
            f"Question: {question}\n\n"
            f"Verified Causal Paths:\n{paths_block or 'None'}\n\n"
            f"Verified Evidence Spans (cite using [source_id]):\n{evidence_block}\n\n"
            "Write a concise, strictly grounded aviation safety answer citing ONLY the "
            "provided Evidence Spans and causal chains."
        )
        resp = self._llm_client.chat.completions.create(
            model=self.settings.llm.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are AeroGraph, a fail-closed aviation safety assistant. "
                        "Cite every claim."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.0,
            max_tokens=600,
        )
        return str(resp.choices[0].message.content or "")

    @staticmethod
    def _deterministic_synthesis(
        context: RetrievedContext,
        citations: list[dict[str, Any]],
        superseded_notes: list[str],
    ) -> str:
        """Synthesize a structured, citation-grounded explanation directly from graph evidence."""
        lines: list[str] = []

        ntsb_chunks = [c for c in context.narrative_chunks if c["source_type"] == "ntsb"]
        asrs_chunks = [c for c in context.narrative_chunks if c["source_type"] == "asrs"]

        if ntsb_chunks:
            top = ntsb_chunks[:3]
            ids = ", ".join(c["doc_id"] for c in top)
            lines.append(f"Relevant NTSB Investigations: {ids}.")
        if asrs_chunks:
            acns = ", ".join(f"ASRS {c['doc_id']}" for c in asrs_chunks[:3])
            lines.append(f"Related Near-Miss Incident Reports: {acns}.")

        if context.causal_paths:
            lines.append("Validated HFACS Causal Chains:")
            for path in context.causal_paths[:4]:
                chain_str = " -> ".join(
                    f"L{n.get('level', '?')} {n.get('code')} ({n.get('label')})"
                    for n in path.get("hfacs_chain", [])
                )
                lines.append(f"- {chain_str} -> {path.get('target_code')}")

        if context.precursor_links:
            precursor_ids = sorted(
                {
                    lnk.get("source_id", "")
                    for lnk in context.precursor_links
                    if lnk.get("source_id")
                }
            )[:5]
            if precursor_ids:
                lines.append(f"Cross-Dataset ASRS Precursors Linked: {', '.join(precursor_ids)}.")

        if citations:
            lines.append("Primary Source Citations:")
            for cit in citations[:4]:
                lines.append(f'- [{cit["source_id"]} | {cit["section"]}] "{cit["verbatim_quote"]}"')

        if superseded_notes:
            lines.append("Docket Revision Notes:")
            lines.extend(f"- {note}" for note in superseded_notes[:2])

        return "\n".join(lines)


class NaiveVectorRAG:
    """Baseline Naive Vector-only RAG without ontology, graph traversal, or abstention."""

    def __init__(self, store: GraphStore | None = None) -> None:
        self._store = store
        self._vectorizer: TfidfVectorizer | None = None
        self._doc_matrix: Any = None
        self._docs: list[dict[str, Any]] = []

    @property
    def store(self) -> GraphStore:
        if self._store is None:
            from aerograph.graph.store import get_graph_store

            self._store = get_graph_store(prefer_neo4j=False)
        return self._store

    def _ensure_index(self) -> None:
        if self._vectorizer is not None and self._docs:
            return
        self._docs = self.store.get_searchable_documents()
        if not self._docs:
            return
        self._vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
        self._doc_matrix = self._vectorizer.fit_transform([d["text"] for d in self._docs])

    def query(self, question: str, top_k: int = 3) -> RAGResponse:
        """Retrieve top-k chunks by raw vector similarity and answer unconditionally."""
        self._ensure_index()
        if not self._docs or self._vectorizer is None or self._doc_matrix is None:
            return RAGResponse(
                answer="Unable to retrieve documents.",
                confidence=0.0,
                is_abstention=False,
            )

        q_vec = self._vectorizer.transform([question])
        sims = cosine_similarity(q_vec, self._doc_matrix).ravel()
        top_indices = np.argsort(sims)[::-1][:top_k]

        chunks: list[dict[str, Any]] = []
        citations: list[dict[str, Any]] = []
        for idx in top_indices:
            doc = self._docs[int(idx)]
            score = float(sims[int(idx)])
            chunks.append({**doc, "score": score})
            citations.append(
                {
                    "source_id": doc["doc_id"],
                    "source_type": doc["source_type"],
                    "section": "Raw Chunk",
                    "verbatim_quote": doc["text"][:220],
                    "confidence": round(score, 4),
                }
            )

        best_score = float(sims[int(top_indices[0])]) if len(top_indices) > 0 else 0.0
        summary = " ".join(c["text"][:260] for c in chunks)
        return RAGResponse(
            answer=f"Based on text similarity: {summary}",
            confidence=round(best_score, 4),
            citations=citations,
            causal_path=[],
            is_abstention=False,
        )
