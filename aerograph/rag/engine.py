"""Graph-RAG retriever combining vector search and graph traversal.

Implements the hybrid retrieval strategy:
1. Vector similarity search over narrative embeddings
2. Multi-hop Cypher traversal for causal chain expansion
3. Citation enforcement and fail-closed abstention
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from aerograph.config import get_settings
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class RetrievedContext:
    """Context retrieved from the hybrid retriever."""

    # Vector search results
    narrative_chunks: list[dict[str, Any]] = field(default_factory=list)
    similarity_scores: list[float] = field(default_factory=list)

    # Graph traversal results
    causal_paths: list[list[dict[str, Any]]] = field(default_factory=list)
    related_investigations: list[dict[str, Any]] = field(default_factory=list)

    # Evidence spans
    evidence_spans: list[dict[str, Any]] = field(default_factory=list)

    @property
    def has_evidence(self) -> bool:
        """Check if any evidence was retrieved."""
        return bool(self.narrative_chunks or self.evidence_spans)

    @property
    def has_causal_paths(self) -> bool:
        """Check if causal paths were found."""
        return bool(self.causal_paths)


@dataclass
class RAGResponse:
    """Response from the Graph-RAG query engine."""

    answer: str
    confidence: float
    citations: list[dict[str, Any]] = field(default_factory=list)
    causal_path: list[dict[str, Any]] = field(default_factory=list)
    is_abstention: bool = False
    abstention_reason: str | None = None


class HybridRetriever:
    """Hybrid retriever combining vector and graph-based search.

    Strategy:
    1. Encode the query with sentence-transformers
    2. Search the Neo4j vector index for similar narrative chunks
    3. For top-K results, expand via 2-3 hop Cypher traversal
    4. Collect all evidence spans along causal paths
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._embedding_model = None

    def retrieve(
        self,
        query: str,
        max_hops: int = 3,
        top_k: int = 10,
        min_similarity: float = 0.5,
    ) -> RetrievedContext:
        """Retrieve context using hybrid vector + graph search.

        Args:
            query: Natural language query.
            max_hops: Maximum graph traversal depth.
            top_k: Number of vector search results to return.
            min_similarity: Minimum cosine similarity threshold.

        Returns:
            RetrievedContext with both vector and graph results.
        """
        context = RetrievedContext()

        # Step 1: Vector similarity search
        try:
            vector_results = self._vector_search(query, top_k, min_similarity)
            context.narrative_chunks = vector_results
            context.similarity_scores = [r.get("score", 0.0) for r in vector_results]
        except Exception as e:
            logger.warning(f"Vector search failed: {e}")

        # Step 2: Graph traversal expansion
        try:
            if context.narrative_chunks:
                # Extract investigation IDs from vector results
                inv_ids = [r["ntsb_id"] for r in context.narrative_chunks if "ntsb_id" in r]
                for inv_id in inv_ids[:5]:  # Limit expansion
                    paths = self._expand_causal_paths(inv_id, max_hops)
                    context.causal_paths.extend(paths)
        except Exception as e:
            logger.warning(f"Graph traversal failed: {e}")

        # Step 3: Collect evidence spans
        try:
            context.evidence_spans = self._collect_evidence(context)
        except Exception as e:
            logger.warning(f"Evidence collection failed: {e}")

        logger.info(
            f"Retrieved {len(context.narrative_chunks)} chunks, "
            f"{len(context.causal_paths)} causal paths, "
            f"{len(context.evidence_spans)} evidence spans"
        )
        return context

    def _vector_search(
        self,
        query: str,
        top_k: int,
        min_similarity: float,
    ) -> list[dict[str, Any]]:
        """Perform vector similarity search over narrative embeddings.

        TODO: Implement with Neo4j vector index or Qdrant.
        """
        logger.debug(f"Vector search for: {query[:50]}...")
        return []

    def _expand_causal_paths(
        self,
        investigation_id: str,
        max_hops: int,
    ) -> list[list[dict[str, Any]]]:
        """Expand causal paths from an investigation node via Cypher.

        TODO: Implement multi-hop Cypher traversal:
        MATCH path = (i:Investigation {ntsb_id: $id})-[:CLASSIFIED_AS]->
              (o:OccurrenceCategory)<-[:CONTRIBUTED_TO]-(h:HFACSFactor)
              -[:ENABLES*1..{max_hops}]->(h2:HFACSFactor)
        RETURN path
        """
        logger.debug(f"Expanding causal paths for {investigation_id}")
        return []

    def _collect_evidence(
        self,
        context: RetrievedContext,
    ) -> list[dict[str, Any]]:
        """Collect evidence spans supporting the retrieved context.

        TODO: Implement evidence span retrieval from graph.
        """
        return []


class GraphRAGEngine:
    """Graph-RAG query engine with citation enforcement and fail-closed abstention.

    Orchestrates:
    1. Hybrid retrieval (vector + graph)
    2. LLM-based answer generation with grounding
    3. Citation verification
    4. Abstention when evidence is insufficient or contested
    """

    def __init__(self) -> None:
        self.retriever = HybridRetriever()
        self.settings = get_settings()

    def query(
        self,
        question: str,
        max_hops: int = 3,
        min_confidence: float = 0.7,
        require_evidence: bool = True,
    ) -> RAGResponse:
        """Execute a Graph-RAG query with citation-grounded response.

        Args:
            question: Natural language question.
            max_hops: Max graph traversal depth.
            min_confidence: Minimum confidence for non-abstention.
            require_evidence: If True, abstain when no evidence found.

        Returns:
            RAGResponse with answer, citations, and abstention info.
        """
        logger.info(f"Graph-RAG query: {question[:100]}...")

        # Step 1: Retrieve context
        context = self.retriever.retrieve(question, max_hops=max_hops)

        # Step 2: Check for sufficient evidence (fail-closed)
        if require_evidence and not context.has_evidence:
            return RAGResponse(
                answer="",
                confidence=0.0,
                is_abstention=True,
                abstention_reason=(
                    "Insufficient evidence found in the knowledge graph. "
                    "No matching narrative chunks or evidence spans were retrieved."
                ),
            )

        # Step 3: Generate grounded answer
        # TODO: Implement LLM-based answer generation with citation enforcement
        return RAGResponse(
            answer="",
            confidence=0.0,
            is_abstention=True,
            abstention_reason=(
                "Answer generation pipeline not yet implemented. "
                "Retrieved context is available but LLM generation is pending."
            ),
        )
