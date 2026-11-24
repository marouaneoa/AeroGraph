"""Cross-dataset causal linker connecting NASA ASRS near-misses to NTSB accidents.

Links near-miss IncidentReports (ASRS) to NTSB OccurrenceCategories and
Investigation chains using shared HFACS signatures, flight phases, CICTT
occurrence clues, and TF-IDF narrative similarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from aerograph.models.domain import CausalTriple, ExtractionResult
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class CrossDatasetLink:
    """A validated precursor link between an ASRS report and NTSB occurrences."""

    asrs_acn: str
    target_cictt_code: str
    linked_ntsb_ids: list[str] = field(default_factory=list)
    shared_hfacs: list[str] = field(default_factory=list)
    shared_phases: list[str] = field(default_factory=list)
    similarity_score: float = 0.0
    combined_score: float = 0.0
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "asrs_acn": self.asrs_acn,
            "target_cictt_code": self.target_cictt_code,
            "linked_ntsb_ids": self.linked_ntsb_ids,
            "shared_hfacs": self.shared_hfacs,
            "shared_phases": self.shared_phases,
            "similarity_score": round(self.similarity_score, 4),
            "combined_score": round(self.combined_score, 4),
            "explanation": self.explanation,
        }


class CrossDatasetLinker:
    """Computes cross-dataset PRECURSOR_FOR links between ASRS and NTSB."""

    def __init__(self, min_score: float = 0.25) -> None:
        self.min_score = min_score

    def link(
        self,
        asrs_results: list[ExtractionResult],
        ntsb_results: list[ExtractionResult],
    ) -> list[CrossDatasetLink]:
        """Find causal precursor links from ASRS reports to NTSB occurrence chains."""
        if not asrs_results or not ntsb_results:
            return []

        asrs_docs = [self._extraction_text(r) for r in asrs_results]
        ntsb_docs = [self._extraction_text(r) for r in ntsb_results]

        vectorizer = TfidfVectorizer(stop_words="english", max_features=2000)
        matrix = vectorizer.fit_transform(asrs_docs + ntsb_docs)
        sim_matrix = cosine_similarity(matrix[: len(asrs_results)], matrix[len(asrs_results) :])

        links: list[CrossDatasetLink] = []

        for i, asrs_res in enumerate(asrs_results):
            asrs_hfacs = {f.code.value for f in asrs_res.hfacs_factors}
            asrs_phases = {p.adrep_phase.value for p in asrs_res.flight_phases}
            asrs_occs = {o.cictt_code.value for o in asrs_res.occurrence_categories}

            # Score against every NTSB investigation and aggregate by target CICTT category
            occ_candidates: dict[str, dict[str, Any]] = {}

            for j, ntsb_res in enumerate(ntsb_results):
                ntsb_occs = {o.cictt_code.value for o in ntsb_res.occurrence_categories}
                if not ntsb_occs:
                    continue

                ntsb_hfacs = {f.code.value for f in ntsb_res.hfacs_factors}
                ntsb_phases = {p.adrep_phase.value for p in ntsb_res.flight_phases}

                shared_hfacs = sorted(asrs_hfacs & ntsb_hfacs)
                shared_phases = sorted(asrs_phases & ntsb_phases)
                shared_occs = asrs_occs & ntsb_occs

                hfacs_jaccard = (
                    len(shared_hfacs) / len(asrs_hfacs | ntsb_hfacs)
                    if (asrs_hfacs and ntsb_hfacs)
                    else 0.0
                )
                phase_overlap = 1.0 if shared_phases else 0.0
                occ_bonus = 0.25 if shared_occs else 0.0
                text_sim = float(sim_matrix[i, j])

                score = min(
                    1.0,
                    0.35 * text_sim + 0.30 * hfacs_jaccard + 0.15 * phase_overlap + occ_bonus,
                )

                if score < self.min_score:
                    continue

                target_occs = sorted(shared_occs) if shared_occs else sorted(ntsb_occs)
                for occ_code in target_occs:
                    bucket = occ_candidates.setdefault(
                        occ_code,
                        {
                            "ntsb_ids": [],
                            "hfacs": set(),
                            "phases": set(),
                            "max_sim": 0.0,
                            "max_score": 0.0,
                        },
                    )
                    bucket["ntsb_ids"].append(ntsb_res.source_id)
                    bucket["hfacs"].update(shared_hfacs)
                    bucket["phases"].update(shared_phases)
                    bucket["max_sim"] = max(bucket["max_sim"], text_sim)
                    bucket["max_score"] = max(bucket["max_score"], score)

            # Emit top-2 linked occurrence categories per ASRS report
            ranked = sorted(
                occ_candidates.items(),
                key=lambda item: item[1]["max_score"],
                reverse=True,
            )[:2]
            for occ_code, data in ranked:
                shared_h = sorted(data["hfacs"])
                shared_p = sorted(data["phases"])
                explanation = (
                    f"ASRS {asrs_res.source_id} linked to {occ_code} via "
                    f"HFACS={shared_h or ['narrative']}, phases={shared_p or ['unspecified']}, "
                    f"NTSB peers={data['ntsb_ids'][:3]}"
                )
                links.append(
                    CrossDatasetLink(
                        asrs_acn=asrs_res.source_id,
                        target_cictt_code=occ_code,
                        linked_ntsb_ids=data["ntsb_ids"][:5],
                        shared_hfacs=shared_h,
                        shared_phases=shared_p,
                        similarity_score=data["max_sim"],
                        combined_score=data["max_score"],
                        explanation=explanation,
                    )
                )

        logger.info(
            f"Generated {len(links)} cross-dataset PRECURSOR_FOR links across "
            f"{len(asrs_results)} ASRS and {len(ntsb_results)} NTSB extractions"
        )
        return links

    @staticmethod
    def _extraction_text(result: ExtractionResult) -> str:
        """Build searchable text representation of an ExtractionResult."""
        parts: list[str] = []
        for inv in result.investigations:
            if inv.probable_cause_text:
                parts.append(inv.probable_cause_text)
        for rep in result.incident_reports:
            parts.append(rep.synopsis)
            if rep.narrative:
                parts.append(rep.narrative)
        for span in result.evidence_spans:
            parts.append(span.verbatim_quote)
        for factor in result.hfacs_factors:
            parts.append(factor.label)
        return " ".join(parts)

    @staticmethod
    def to_causal_triples(links: list[CrossDatasetLink]) -> list[CausalTriple]:
        """Convert CrossDatasetLinks to CausalTriple instances."""
        return [
            CausalTriple(
                subject_type="IncidentReport",
                subject_id=lnk.asrs_acn,
                predicate="PRECURSOR_FOR",
                object_type="OccurrenceCategory",
                object_id=lnk.target_cictt_code,
                confidence=lnk.combined_score,
            )
            for lnk in links
        ]
