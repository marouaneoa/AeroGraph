"""Read the pinned portfolio corpus and build evidence-bound extractions."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from aerograph.ingestion.pipeline import SAMPLES_DIR, IngestionPipeline
from aerograph.models.domain import (
    CausalTriple,
    CICTTCode,
    Claim,
    ClaimStatus,
    DataSource,
    ExtractionResult,
    HFACSCategory,
    HFACSFactor,
    HFACSLevel,
    OccurrenceCategory,
    SourceSection,
)

FINDINGS_SECTIONS = frozenset({"What We Found", "Probable Cause and Findings"})
NARRATIVE_SECTIONS = frozenset({"What Happened", "Analysis", "Preliminary Narrative", "Synopsis"})
SOURCE_STATUSES = {
    "final": ClaimStatus.ACTIVE,
    "reported": ClaimStatus.ACTIVE,
    "preliminary": ClaimStatus.PRELIMINARY,
    "superseded": ClaimStatus.SUPERSEDED,
}


class ReviewedAssertion(BaseModel):
    section: str
    document_version: str
    quote: str
    subject: HFACSCategory
    predicate: str
    object: str


def read_corpus(
    samples_dir: Path = SAMPLES_DIR,
) -> dict[str, tuple[DataSource, list[SourceSection]]]:
    data = json.loads((samples_dir / "verified_corpus.json").read_text(encoding="utf-8"))
    if data.get("schema_version") != 1:
        raise ValueError("Unsupported source corpus version")
    corpus: dict[str, tuple[DataSource, list[SourceSection]]] = {}
    for record in data["records"]:
        sections = []
        for item in record["sections"]:
            metadata = data["files"][item["file"]]
            section = SourceSection.model_validate(
                {
                    **item,
                    "source_url": metadata["url"],
                    "document_version": metadata["document_version"],
                }
            )
            if hashlib.sha256(section.text.encode()).hexdigest() != section.text_sha256:
                raise ValueError(f"Source checksum mismatch for {record['source_id']}")
            sections.append(section)
        source_id = record["source_id"]
        if source_id in corpus:
            raise ValueError(f"Duplicate corpus record {source_id}")
        corpus[source_id] = (DataSource(record["source_type"]), sections)
    return corpus


def attach_source_sections(result: ExtractionResult, sections: list[SourceSection]) -> None:
    result.source_sections = sections
    superseded = [
        section.locate(result.source_id, result.source_type).span_id
        for section in sections
        if section.status == "superseded"
    ]
    for section in sections:
        evidence = section.locate(result.source_id, result.source_type)
        result.evidence_spans.append(evidence)
        result.claims.append(
            Claim(
                statement=evidence.verbatim_quote,
                status=SOURCE_STATUSES[section.status],
                source_investigation_id=result.source_id
                if result.source_type == DataSource.NTSB
                else None,
                evidence_span_ids=[evidence.span_id],
                supersedes_span_ids=superseded
                if section.section in FINDINGS_SECTIONS and section.status == "final"
                else [],
            )
        )


def attach_assertions(
    result: ExtractionResult,
    annotations: list[ReviewedAssertion],
) -> None:
    from aerograph.graph.store import HFACS_LABELS

    factors: set[HFACSCategory] = set()
    occurrences = {item.cictt_code for item in result.occurrence_categories}
    for assertion in annotations:
        section = next(
            (
                item
                for item in result.source_sections
                if item.section == assertion.section
                and item.document_version == assertion.document_version
                and item.status == "final"
                and assertion.quote in item.text
            ),
            None,
        )
        if section is None:
            raise ValueError(f"Reviewed assertion lost its source for {result.source_id}")
        evidence = section.locate(result.source_id, result.source_type, assertion.quote)
        if evidence not in result.evidence_spans:
            result.evidence_spans.append(evidence)
        factors.add(assertion.subject)
        if assertion.predicate == "ENABLES":
            object_type = "HFACSFactor"
            factors.add(HFACSCategory(assertion.object))
        elif assertion.predicate == "CONTRIBUTED_TO":
            object_type = "OccurrenceCategory"
            occurrences.add(CICTTCode(assertion.object))
        else:
            raise ValueError(f"Unsupported reviewed predicate {assertion.predicate}")
        result.causal_triples.append(
            CausalTriple(
                subject_type="HFACSFactor",
                subject_id=assertion.subject.value,
                predicate=assertion.predicate,
                object_type=object_type,
                object_id=assertion.object,
                evidence=evidence,
                reviewed=True,
            )
        )
    result.hfacs_factors = [
        HFACSFactor(code=code, level=HFACSLevel(HFACS_LABELS[code][0]), label=HFACS_LABELS[code][1])
        for code in sorted(factors)
    ]
    result.occurrence_categories = [
        OccurrenceCategory(cictt_code=code) for code in sorted(occurrences)
    ]


def release_extractions(
    sources: list[str],
    start_year: int,
    end_year: int,
    samples_dir: Path = SAMPLES_DIR,
) -> Iterator[ExtractionResult]:
    pipeline = IngestionPipeline(samples_dir)
    corpus = read_corpus(samples_dir)
    raw_annotations = json.loads(
        (samples_dir / "causal_annotations.json").read_text(encoding="utf-8")
    )
    if "ntsb" in sources:
        rows = pipeline.ntsb.parse_json_file(samples_dir / "ntsb_investigations.json")
        for bundle in pipeline.ntsb.parse_bundles(rows):
            investigation = bundle.investigation
            source_id = investigation.ntsb_id
            if (
                source_id not in corpus
                or not start_year <= investigation.event_date.year <= end_year
            ):
                continue
            source, sections = corpus[source_id]
            findings = next(
                (s for s in sections if s.section in FINDINGS_SECTIONS and s.status == "final"),
                None,
            )
            investigation = investigation.model_copy(
                update={
                    "probable_cause_text": findings.text if findings else None,
                    "report_url": str(sections[0].source_url),
                    "report_status": "final" if findings else "preliminary",
                }
            )
            result = ExtractionResult(
                source_id=source_id,
                source_type=source,
                investigations=[investigation],
                aircraft=bundle.aircraft,
                flight_phases=bundle.flight_phases,
                occurrence_categories=bundle.occurrence_categories,
                model_used="primary-source-snapshot",
            )
            attach_source_sections(result, sections)
            attach_assertions(
                result,
                [ReviewedAssertion.model_validate(a) for a in raw_annotations.get(source_id, [])],
            )
            yield result
    if "asrs" in sources:
        asrs_rows: list[dict[str, Any]] = json.loads(
            (samples_dir / "asrs_incidents.json").read_text(encoding="utf-8")
        )
        for bundle_asrs in pipeline.asrs.parse_bundles(asrs_rows):
            report = bundle_asrs.report
            source_id = report.asrs_acn
            if source_id not in corpus:
                continue
            source, sections = corpus[source_id]
            text = {s.section: s.text for s in sections}
            report = report.model_copy(
                update={
                    "synopsis": text.get("Synopsis", ""),
                    "narrative": text.get("Narrative", ""),
                }
            )
            result = ExtractionResult(
                source_id=source_id,
                source_type=source,
                incident_reports=[report],
                model_used="primary-source-snapshot",
            )
            attach_source_sections(result, sections)
            yield result
