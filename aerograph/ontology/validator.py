"""Ontology loading and neuro-symbolic SHACL validation for AeroGraph.

This module handles:
1. Loading the OWL/Turtle ontology (aerograph.ttl)
2. Loading SHACL shapes (shapes.shacl.ttl)
3. Converting Pydantic domain models & ExtractionResults to RDF graphs
4. Running pyshacl validation gates (including SHACL-SPARQL causal direction rules)
5. Filtering & quarantining rejected triples before Neo4j ingestion
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pyshacl import validate as shacl_validate
from rdflib import RDF, XSD, Graph, Literal, Namespace, URIRef

from aerograph.config import get_settings
from aerograph.models.domain import (
    CausalTriple,
    CICTTCode,
    ClaimStatus,
    ExtractionResult,
    FlightPhaseCode,
    HFACSCategory,
    SourceSection,
)
from aerograph.utils.logging import get_logger

if TYPE_CHECKING:
    from aerograph.models.domain import (
        Aircraft,
        Claim,
        EvidenceSpan,
        FlightPhase,
        HFACSFactor,
        IncidentReport,
        Investigation,
        OccurrenceCategory,
    )

logger = get_logger(__name__)

# AeroGraph namespace
AERO = Namespace("http://aerograph.dev/ontology#")
DATA = Namespace("http://aerograph.dev/data/")

# Canonical HFACS tier lookup for neuro-symbolic rule checks
HFACS_LEVEL_MAP: dict[str, int] = {
    "ORG-RM": 4,
    "ORG-OC": 4,
    "ORG-OP": 4,
    "SUP-IS": 3,
    "SUP-PIO": 3,
    "SUP-FTC": 3,
    "SUP-SV": 3,
    "PRE-AMS": 2,
    "PRE-APS": 2,
    "PRE-PML": 2,
    "PRE-CRM": 2,
    "PRE-PR": 2,
    "PRE-PE": 2,
    "PRE-TE": 2,
    "ACT-SBE": 1,
    "ACT-DE": 1,
    "ACT-PE": 1,
    "ACT-RV": 1,
    "ACT-EV": 1,
}


@dataclass
class SHACLViolation:
    """Represents a single SHACL validation violation."""

    focus_node: str
    path: str
    message: str
    severity: str

    def __repr__(self) -> str:
        return f"SHACLViolation(node={self.focus_node}, path={self.path}, msg={self.message})"


@dataclass
class ValidationResult:
    """Result of SHACL validation."""

    conforms: bool
    violations: list[SHACLViolation]
    report_text: str

    @property
    def is_valid(self) -> bool:
        return self.conforms

    def __repr__(self) -> str:
        status = "VALID" if self.conforms else f"INVALID ({len(self.violations)} violations)"
        return f"ValidationResult({status})"


@dataclass
class RejectedTriple:
    """A causal triple or entity rejected by the neuro-symbolic validation gate."""

    triple: CausalTriple
    reason: str
    rule: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject_type": self.triple.subject_type,
            "subject_id": self.triple.subject_id,
            "predicate": self.triple.predicate,
            "object_type": self.triple.object_type,
            "object_id": self.triple.object_id,
            "reason": self.reason,
            "rule": self.rule,
        }


@dataclass
class ExtractionValidationReport:
    """Result of validating and filtering an ExtractionResult."""

    validated_result: ExtractionResult
    validation_result: ValidationResult
    rejected_triples: list[RejectedTriple] = field(default_factory=list)
    rejected_claims: list[str] = field(default_factory=list)

    @property
    def accepted_count(self) -> int:
        return len(self.validated_result.causal_triples)

    @property
    def rejected_count(self) -> int:
        return len(self.rejected_triples) + len(self.rejected_claims)


class OntologyManager:
    """Manages the AeroGraph OWL ontology and SHACL validation."""

    def __init__(
        self,
        ontology_path: Path | None = None,
        shapes_path: Path | None = None,
    ) -> None:
        settings = get_settings()
        self.ontology_path = ontology_path or settings.ontology_dir / "aerograph.ttl"
        self.shapes_path = shapes_path or settings.ontology_dir / "shapes.shacl.ttl"

        self.ontology_graph = Graph()
        self.shapes_graph = Graph()

        self._load_ontology()
        self._load_shapes()

    def _load_ontology(self) -> None:
        """Load the OWL/Turtle ontology file."""
        if self.ontology_path.exists():
            self.ontology_graph.parse(str(self.ontology_path), format="turtle")
            if not len(self.ontology_graph):
                raise ValueError(f"Empty ontology: {self.ontology_path}")
            logger.info(
                f"Loaded ontology with {len(self.ontology_graph)} triples from {self.ontology_path}"
            )
        else:
            raise FileNotFoundError(f"Ontology file not found: {self.ontology_path}")

    def _load_shapes(self) -> None:
        """Load the SHACL shapes file."""
        if self.shapes_path.exists():
            self.shapes_graph.parse(str(self.shapes_path), format="turtle")
            if not len(self.shapes_graph):
                raise ValueError(f"Empty SHACL shapes: {self.shapes_path}")
            logger.info(
                f"Loaded SHACL shapes with {len(self.shapes_graph)} triples from {self.shapes_path}"
            )
        else:
            raise FileNotFoundError(f"SHACL shapes file not found: {self.shapes_path}")

    def validate_data_graph(self, data_graph: Graph) -> ValidationResult:
        """Validate an RDF data graph against SHACL shapes (including SHACL-SPARQL)."""
        conforms, results_graph, results_text = shacl_validate(
            data_graph,
            shacl_graph=self.shapes_graph,
            ont_graph=self.ontology_graph,
            inference="rdfs",
            advanced=True,
            abort_on_first=False,
        )

        violations = self._extract_violations(results_graph) if not conforms else []

        logger.info(
            f"SHACL validation {'PASSED' if conforms else 'FAILED'}: {len(violations)} violation(s)"
        )

        return ValidationResult(
            conforms=conforms,
            violations=violations,
            report_text=results_text,
        )

    def _extract_violations(self, results_graph: Graph) -> list[SHACLViolation]:
        """Extract structured violation information from SHACL results graph."""
        violations: list[SHACLViolation] = []
        sh = Namespace("http://www.w3.org/ns/shacl#")

        for result in results_graph.subjects(RDF.type, sh.ValidationResult):
            focus_node = str(results_graph.value(result, sh.focusNode) or "unknown")
            path = str(results_graph.value(result, sh.resultPath) or "unknown")
            message = str(results_graph.value(result, sh.resultMessage) or "No message")
            severity = str(results_graph.value(result, sh.resultSeverity) or "Violation")

            violations.append(
                SHACLViolation(
                    focus_node=focus_node,
                    path=path,
                    message=message,
                    severity=severity,
                )
            )

        return violations

    def validate_extraction_result(
        self,
        result: ExtractionResult,
        source_text: str | None = None,
        rejection_log_path: Path | None = None,
    ) -> ExtractionValidationReport:
        """Neuro-symbolic validation gate for ExtractionResult before graph ingestion.

        1. Checks individual causal triples against ontology & causal direction rules
        2. Checks that claims are grounded by verbatim EvidenceSpans
        3. Converts the filtered ExtractionResult to RDF and runs full pyshacl validation
        4. Logs any rejected triples to `rejection_log_path` if provided
        """
        valid_cictt = {c.value for c in CICTTCode}
        valid_hfacs = {h.value for h in HFACSCategory}
        valid_phases = {p.value for p in FlightPhaseCode}

        accepted_triples: list[CausalTriple] = []
        rejected_triples: list[RejectedTriple] = []
        rejected_claims: list[str] = []

        sections: dict[tuple[str | None, str | None, int | None, str | None], SourceSection] = {}
        for source_section in result.source_sections:
            if (
                hashlib.sha256(source_section.text.encode()).hexdigest()
                != source_section.text_sha256
            ):
                raise ValueError(f"Source section checksum changed for {result.source_id}")
            locator = (
                source_section.document_version,
                source_section.section,
                source_section.page,
                str(source_section.source_url),
            )
            if locator in sections:
                raise ValueError(f"Duplicate source section for {result.source_id}")
            sections[locator] = source_section

        def section_for(span: EvidenceSpan) -> SourceSection | None:
            return sections.get((span.document_version, span.section, span.page, span.source_url))

        valid_spans = {}
        for span in result.evidence_spans:
            if span.source_doc_id != result.source_id or span.source != result.source_type:
                continue
            section = section_for(span)
            text = section.text if section is not None else source_text if not sections else None
            start, end = span.char_start, span.char_end
            if (
                text is not None
                and start is not None
                and end is not None
                and 0 <= start < end <= len(text)
                and text[start:end] == span.verbatim_quote
            ):
                valid_spans[span.span_id] = span

        for triple in result.causal_triples:
            rejection = self._check_triple_rules(triple, valid_cictt, valid_hfacs, valid_phases)
            if rejection is None and triple.predicate.upper() in {"ENABLES", "CONTRIBUTED_TO"}:
                evidence = triple.evidence
                section = section_for(evidence) if evidence else None
                if (
                    not triple.reviewed
                    or evidence is None
                    or evidence.span_id not in valid_spans
                    or section is None
                    or section.status != "final"
                ):
                    rejection = RejectedTriple(
                        triple,
                        "Causal assertion requires reviewed final source evidence",
                        "UnreviewedCausalAssertion",
                    )
            if rejection is not None:
                rejected_triples.append(rejection)
            else:
                accepted_triples.append(triple)

        accepted_claims = []
        for claim in result.claims:
            supports = [valid_spans.get(span_id) for span_id in claim.evidence_span_ids]
            if not supports or any(
                span is None or span.verbatim_quote != claim.statement for span in supports
            ):
                rejected_claims.append(f"Claim lacks exact linked evidence: {claim.statement[:60]}")
                continue
            for support in supports:
                assert support is not None
                section = section_for(support)
                if section is not None:
                    expected = {
                        "final": ClaimStatus.ACTIVE,
                        "reported": ClaimStatus.ACTIVE,
                        "preliminary": ClaimStatus.PRELIMINARY,
                        "superseded": ClaimStatus.SUPERSEDED,
                    }[section.status]
                    if claim.status != expected:
                        break
            else:
                accepted_claims.append(claim)
                continue
            rejected_claims.append(
                f"Claim status disagrees with its source: {claim.statement[:60]}"
            )

        sanitized = result.model_copy(
            update={
                "causal_triples": accepted_triples,
                "evidence_spans": list(valid_spans.values()),
                "claims": accepted_claims,
            }
        )

        # Run full SHACL validation over RDF graph of sanitized extraction
        rdf_graph = self.extraction_result_to_rdf(sanitized)
        shacl_result = self.validate_data_graph(rdf_graph)

        if rejected_triples or rejected_claims:
            logger.warning(
                f"Quarantined {len(rejected_triples)} triple(s) and "
                f"{len(rejected_claims)} claim(s) for {result.source_id}"
            )
            if rejection_log_path is not None:
                self._append_rejection_log(
                    rejection_log_path, result.source_id, rejected_triples, rejected_claims
                )

        return ExtractionValidationReport(
            validated_result=sanitized,
            validation_result=shacl_result,
            rejected_triples=rejected_triples,
            rejected_claims=rejected_claims,
        )

    @staticmethod
    def _check_triple_rules(
        triple: CausalTriple,
        valid_cictt: set[str],
        valid_hfacs: set[str],
        valid_phases: set[str],
    ) -> RejectedTriple | None:
        """Apply symbolic ontology checks to a single triple."""
        pred = triple.predicate.upper()

        if pred == "ENABLES":
            if triple.subject_id not in valid_hfacs:
                return RejectedTriple(
                    triple,
                    f"Unknown source HFACS code: {triple.subject_id}",
                    "UnknownHFACSCode",
                )
            if triple.object_id not in valid_hfacs:
                return RejectedTriple(
                    triple,
                    f"Unknown target HFACS code: {triple.object_id}",
                    "UnknownHFACSCode",
                )
            src_lvl = HFACS_LEVEL_MAP[triple.subject_id]
            tgt_lvl = HFACS_LEVEL_MAP[triple.object_id]
            if src_lvl <= tgt_lvl:
                return RejectedTriple(
                    triple,
                    (
                        f"Invalid causal direction {triple.subject_id} (L{src_lvl}) "
                        f"-> {triple.object_id} (L{tgt_lvl}): must flow from higher to lower tier."
                    ),
                    "EnablesDirectionConstraint",
                )

        elif pred == "CONTRIBUTED_TO":
            if triple.subject_id not in valid_hfacs:
                return RejectedTriple(
                    triple,
                    f"Unknown HFACS code: {triple.subject_id}",
                    "UnknownHFACSCode",
                )
            if triple.object_id not in valid_cictt:
                return RejectedTriple(
                    triple,
                    f"Untyped CICTT occurrence code: {triple.object_id}",
                    "UnknownCICTTCode",
                )

        elif pred in ("CLASSIFIED_AS", "PRECURSOR_FOR"):
            if triple.object_id not in valid_cictt:
                return RejectedTriple(
                    triple,
                    f"Untyped CICTT occurrence code: {triple.object_id}",
                    "UnknownCICTTCode",
                )

        elif pred == "OCCURRED_IN_PHASE" and triple.object_id not in valid_phases:
            return RejectedTriple(
                triple,
                f"Invalid ADREP flight phase: {triple.object_id}",
                "UnknownFlightPhase",
            )

        return None

    @staticmethod
    def _append_rejection_log(
        log_path: Path,
        source_id: str,
        rejected_triples: list[RejectedTriple],
        rejected_claims: list[str],
    ) -> None:
        """Write rejected triples and claims to a JSONL audit log."""
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with open(log_path, "a", encoding="utf-8") as f:
            for rej in rejected_triples:
                entry = {"source_id": source_id, "type": "triple", **rej.to_dict()}
                f.write(json.dumps(entry) + "\n")
            for claim_err in rejected_claims:
                entry = {"source_id": source_id, "type": "claim", "reason": claim_err}
                f.write(json.dumps(entry) + "\n")

    def extraction_result_to_rdf(self, result: ExtractionResult) -> Graph:
        """Convert a full ExtractionResult into an RDF graph for SHACL validation."""
        g = Graph()
        g.bind("aero", AERO)
        g.bind("data", DATA)

        for inv in result.investigations:
            self._add_investigation(g, inv)
            inv_uri = URIRef(f"http://aerograph.dev/data/investigation/{inv.ntsb_id}")
            for ac in result.aircraft:
                ac_uri = self._add_aircraft(g, ac)
                g.add((inv_uri, AERO.involved_aircraft, ac_uri))
            for occ in result.occurrence_categories:
                occ_uri = self._add_occurrence(g, occ)
                g.add((inv_uri, AERO.classified_as, occ_uri))
            for fp in result.flight_phases:
                fp_uri = self._add_flight_phase(g, fp)
                g.add((inv_uri, AERO.occurred_in_phase, fp_uri))

        for rep in result.incident_reports:
            self._add_incident_report(g, rep)

        for factor in result.hfacs_factors:
            self._add_hfacs_factor(g, factor)

        for occ in result.occurrence_categories:
            self._add_occurrence(g, occ)

        span_uris = {
            span.span_id: self._add_evidence_span(g, span, idx)
            for idx, span in enumerate(result.evidence_spans)
        }

        for idx, claim in enumerate(result.claims):
            claim_uri = self._add_claim(g, claim, result.source_id, idx)
            for span_id in claim.evidence_span_ids:
                if span_id in span_uris:
                    g.add((claim_uri, AERO.supported_by, span_uris[span_id]))

        for triple in result.causal_triples:
            pred = triple.predicate.upper()
            if pred == "ENABLES":
                src = URIRef(f"http://aerograph.dev/data/hfacs/{triple.subject_id}")
                tgt = URIRef(f"http://aerograph.dev/data/hfacs/{triple.object_id}")
                g.add((src, AERO.enables, tgt))
            elif pred == "CONTRIBUTED_TO":
                src = URIRef(f"http://aerograph.dev/data/hfacs/{triple.subject_id}")
                tgt = URIRef(f"http://aerograph.dev/data/cictt/{triple.object_id}")
                g.add((src, AERO.contributed_to, tgt))

        return g

    def investigation_to_rdf(self, investigation: Investigation) -> Graph:
        """Convert an Investigation Pydantic model to an RDF data graph."""
        g = Graph()
        g.bind("aero", AERO)
        self._add_investigation(g, investigation)
        return g

    def hfacs_factor_to_rdf(self, factor: HFACSFactor) -> Graph:
        """Convert an HFACSFactor Pydantic model to an RDF data graph."""
        g = Graph()
        g.bind("aero", AERO)
        self._add_hfacs_factor(g, factor)
        return g

    @staticmethod
    def _add_investigation(g: Graph, inv: Investigation) -> URIRef:
        node = URIRef(f"http://aerograph.dev/data/investigation/{inv.ntsb_id}")
        g.add((node, RDF.type, AERO.Investigation))
        g.add((node, AERO.ntsb_id, Literal(inv.ntsb_id)))
        g.add((node, AERO.event_date, Literal(str(inv.event_date), datatype=XSD.date)))
        g.add((node, AERO.location, Literal(inv.location)))
        g.add((node, AERO.severity, Literal(inv.severity.value)))
        if inv.probable_cause_text:
            g.add((node, AERO.probable_cause_text, Literal(inv.probable_cause_text)))
        if inv.report_url:
            g.add((node, AERO.report_url, Literal(inv.report_url, datatype=XSD.anyURI)))
        return node

    @staticmethod
    def _add_incident_report(g: Graph, rep: IncidentReport) -> URIRef:
        node = URIRef(f"http://aerograph.dev/data/incident/{rep.asrs_acn}")
        g.add((node, RDF.type, AERO.IncidentReport))
        g.add((node, AERO.asrs_acn, Literal(rep.asrs_acn)))
        g.add((node, AERO.synopsis, Literal(rep.synopsis)))
        if rep.narrative:
            g.add((node, AERO.narrative, Literal(rep.narrative)))
        if rep.primary_problem:
            g.add((node, AERO.primary_problem, Literal(rep.primary_problem)))
        return node

    @staticmethod
    def _add_aircraft(g: Graph, ac: Aircraft) -> URIRef:
        key = f"{ac.make}_{ac.model}_{ac.registration or 'unknown'}".replace(" ", "_")
        node = URIRef(f"http://aerograph.dev/data/aircraft/{key}")
        g.add((node, RDF.type, AERO.Aircraft))
        g.add((node, AERO.make, Literal(ac.make)))
        g.add((node, AERO.model, Literal(ac.model)))
        g.add((node, AERO.category, Literal(ac.category.value)))
        g.add((node, AERO.propulsion_type, Literal(ac.propulsion_type.value)))
        return node

    @staticmethod
    def _add_flight_phase(g: Graph, fp: FlightPhase) -> URIRef:
        node = URIRef(f"http://aerograph.dev/data/phase/{fp.adrep_phase.value}")
        g.add((node, RDF.type, AERO.FlightPhase))
        g.add((node, AERO.adrep_phase, Literal(fp.adrep_phase.value)))
        return node

    @staticmethod
    def _add_occurrence(g: Graph, occ: OccurrenceCategory) -> URIRef:
        node = URIRef(f"http://aerograph.dev/data/cictt/{occ.cictt_code.value}")
        g.add((node, RDF.type, AERO.OccurrenceCategory))
        g.add((node, AERO.cictt_code, Literal(occ.cictt_code.value)))
        return node

    @staticmethod
    def _add_hfacs_factor(g: Graph, factor: HFACSFactor) -> URIRef:
        node = URIRef(f"http://aerograph.dev/data/hfacs/{factor.code.value}")
        g.add((node, RDF.type, AERO.HFACSFactor))
        g.add((node, AERO.hfacs_level, Literal(factor.level.value, datatype=XSD.integer)))
        g.add((node, AERO.hfacs_code, Literal(factor.code.value)))
        g.add((node, AERO.label, Literal(factor.label)))
        return node

    @staticmethod
    def _add_evidence_span(g: Graph, span: EvidenceSpan, idx: int) -> URIRef:
        node = URIRef(f"http://aerograph.dev/data/evidence/{span.source_doc_id}_{idx}")
        g.add((node, RDF.type, AERO.EvidenceSpan))
        g.add((node, AERO.source_doc_id, Literal(span.source_doc_id)))
        g.add((node, AERO.verbatim_quote, Literal(span.verbatim_quote)))
        if span.section:
            g.add((node, AERO.section, Literal(span.section)))
        return node

    @staticmethod
    def _add_claim(g: Graph, claim: Claim, source_id: str, idx: int) -> URIRef:
        node = URIRef(f"http://aerograph.dev/data/claim/{source_id}_{idx}")
        g.add((node, RDF.type, AERO.Claim))
        g.add((node, AERO.statement, Literal(claim.statement)))
        g.add((node, AERO.claim_status, Literal(claim.status.value)))
        return node
