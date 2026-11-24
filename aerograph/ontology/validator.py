"""Ontology loading and SHACL validation for AeroGraph.

This module handles:
1. Loading the OWL/Turtle ontology (aerograph.ttl)
2. Loading SHACL shapes (shapes.shacl.ttl)
3. Validating RDF data graphs against SHACL shapes before Neo4j ingestion
"""

from __future__ import annotations

from pathlib import Path

from rdflib import Graph, Namespace, URIRef, Literal, RDF, RDFS, XSD
from pyshacl import validate as shacl_validate

from aerograph.config import get_settings
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)

# AeroGraph namespace
AERO = Namespace("http://aerograph.dev/ontology#")


class OntologyManager:
    """Manages the AeroGraph OWL ontology and SHACL validation.

    Loads ontology and shape files, provides methods to convert Pydantic
    domain models into RDF and validate them against SHACL constraints.
    """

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
            logger.info(
                f"Loaded ontology with {len(self.ontology_graph)} triples "
                f"from {self.ontology_path}"
            )
        else:
            logger.warning(f"Ontology file not found: {self.ontology_path}")

    def _load_shapes(self) -> None:
        """Load the SHACL shapes file."""
        if self.shapes_path.exists():
            self.shapes_graph.parse(str(self.shapes_path), format="turtle")
            logger.info(
                f"Loaded SHACL shapes with {len(self.shapes_graph)} triples "
                f"from {self.shapes_path}"
            )
        else:
            logger.warning(f"SHACL shapes file not found: {self.shapes_path}")

    def validate_data_graph(self, data_graph: Graph) -> ValidationResult:
        """Validate a data graph against SHACL shapes.

        Args:
            data_graph: RDF graph containing extracted data to validate.

        Returns:
            ValidationResult with conformance status, violations, and report.
        """
        conforms, results_graph, results_text = shacl_validate(
            data_graph,
            shacl_graph=self.shapes_graph,
            ont_graph=self.ontology_graph,
            inference="rdfs",
            abort_on_first=False,
        )

        violations = self._extract_violations(results_graph) if not conforms else []

        logger.info(
            f"SHACL validation {'PASSED' if conforms else 'FAILED'}: "
            f"{len(violations)} violation(s)"
        )

        return ValidationResult(
            conforms=conforms,
            violations=violations,
            report_text=results_text,
        )

    def _extract_violations(self, results_graph: Graph) -> list[SHACLViolation]:
        """Extract structured violation information from SHACL results graph."""
        violations = []
        SH = Namespace("http://www.w3.org/ns/shacl#")

        for result in results_graph.subjects(RDF.type, SH.ValidationResult):
            focus_node = str(
                results_graph.value(result, SH.focusNode, default="unknown")
            )
            path = str(
                results_graph.value(result, SH.resultPath, default="unknown")
            )
            message = str(
                results_graph.value(result, SH.resultMessage, default="No message")
            )
            severity = str(
                results_graph.value(result, SH.resultSeverity, default="Violation")
            )

            violations.append(
                SHACLViolation(
                    focus_node=focus_node,
                    path=path,
                    message=message,
                    severity=severity,
                )
            )

        return violations

    def investigation_to_rdf(self, investigation: "Investigation") -> Graph:
        """Convert an Investigation Pydantic model to an RDF data graph.

        Args:
            investigation: Investigation domain model.

        Returns:
            RDF graph containing the investigation as triples.
        """
        from aerograph.models.domain import Investigation

        g = Graph()
        g.bind("aero", AERO)

        node = URIRef(f"http://aerograph.dev/data/investigation/{investigation.ntsb_id}")
        g.add((node, RDF.type, AERO.Investigation))
        g.add((node, AERO.ntsb_id, Literal(investigation.ntsb_id, datatype=XSD.string)))
        g.add((node, AERO.event_date, Literal(str(investigation.event_date), datatype=XSD.date)))
        g.add((node, AERO.location, Literal(investigation.location, datatype=XSD.string)))
        g.add((node, AERO.severity, Literal(investigation.severity.value, datatype=XSD.string)))

        if investigation.probable_cause_text:
            g.add((
                node,
                AERO.probable_cause_text,
                Literal(investigation.probable_cause_text, datatype=XSD.string),
            ))
        if investigation.report_url:
            g.add((
                node,
                AERO.report_url,
                Literal(investigation.report_url, datatype=XSD.anyURI),
            ))

        return g

    def hfacs_factor_to_rdf(self, factor: "HFACSFactor") -> Graph:
        """Convert an HFACSFactor Pydantic model to an RDF data graph."""
        from aerograph.models.domain import HFACSFactor

        g = Graph()
        g.bind("aero", AERO)

        node = URIRef(f"http://aerograph.dev/data/hfacs/{factor.code.value}")
        g.add((node, RDF.type, AERO.HFACSFactor))
        g.add((node, AERO.hfacs_level, Literal(factor.level.value, datatype=XSD.integer)))
        g.add((node, AERO.hfacs_code, Literal(factor.code.value, datatype=XSD.string)))
        g.add((node, AERO.label, Literal(factor.label, datatype=XSD.string)))

        return g


# =============================================================================
# Data classes for validation results
# =============================================================================


class SHACLViolation:
    """Represents a single SHACL validation violation."""

    def __init__(
        self,
        focus_node: str,
        path: str,
        message: str,
        severity: str,
    ) -> None:
        self.focus_node = focus_node
        self.path = path
        self.message = message
        self.severity = severity

    def __repr__(self) -> str:
        return f"SHACLViolation(node={self.focus_node}, path={self.path}, msg={self.message})"


class ValidationResult:
    """Result of SHACL validation."""

    def __init__(
        self,
        conforms: bool,
        violations: list[SHACLViolation],
        report_text: str,
    ) -> None:
        self.conforms = conforms
        self.violations = violations
        self.report_text = report_text

    @property
    def is_valid(self) -> bool:
        return self.conforms

    def __repr__(self) -> str:
        status = "VALID" if self.conforms else f"INVALID ({len(self.violations)} violations)"
        return f"ValidationResult({status})"
