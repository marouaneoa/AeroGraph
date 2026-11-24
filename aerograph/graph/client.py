"""Neo4j graph client and ingestor for AeroGraph knowledge graph operations."""

from __future__ import annotations

import hashlib
from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from neo4j import Driver, GraphDatabase, Session

from aerograph.config import Neo4jSettings, get_settings
from aerograph.models.domain import ClaimStatus
from aerograph.utils.logging import get_logger

if TYPE_CHECKING:
    from aerograph.models.domain import (
        Aircraft,
        Claim,
        EvidenceSpan,
        ExtractionResult,
        IncidentReport,
        Investigation,
    )

logger = get_logger(__name__)


class GraphClient:
    """Neo4j graph database client.

    Manages the Neo4j driver lifecycle and provides methods for
    executing Cypher queries against the AeroGraph knowledge graph.
    """

    def __init__(self, settings: Neo4jSettings | None = None) -> None:
        self.settings = settings or get_settings().neo4j
        self._driver: Driver | None = None

    @property
    def driver(self) -> Driver:
        """Get or create the Neo4j driver."""
        if self._driver is None:
            self._driver = GraphDatabase.driver(
                self.settings.uri,
                auth=(self.settings.user, self.settings.password),
            )
            logger.info(f"Connected to Neo4j at {self.settings.uri}")
        return self._driver

    def close(self) -> None:
        """Close the Neo4j driver."""
        if self._driver is not None:
            self._driver.close()
            self._driver = None
            logger.info("Neo4j connection closed")

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        """Get a Neo4j session as a context manager."""
        session = self.driver.session(database=self.settings.database)
        try:
            yield session
        finally:
            session.close()

    def verify_connectivity(self) -> bool:
        """Verify that the Neo4j connection is working."""
        try:
            self.driver.verify_connectivity()
            logger.info("Neo4j connectivity verified")
            return True
        except Exception as e:
            logger.debug(f"Neo4j connectivity check failed: {e}")
            return False

    def run_query(
        self, cypher: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Execute a Cypher query and return results as list of dicts."""
        with self.session() as session:
            result = session.run(cypher, parameters or {})
            return [record.data() for record in result]

    def run_write(self, cypher: str, parameters: dict[str, Any] | None = None) -> Any:
        """Execute a write Cypher query within a transaction."""
        with self.session() as session:
            result = session.execute_write(lambda tx: tx.run(cypher, parameters or {}).consume())
            return result

    def setup_constraints(self) -> None:
        """Create uniqueness constraints and indexes for the AeroGraph schema."""
        constraints = [
            (
                "CREATE CONSTRAINT investigation_id IF NOT EXISTS "
                "FOR (i:Investigation) REQUIRE i.ntsb_id IS UNIQUE"
            ),
            (
                "CREATE CONSTRAINT incident_report_acn IF NOT EXISTS "
                "FOR (r:IncidentReport) REQUIRE r.asrs_acn IS UNIQUE"
            ),
            (
                "CREATE CONSTRAINT aircraft_key IF NOT EXISTS "
                "FOR (a:Aircraft) REQUIRE a.key IS UNIQUE"
            ),
            (
                "CREATE CONSTRAINT occurrence_category_code IF NOT EXISTS "
                "FOR (o:OccurrenceCategory) REQUIRE o.cictt_code IS UNIQUE"
            ),
            (
                "CREATE CONSTRAINT hfacs_factor_code IF NOT EXISTS "
                "FOR (h:HFACSFactor) REQUIRE h.code IS UNIQUE"
            ),
            (
                "CREATE CONSTRAINT flight_phase_code IF NOT EXISTS "
                "FOR (fp:FlightPhase) REQUIRE fp.adrep_phase IS UNIQUE"
            ),
            (
                "CREATE CONSTRAINT evidence_span_id IF NOT EXISTS "
                "FOR (e:EvidenceSpan) REQUIRE e.span_id IS UNIQUE"
            ),
            ("CREATE CONSTRAINT claim_id IF NOT EXISTS FOR (c:Claim) REQUIRE c.claim_id IS UNIQUE"),
            (
                "CREATE INDEX investigation_date IF NOT EXISTS "
                "FOR (i:Investigation) ON (i.event_date)"
            ),
            (
                "CREATE INDEX investigation_severity IF NOT EXISTS "
                "FOR (i:Investigation) ON (i.severity)"
            ),
            ("CREATE INDEX hfacs_level IF NOT EXISTS FOR (h:HFACSFactor) ON (h.level)"),
        ]

        for cypher in constraints:
            try:
                self.run_write(cypher)
            except Exception as e:
                logger.warning(f"Constraint/index setup note: {e}")

        logger.info(f"Applied {len(constraints)} constraints/indexes")

    def setup_vector_index(self, dimension: int = 384) -> None:
        """Create Neo4j 5 native vector index on EvidenceSpan embeddings."""
        cypher = (
            "CREATE VECTOR INDEX evidence_embeddings IF NOT EXISTS "
            "FOR (e:EvidenceSpan) ON (e.embedding) "
            "OPTIONS {indexConfig: {`vector.dimensions`: $dim, "
            "`vector.similarity_function`: 'cosine'}}"
        )
        try:
            self.run_write(cypher, {"dim": dimension})
        except Exception as e:
            logger.warning(f"Vector index creation skipped: {e}")

    def seed_taxonomy_nodes(self) -> None:
        """Seed the graph with CICTT, HFACS, and ADREP FlightPhase reference nodes."""
        from aerograph.models.domain import CICTTCode, FlightPhaseCode

        cictt_descriptions = {
            "ARC": "Abnormal Runway Contact",
            "BIRD": "Birdstrike / Wildlife",
            "CFIT": "Controlled Flight Into Terrain",
            "CTOL": "Collision with Obstacle During Takeoff/Landing",
            "EVAC": "Evacuation",
            "EXTL": "External Load",
            "F-NI": "Fire/Smoke (Non-Impact)",
            "F-POST": "Fire/Smoke (Post-Impact)",
            "GCOL": "Ground Collision",
            "GTOW": "Glider Towing",
            "ICE": "Icing",
            "LOC-G": "Loss of Control - Ground",
            "LOC-I": "Loss of Control - Inflight",
            "LOLI": "Loss of Lifting Conditions",
            "LALT": "Low Altitude Operations",
            "MED": "Medical",
            "NAV": "Navigation Errors",
            "OTHR": "Other",
            "RE": "Runway Excursion",
            "RI": "Runway Incursion",
            "SEC": "Security Related",
            "SCF-NP": "System/Component Failure (Non-Powerplant)",
            "SCF-PP": "System/Component Failure (Powerplant)",
            "TURB": "Turbulence Encounter",
            "USOS": "Undershoot / Overshoot",
            "UIMC": "Unintended Flight into IMC",
            "UNK": "Unknown / Undetermined",
            "WILD": "Wildlife (non-bird)",
            "WSTRW": "Windshear / Thunderstorm",
        }

        for cictt_code in CICTTCode:
            self.run_write(
                "MERGE (o:OccurrenceCategory {cictt_code: $code}) SET o.description = $description",
                {
                    "code": cictt_code.value,
                    "description": cictt_descriptions.get(cictt_code.value, ""),
                },
            )

        hfacs_data = {
            "ORG-RM": (4, "Resource Management"),
            "ORG-OC": (4, "Organizational Climate"),
            "ORG-OP": (4, "Organizational Process"),
            "SUP-IS": (3, "Inadequate Supervision"),
            "SUP-PIO": (3, "Planned Inappropriate Operations"),
            "SUP-FTC": (3, "Failure to Correct Problem"),
            "SUP-SV": (3, "Supervisory Violations"),
            "PRE-AMS": (2, "Adverse Mental State"),
            "PRE-APS": (2, "Adverse Physiological State"),
            "PRE-PML": (2, "Physical/Mental Limitation"),
            "PRE-CRM": (2, "CRM Failure"),
            "PRE-PR": (2, "Personal Readiness"),
            "PRE-PE": (2, "Physical Environment"),
            "PRE-TE": (2, "Technological Environment"),
            "ACT-SBE": (1, "Skill-Based Error"),
            "ACT-DE": (1, "Decision Error"),
            "ACT-PE": (1, "Perceptual Error"),
            "ACT-RV": (1, "Routine Violation"),
            "ACT-EV": (1, "Exceptional Violation"),
        }

        for hfacs_code, (level, label) in hfacs_data.items():
            self.run_write(
                "MERGE (h:HFACSFactor {code: $code}) SET h.level = $level, h.label = $label",
                {"code": hfacs_code, "level": level, "label": label},
            )

        phase_labels = {
            "standing": "Standing",
            "taxi": "Taxi",
            "takeoff": "Takeoff",
            "initial_climb": "Initial Climb",
            "en_route": "En Route",
            "cruise": "Cruise",
            "descent": "Descent",
            "approach": "Approach",
            "landing": "Landing",
            "maneuvering": "Maneuvering",
            "unknown": "Unknown",
        }

        for phase_code in FlightPhaseCode:
            label = phase_labels.get(phase_code.value, phase_code.value)
            self.run_write(
                "MERGE (fp:FlightPhase {adrep_phase: $phase}) SET fp.label = $label",
                {"phase": phase_code.value, "label": label},
            )

        logger.info("Seeded CICTT, HFACS, and FlightPhase taxonomy nodes")


class GraphIngestor:
    """Ingests validated extraction results into the Neo4j knowledge graph."""

    def __init__(self, client: GraphClient) -> None:
        self.client = client

    @staticmethod
    def aircraft_key(aircraft: Aircraft) -> str:
        """Compute deterministic unique key for an Aircraft node."""
        reg = aircraft.registration or "unregistered"
        return f"{aircraft.make.upper()}:{aircraft.model.upper()}:{reg.upper()}"

    @staticmethod
    def _stable_id(prefix: str, *parts: str) -> str:
        digest = hashlib.sha1("::".join(parts).encode("utf-8")).hexdigest()[:16]
        return f"{prefix}_{digest}"

    def ingest_investigation(self, investigation: Investigation) -> None:
        """Ingest a single Investigation node into Neo4j."""
        self.client.run_write(
            """
            MERGE (i:Investigation {ntsb_id: $ntsb_id})
            SET i.event_date = date($event_date),
                i.location = $location,
                i.severity = $severity,
                i.probable_cause_text = $probable_cause_text,
                i.report_url = $report_url,
                i.report_status = $report_status,
                i.far_part = $far_part,
                i.source = $source
            """,
            {
                "ntsb_id": investigation.ntsb_id,
                "event_date": str(investigation.event_date),
                "location": investigation.location,
                "severity": investigation.severity.value,
                "probable_cause_text": investigation.probable_cause_text or "",
                "report_url": investigation.report_url or "",
                "report_status": investigation.report_status,
                "far_part": investigation.far_part or "",
                "source": investigation.source.value,
            },
        )

    def ingest_incident_report(self, report: IncidentReport) -> None:
        """Ingest a single IncidentReport node into Neo4j."""
        self.client.run_write(
            """
            MERGE (r:IncidentReport {asrs_acn: $asrs_acn})
            SET r.date = $date,
                r.synopsis = $synopsis,
                r.narrative = $narrative,
                r.primary_problem = $primary_problem,
                r.reporter_type = $reporter_type,
                r.source = $source
            """,
            {
                "asrs_acn": report.asrs_acn,
                "date": str(report.date) if report.date else None,
                "synopsis": report.synopsis,
                "narrative": report.narrative or "",
                "primary_problem": report.primary_problem or "",
                "reporter_type": report.reporter_type or "",
                "source": report.source.value,
            },
        )

    def ingest_aircraft(self, aircraft: Aircraft) -> str:
        """Ingest an Aircraft node and return its key."""
        key = self.aircraft_key(aircraft)
        self.client.run_write(
            """
            MERGE (a:Aircraft {key: $key})
            SET a.make = $make,
                a.model = $model,
                a.category = $category,
                a.propulsion_type = $propulsion_type,
                a.registration = $registration,
                a.serial_number = $serial_number
            """,
            {
                "key": key,
                "make": aircraft.make,
                "model": aircraft.model,
                "category": aircraft.category.value,
                "propulsion_type": aircraft.propulsion_type.value,
                "registration": aircraft.registration or "",
                "serial_number": aircraft.serial_number or "",
            },
        )
        return key

    def ingest_evidence_span(self, span: EvidenceSpan) -> str:
        """Ingest an EvidenceSpan node and return its span_id."""
        span_id = self._stable_id("ev", span.source_doc_id, span.verbatim_quote)
        self.client.run_write(
            """
            MERGE (e:EvidenceSpan {span_id: $span_id})
            SET e.source_doc_id = $source_doc_id,
                e.section = $section,
                e.verbatim_quote = $verbatim_quote,
                e.char_start = $char_start,
                e.char_end = $char_end,
                e.source = $source
            """,
            {
                "span_id": span_id,
                "source_doc_id": span.source_doc_id,
                "section": span.section or "",
                "verbatim_quote": span.verbatim_quote,
                "char_start": span.char_start,
                "char_end": span.char_end,
                "source": span.source.value,
            },
        )
        return span_id

    def ingest_claim(self, claim: Claim, source_id: str) -> str:
        """Ingest a Claim node and return its claim_id."""
        claim_id = self._stable_id("cl", source_id, claim.statement)
        self.client.run_write(
            """
            MERGE (c:Claim {claim_id: $claim_id})
            SET c.statement = $statement,
                c.status = $status,
                c.confidence = $confidence,
                c.valid_from = $valid_from,
                c.valid_to = $valid_to,
                c.source_investigation_id = $source_investigation_id
            """,
            {
                "claim_id": claim_id,
                "statement": claim.statement,
                "status": claim.status.value,
                "confidence": claim.confidence,
                "valid_from": str(claim.valid_from) if claim.valid_from else None,
                "valid_to": str(claim.valid_to) if claim.valid_to else None,
                "source_investigation_id": claim.source_investigation_id or source_id,
            },
        )
        return claim_id

    def link_investigation_aircraft(self, ntsb_id: str, aircraft_key: str) -> None:
        """Create INVOLVED_AIRCRAFT relationship."""
        self.client.run_write(
            """
            MATCH (i:Investigation {ntsb_id: $ntsb_id})
            MATCH (a:Aircraft {key: $aircraft_key})
            MERGE (i)-[:INVOLVED_AIRCRAFT]->(a)
            """,
            {"ntsb_id": ntsb_id, "aircraft_key": aircraft_key},
        )

    def link_investigation_phase(self, ntsb_id: str, phase: str) -> None:
        """Create OCCURRED_IN_PHASE relationship."""
        self.client.run_write(
            """
            MATCH (i:Investigation {ntsb_id: $ntsb_id})
            MATCH (fp:FlightPhase {adrep_phase: $phase})
            MERGE (i)-[:OCCURRED_IN_PHASE]->(fp)
            """,
            {"ntsb_id": ntsb_id, "phase": phase},
        )

    def link_investigation_occurrence(self, ntsb_id: str, cictt_code: str) -> None:
        """Create CLASSIFIED_AS relationship."""
        self.client.run_write(
            """
            MATCH (i:Investigation {ntsb_id: $ntsb_id})
            MATCH (o:OccurrenceCategory {cictt_code: $code})
            MERGE (i)-[:CLASSIFIED_AS]->(o)
            """,
            {"ntsb_id": ntsb_id, "code": cictt_code},
        )

    def link_hfacs_enables(self, source_code: str, target_code: str) -> None:
        """Create ENABLES causal chain between HFACS factors."""
        self.client.run_write(
            """
            MATCH (h1:HFACSFactor {code: $source})
            MATCH (h2:HFACSFactor {code: $target})
            MERGE (h1)-[:ENABLES]->(h2)
            """,
            {"source": source_code, "target": target_code},
        )

    def link_hfacs_contributed_to(self, hfacs_code: str, cictt_code: str) -> None:
        """Create CONTRIBUTED_TO relationship."""
        self.client.run_write(
            """
            MATCH (h:HFACSFactor {code: $hfacs_code})
            MATCH (o:OccurrenceCategory {cictt_code: $cictt_code})
            MERGE (h)-[:CONTRIBUTED_TO]->(o)
            """,
            {"hfacs_code": hfacs_code, "cictt_code": cictt_code},
        )

    def link_precursor(
        self,
        asrs_acn: str,
        cictt_code: str,
        score: float = 0.8,
        explanation: str = "",
    ) -> None:
        """Create PRECURSOR_FOR cross-dataset link (ASRS -> NTSB category)."""
        self.client.run_write(
            """
            MATCH (r:IncidentReport {asrs_acn: $acn})
            MATCH (o:OccurrenceCategory {cictt_code: $code})
            MERGE (r)-[rel:PRECURSOR_FOR]->(o)
            SET rel.score = $score, rel.explanation = $explanation
            """,
            {"acn": asrs_acn, "code": cictt_code, "score": score, "explanation": explanation},
        )

    def link_claim_evidence(self, claim_id: str, span_id: str) -> None:
        """Create SUPPORTED_BY relationship from Claim to EvidenceSpan."""
        self.client.run_write(
            """
            MATCH (c:Claim {claim_id: $claim_id})
            MATCH (e:EvidenceSpan {span_id: $span_id})
            MERGE (c)-[:SUPPORTED_BY]->(e)
            """,
            {"claim_id": claim_id, "span_id": span_id},
        )

    def link_claim_superseded(self, old_claim_id: str, new_claim_id: str) -> None:
        """Create SUPERSEDED_BY relationship for preliminary -> final revisions."""
        self.client.run_write(
            """
            MATCH (old:Claim {claim_id: $old_id})
            MATCH (new:Claim {claim_id: $new_id})
            MERGE (old)-[:SUPERSEDED_BY]->(new)
            """,
            {"old_id": old_claim_id, "new_id": new_claim_id},
        )

    def link_source_claim(self, source_id: str, claim_id: str, is_ntsb: bool) -> None:
        """Link Investigation or IncidentReport to its extracted Claim."""
        label = "Investigation" if is_ntsb else "IncidentReport"
        key_prop = "ntsb_id" if is_ntsb else "asrs_acn"
        self.client.run_write(
            f"""
            MATCH (s:{label} {{{key_prop}: $source_id}})
            MATCH (c:Claim {{claim_id: $claim_id}})
            MERGE (s)-[:HAS_CLAIM]->(c)
            """,
            {"source_id": source_id, "claim_id": claim_id},
        )

    def link_source_hfacs(self, source_id: str, hfacs_code: str, is_ntsb: bool) -> None:
        """Link Investigation or IncidentReport to observed HFACSFactor."""
        label = "Investigation" if is_ntsb else "IncidentReport"
        key_prop = "ntsb_id" if is_ntsb else "asrs_acn"
        self.client.run_write(
            f"""
            MATCH (s:{label} {{{key_prop}: $source_id}})
            MATCH (h:HFACSFactor {{code: $code}})
            MERGE (s)-[:EXHIBITS_FACTOR]->(h)
            """,
            {"source_id": source_id, "code": hfacs_code},
        )

    def ingest_extraction_result(self, result: ExtractionResult) -> None:
        """Persist a full validated ExtractionResult into Neo4j."""
        is_ntsb = bool(result.investigations)
        for inv in result.investigations:
            self.ingest_investigation(inv)
            for ac in result.aircraft:
                ac_key = self.ingest_aircraft(ac)
                self.link_investigation_aircraft(inv.ntsb_id, ac_key)
            for fp in result.flight_phases:
                self.link_investigation_phase(inv.ntsb_id, fp.adrep_phase.value)
            for occ in result.occurrence_categories:
                self.link_investigation_occurrence(inv.ntsb_id, occ.cictt_code.value)
            for factor in result.hfacs_factors:
                self.link_source_hfacs(inv.ntsb_id, factor.code.value, is_ntsb=True)

        for rep in result.incident_reports:
            self.ingest_incident_report(rep)
            for factor in result.hfacs_factors:
                self.link_source_hfacs(rep.asrs_acn, factor.code.value, is_ntsb=False)

        span_ids = [self.ingest_evidence_span(span) for span in result.evidence_spans]
        active_claim_ids: list[str] = []
        superseded_claim_ids: list[str] = []

        for idx, claim in enumerate(result.claims):
            cid = self.ingest_claim(claim, result.source_id)
            if result.investigations or result.incident_reports:
                self.link_source_claim(result.source_id, cid, is_ntsb=is_ntsb)
            if span_ids:
                self.link_claim_evidence(cid, span_ids[min(idx, len(span_ids) - 1)])
            if claim.status == ClaimStatus.SUPERSEDED:
                superseded_claim_ids.append(cid)
            elif claim.status == ClaimStatus.ACTIVE:
                active_claim_ids.append(cid)

        if superseded_claim_ids and active_claim_ids:
            for old_cid in superseded_claim_ids:
                self.link_claim_superseded(old_cid, active_claim_ids[0])

        for triple in result.causal_triples:
            pred = triple.predicate.upper()
            if pred == "ENABLES":
                self.link_hfacs_enables(triple.subject_id, triple.object_id)
            elif pred == "CONTRIBUTED_TO":
                self.link_hfacs_contributed_to(triple.subject_id, triple.object_id)
            elif pred == "PRECURSOR_FOR":
                self.link_precursor(triple.subject_id, triple.object_id)
