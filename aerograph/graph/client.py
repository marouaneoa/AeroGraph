"""Neo4j graph client for AeroGraph knowledge graph operations.

Provides async-compatible Neo4j driver management and Cypher query execution.
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from neo4j import Driver, GraphDatabase, Session

from aerograph.config import Neo4jSettings, get_settings
from aerograph.utils.logging import get_logger

if TYPE_CHECKING:
    from aerograph.models.domain import IncidentReport, Investigation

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
            logger.error(f"Neo4j connectivity check failed: {e}")
            return False

    def run_query(
        self, cypher: str, parameters: dict[str, Any] | None = None
    ) -> list[dict[str, Any]]:
        """Execute a Cypher query and return results as list of dicts.

        Args:
            cypher: Cypher query string.
            parameters: Optional query parameters.

        Returns:
            List of result records as dictionaries.
        """
        with self.session() as session:
            result = session.run(cypher, parameters or {})
            return [record.data() for record in result]

    def run_write(self, cypher: str, parameters: dict[str, Any] | None = None) -> Any:
        """Execute a write Cypher query within a transaction.

        Args:
            cypher: Cypher write query string.
            parameters: Optional query parameters.

        Returns:
            Query result summary.
        """
        with self.session() as session:
            result = session.execute_write(lambda tx: tx.run(cypher, parameters or {}).consume())
            return result

    def setup_constraints(self) -> None:
        """Create uniqueness constraints and indexes for the AeroGraph schema."""
        constraints = [
            # Uniqueness constraints
            (
                "CREATE CONSTRAINT investigation_id IF NOT EXISTS "
                "FOR (i:Investigation) REQUIRE i.ntsb_id IS UNIQUE"
            ),
            (
                "CREATE CONSTRAINT incident_report_acn IF NOT EXISTS "
                "FOR (r:IncidentReport) REQUIRE r.asrs_acn IS UNIQUE"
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
            # Indexes for search performance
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
                logger.debug(f"Applied: {cypher[:60]}...")
            except Exception as e:
                logger.warning(f"Constraint/index may already exist: {e}")

        logger.info(f"Applied {len(constraints)} constraints/indexes")

    def seed_taxonomy_nodes(self) -> None:
        """Seed the graph with CICTT and HFACS taxonomy reference nodes.

        These are static reference data that should exist before any
        extraction results are ingested.
        """
        from aerograph.models.domain import CICTTCode, FlightPhaseCode

        # CICTT Occurrence Categories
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

        logger.info(f"Seeded {len(CICTTCode)} CICTT occurrence categories")

        # HFACS Factors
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

        logger.info(f"Seeded {len(hfacs_data)} HFACS factors")

        # Flight Phases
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

        logger.info(f"Seeded {len(FlightPhaseCode)} flight phases")


class GraphIngestor:
    """Ingests validated extraction results into the Neo4j knowledge graph."""

    def __init__(self, client: GraphClient) -> None:
        self.client = client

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

    def link_precursor(self, asrs_acn: str, cictt_code: str) -> None:
        """Create PRECURSOR_FOR cross-dataset link (ASRS → NTSB category)."""
        self.client.run_write(
            """
            MATCH (r:IncidentReport {asrs_acn: $acn})
            MATCH (o:OccurrenceCategory {cictt_code: $code})
            MERGE (r)-[:PRECURSOR_FOR]->(o)
            """,
            {"acn": asrs_acn, "code": cictt_code},
        )
