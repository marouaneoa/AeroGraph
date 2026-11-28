"""Neo4j graph client and ingestor for AeroGraph knowledge graph operations."""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

from neo4j import Driver, GraphDatabase, Session

from aerograph.config import Neo4jSettings, get_settings
from aerograph.utils.logging import get_logger

if TYPE_CHECKING:
    pass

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
