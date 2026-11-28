"""Unified GraphStore backend supporting Neo4j and local JSON/in-memory graph storage.

Allows the full AeroGraph pipeline (ingestion, SHACL validation, cross-dataset linking,
Hybrid Graph-RAG, FastAPI endpoints, Explorer UI, and evaluation benchmarks) to work
seamlessly both against a live Neo4j instance (`docker compose up`) and locally.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any, Protocol

from aerograph.config import DEFAULT_DATA_DIR, get_settings
from aerograph.graph.client import GraphClient
from aerograph.graph.linker import CrossDatasetLink
from aerograph.models.domain import (
    CICTTCode,
    ClaimStatus,
    ExtractionResult,
    FlightPhaseCode,
    Severity,
)
from aerograph.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_GRAPH_PATH = DEFAULT_DATA_DIR / "processed" / "knowledge_graph.json"
SNAPSHOT_VERSION = 2
CAUSAL_TYPES = frozenset({"ENABLES", "CONTRIBUTED_TO"})

CICTT_LABELS: dict[str, str] = {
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

HFACS_LABELS: dict[str, tuple[int, str]] = {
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


class GraphStore(Protocol):
    """Protocol for AeroGraph knowledge graph storage backends."""

    def get_stats(self) -> dict[str, Any]: ...
    def list_investigations(
        self,
        severity: Severity | None = None,
        occurrence: CICTTCode | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]: ...
    def get_investigation(self, ntsb_id: str) -> dict[str, Any] | None: ...
    def get_causal_paths(
        self, occurrence_code: str, max_depth: int = 3, source_id: str | None = None
    ) -> list[dict[str, Any]]: ...
    def get_subgraph(self, center_id: str | None = None, limit: int = 60) -> dict[str, Any]: ...
    def get_searchable_documents(self) -> list[dict[str, Any]]: ...
    def get_causal_context_for_docs(
        self, doc_ids: list[str], max_hops: int = 3
    ) -> dict[str, Any]: ...


class LocalGraphStore:
    """In-memory / JSON-persisted Knowledge Graph implementing the AeroGraph schema."""

    def __init__(self, persist_path: Path | None = None) -> None:
        self.persist_path = persist_path
        self.investigations: dict[str, dict[str, Any]] = {}
        self.incident_reports: dict[str, dict[str, Any]] = {}
        self.aircraft: dict[str, dict[str, Any]] = {}
        self.occurrences: dict[str, dict[str, Any]] = {
            c.value: {"cictt_code": c.value, "description": CICTT_LABELS.get(c.value, "")}
            for c in CICTTCode
        }
        self.hfacs_factors: dict[str, dict[str, Any]] = {
            code: {"code": code, "level": lvl, "label": lbl}
            for code, (lvl, lbl) in HFACS_LABELS.items()
        }
        self.flight_phases: dict[str, dict[str, Any]] = {
            p.value: {"adrep_phase": p.value, "label": p.value.replace("_", " ").title()}
            for p in FlightPhaseCode
        }
        self.claims: dict[str, dict[str, Any]] = {}
        self.evidence_spans: dict[str, dict[str, Any]] = {}
        # Edge list of dicts: {source_type, source_id, type, target_type, target_id, props}
        self.edges: list[dict[str, Any]] = []
        self._edge_keys: set[tuple[str, ...]] = set()

        if persist_path and persist_path.exists():
            self.load(persist_path)

    @staticmethod
    def _stable_id(prefix: str, *parts: str) -> str:
        digest = hashlib.sha1("::".join(parts).encode("utf-8")).hexdigest()[:16]
        return f"{prefix}_{digest}"

    def _add_edge(
        self,
        source_type: str,
        source_id: str,
        rel_type: str,
        target_type: str,
        target_id: str,
        props: dict[str, Any] | None = None,
    ) -> None:
        edge = {
            "source_type": source_type,
            "source_id": source_id,
            "type": rel_type,
            "target_type": target_type,
            "target_id": target_id,
            "props": props or {},
        }
        key = self._edge_key(edge)
        if key not in self._edge_keys:
            self._edge_keys.add(key)
            self.edges.append(edge)

    @staticmethod
    def _edge_key(edge: dict[str, Any]) -> tuple[str, ...]:
        props = edge["props"]
        return (
            edge["source_type"],
            edge["source_id"],
            edge["type"],
            edge["target_type"],
            edge["target_id"],
            props.get("source_doc_id", ""),
            props.get("document_version", ""),
            *props.get("evidence_span_ids", []),
        )

    def ingest_extraction_result(self, result: ExtractionResult) -> None:
        """Store nodes and relationships from a validated ExtractionResult."""
        is_ntsb = bool(result.investigations)
        for inv in result.investigations:
            self.investigations[inv.ntsb_id] = {
                "ntsb_id": inv.ntsb_id,
                "event_date": str(inv.event_date),
                "location": inv.location,
                "severity": inv.severity.value,
                "probable_cause_text": inv.probable_cause_text or "",
                "report_url": inv.report_url or "",
                "report_status": inv.report_status,
                "far_part": inv.far_part or "",
                "source": inv.source.value,
            }
            for ac in result.aircraft:
                reg = ac.registration or "unregistered"
                ac_key = f"{ac.make.upper()}:{ac.model.upper()}:{reg.upper()}"
                self.aircraft[ac_key] = {
                    "key": ac_key,
                    "make": ac.make,
                    "model": ac.model,
                    "category": ac.category.value,
                    "propulsion_type": ac.propulsion_type.value,
                    "registration": ac.registration or "",
                }
                self._add_edge(
                    "Investigation",
                    inv.ntsb_id,
                    "INVOLVED_AIRCRAFT",
                    "Aircraft",
                    ac_key,
                )

            for fp in result.flight_phases:
                self._add_edge(
                    "Investigation",
                    inv.ntsb_id,
                    "OCCURRED_IN_PHASE",
                    "FlightPhase",
                    fp.adrep_phase.value,
                )
            for occ in result.occurrence_categories:
                self._add_edge(
                    "Investigation",
                    inv.ntsb_id,
                    "CLASSIFIED_AS",
                    "OccurrenceCategory",
                    occ.cictt_code.value,
                )
            for factor in result.hfacs_factors:
                self._add_edge(
                    "Investigation",
                    inv.ntsb_id,
                    "EXHIBITS_FACTOR",
                    "HFACSFactor",
                    factor.code.value,
                )

        for rep in result.incident_reports:
            self.incident_reports[rep.asrs_acn] = {
                "asrs_acn": rep.asrs_acn,
                "date": str(rep.date) if rep.date else None,
                "synopsis": rep.synopsis,
                "narrative": rep.narrative or "",
                "primary_problem": rep.primary_problem or "",
                "reporter_type": rep.reporter_type or "",
                "source": rep.source.value,
            }
            for fp in result.flight_phases:
                self._add_edge(
                    "IncidentReport",
                    rep.asrs_acn,
                    "OCCURRED_IN_PHASE",
                    "FlightPhase",
                    fp.adrep_phase.value,
                )
            for factor in result.hfacs_factors:
                self._add_edge(
                    "IncidentReport",
                    rep.asrs_acn,
                    "EXHIBITS_FACTOR",
                    "HFACSFactor",
                    factor.code.value,
                )

        spans = {span.span_id: span for span in result.evidence_spans}
        for span_id, span in spans.items():
            self.evidence_spans[span_id] = {**span.model_dump(mode="json"), "span_id": span_id}

        claim_ids_by_span: dict[str, str] = {}
        revision_pairs: list[tuple[str, str]] = []
        src_type = "Investigation" if is_ntsb else "IncidentReport"
        for claim in result.claims:
            supports = [span_id for span_id in claim.evidence_span_ids if span_id in spans]
            if not supports:
                continue
            cid = self._stable_id("cl", result.source_id, claim.statement, *supports)
            self.claims[cid] = {
                **claim.model_dump(mode="json"),
                "claim_id": cid,
                "source_doc_id": result.source_id,
            }
            if result.investigations or result.incident_reports:
                self._add_edge(src_type, result.source_id, "HAS_CLAIM", "Claim", cid)
            for span_id in supports:
                self._add_edge("Claim", cid, "SUPPORTED_BY", "EvidenceSpan", span_id)
                claim_ids_by_span[span_id] = cid
            if claim.status == ClaimStatus.ACTIVE:
                revision_pairs.extend(
                    (superseded_id, cid) for superseded_id in claim.supersedes_span_ids
                )
        for span_id, new_claim_id in revision_pairs:
            old_claim_id = claim_ids_by_span.get(span_id)
            if old_claim_id and self.claims[old_claim_id]["status"] == ClaimStatus.SUPERSEDED:
                self._add_edge("Claim", old_claim_id, "SUPERSEDED_BY", "Claim", new_claim_id)

        for triple in result.causal_triples:
            evidence = triple.evidence
            if (
                triple.predicate.upper() in CAUSAL_TYPES
                and triple.reviewed
                and is_ntsb
                and evidence is not None
                and evidence.span_id in spans
                and evidence.document_version
            ):
                self._add_edge(
                    triple.subject_type,
                    triple.subject_id,
                    triple.predicate.upper(),
                    triple.object_type,
                    triple.object_id,
                    {
                        "source_doc_id": result.source_id,
                        "document_version": evidence.document_version,
                        "evidence_span_ids": [evidence.span_id],
                    },
                )

    def add_cross_dataset_links(self, links: list[CrossDatasetLink]) -> None:
        """Record similarity candidates without adding a causal assertion."""
        for link in links:
            for ntsb_id in link.linked_ntsb_ids:
                self._add_edge(
                    "IncidentReport",
                    link.asrs_acn,
                    "RELATED_REPORT",
                    "Investigation",
                    ntsb_id,
                    {"score": link.combined_score, "occurrence_code": link.target_cictt_code},
                )

    def get_stats(self) -> dict[str, Any]:
        """Compute aggregate statistics of the knowledge graph."""
        occ_dist: dict[str, int] = {}
        sev_dist: dict[str, int] = {}
        for inv in self.investigations.values():
            sev = inv["severity"]
            sev_dist[sev] = sev_dist.get(sev, 0) + 1
        for edge in self.edges:
            if edge["type"] == "CLASSIFIED_AS":
                code = edge["target_id"]
                occ_dist[code] = occ_dist.get(code, 0) + 1

        return {
            "total_investigations": len(self.investigations),
            "total_incident_reports": len(self.incident_reports),
            "total_aircraft": len(self.aircraft),
            "total_claims": len(self.claims),
            "total_evidence_spans": len(self.evidence_spans),
            "total_relationships": len(self.edges),
            "occurrence_distribution": occ_dist,
            "severity_distribution": sev_dist,
        }

    def list_investigations(
        self,
        severity: Severity | None = None,
        occurrence: CICTTCode | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """List filtered investigations with their CICTT categories and HFACS factors."""
        items: list[dict[str, Any]] = []
        ordered_ids = sorted(
            self.investigations,
            key=lambda k: (self.investigations[k]["event_date"], k),
            reverse=True,
        )
        for ntsb_id in ordered_ids:
            summary = self.get_investigation(ntsb_id)
            if not summary:
                continue
            if severity and summary["severity"] != severity.value:
                continue
            if occurrence and occurrence.value not in summary["occurrence_categories"]:
                continue
            if start_date and summary["event_date"] < start_date:
                continue
            if end_date and summary["event_date"] > end_date:
                continue
            items.append(summary)
        return items[offset : offset + limit]

    def get_investigation(self, ntsb_id: str) -> dict[str, Any] | None:
        """Retrieve a single Investigation summary with linked occurrences and HFACS."""
        inv = self.investigations.get(ntsb_id)
        if not inv:
            return None
        occs = sorted(
            {
                e["target_id"]
                for e in self.edges
                if e["source_id"] == ntsb_id and e["type"] == "CLASSIFIED_AS"
            }
        )
        hfacs = sorted(
            {
                e["target_id"]
                for e in self.edges
                if e["source_id"] == ntsb_id and e["type"] == "EXHIBITS_FACTOR"
            }
        )
        phases = sorted(
            {
                e["target_id"]
                for e in self.edges
                if e["source_id"] == ntsb_id and e["type"] == "OCCURRED_IN_PHASE"
            }
        )
        context = self.get_causal_context_for_docs([ntsb_id], max_hops=0)
        evidence = context["evidence_spans"]
        claims = context["claims"]
        return {
            **inv,
            "occurrence_categories": occs,
            "hfacs_factors": hfacs,
            "flight_phases": phases,
            "evidence_spans": evidence,
            "claims": claims,
        }

    def get_causal_paths(
        self, occurrence_code: str, max_depth: int = 3, source_id: str | None = None
    ) -> list[dict[str, Any]]:
        """Traverse reviewed causal assertions within the same case and version."""
        if max_depth < 1:
            return []
        by_scope: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for edge in self.edges:
            props = edge["props"]
            doc = props.get("source_doc_id")
            version = props.get("document_version")
            evidence = props.get("evidence_span_ids", [])
            if (
                edge["type"] in CAUSAL_TYPES
                and doc
                and version
                and (source_id is None or source_id == doc)
                and evidence
                and all(
                    (span := self.evidence_spans.get(span_id)) is not None
                    and span["source_doc_id"] == doc
                    and span["document_version"] == version
                    for span_id in evidence
                )
            ):
                by_scope.setdefault((doc, version), []).append(edge)

        paths = []
        for (doc, version), edges in by_scope.items():
            predecessors: dict[str, list[dict[str, Any]]] = {}
            for edge in edges:
                if edge["type"] == "ENABLES":
                    predecessors.setdefault(edge["target_id"], []).append(edge)
            pending = [
                ([edge["source_id"]], edge["props"]["evidence_span_ids"])
                for edge in edges
                if edge["type"] == "CONTRIBUTED_TO" and edge["target_id"] == occurrence_code
            ]
            while pending:
                chain, evidence = pending.pop()
                paths.append(
                    {
                        "source_id": doc,
                        "document_version": version,
                        "target_code": occurrence_code,
                        "target_description": CICTT_LABELS.get(occurrence_code, occurrence_code),
                        "hfacs_chain": [self.hfacs_factors[code] for code in chain],
                        "evidence_span_ids": list(dict.fromkeys(evidence)),
                    }
                )
                if len(chain) < max_depth:
                    for edge in predecessors.get(chain[0], []):
                        if edge["source_id"] not in chain:
                            pending.append(
                                (
                                    [edge["source_id"], *chain],
                                    [*edge["props"]["evidence_span_ids"], *evidence],
                                )
                            )
        return sort_paths(paths)

    def get_subgraph(self, center_id: str | None = None, limit: int = 80) -> dict[str, Any]:
        """Export graph data with causal assertions scoped to a selected case."""
        nodes: dict[str, dict[str, Any]] = {}
        if center_id in self.investigations:
            assert center_id is not None
            self._ensure_visual_node(nodes, "Investigation", center_id)
            edges = [
                edge
                for edge in self.edges
                if edge["source_id"] == center_id
                or edge["props"].get("source_doc_id") == center_id
                or (edge["type"] == "RELATED_REPORT" and edge["target_id"] == center_id)
            ]
        elif center_id in self.incident_reports:
            assert center_id is not None
            self._ensure_visual_node(nodes, "IncidentReport", center_id)
            edges = [edge for edge in self.edges if edge["source_id"] == center_id]
        elif center_id in self.occurrences:
            assert center_id is not None
            self._ensure_visual_node(nodes, "OccurrenceCategory", center_id)
            edges = [
                edge
                for edge in self.edges
                if edge["target_id"] == center_id and edge["type"] == "CLASSIFIED_AS"
            ]
        elif center_id is None:
            edges = [
                edge for edge in self.edges if edge["type"] in {"CLASSIFIED_AS", "RELATED_REPORT"}
            ]
        else:
            edges = []
        edges = sorted(edges, key=self._edge_key)[:limit]
        for edge in edges:
            self._ensure_visual_node(nodes, edge["source_type"], edge["source_id"])
            self._ensure_visual_node(nodes, edge["target_type"], edge["target_id"])
        return {
            "nodes": list(nodes.values()),
            "edges": [
                {
                    "id": self._stable_id("edge", *self._edge_key(edge)),
                    "source": edge["source_id"],
                    "target": edge["target_id"],
                    "type": edge["type"],
                    "props": edge["props"],
                }
                for edge in edges
            ],
        }

    def _ensure_visual_node(self, nodes: dict[str, dict[str, Any]], ntype: str, nid: str) -> None:
        if nid in nodes:
            return
        data: dict[str, Any] = {}
        label = nid
        if ntype == "Investigation":
            data = self.investigations.get(nid, {})
        elif ntype == "IncidentReport":
            data = self.incident_reports.get(nid, {})
            label = f"ASRS {nid}"
        elif ntype == "OccurrenceCategory":
            data = self.occurrences.get(nid, {})
            label = f"{nid}"
        elif ntype == "HFACSFactor":
            data = self.hfacs_factors.get(nid, {})
            label = f"L{data.get('level', '?')} {nid}: {data.get('label', '')}"
        elif ntype == "FlightPhase":
            data = self.flight_phases.get(nid, {})
        elif ntype == "Aircraft":
            data = self.aircraft.get(nid, {})
        elif ntype == "Claim":
            data = self.claims.get(nid, {})
            label = data.get("statement", nid)[:45]
        elif ntype == "EvidenceSpan":
            data = self.evidence_spans.get(nid, {})
            label = data.get("verbatim_quote", nid)[:45]

        nodes[nid] = {"id": nid, "label": label, "type": ntype, "data": data}

    def get_searchable_documents(self) -> list[dict[str, Any]]:
        """Return all indexed evidence & narrative documents for hybrid search."""
        docs: list[dict[str, Any]] = []
        for ntsb_id, inv in self.investigations.items():
            text = f"{ntsb_id} {inv['location']} {inv['probable_cause_text']}".strip()
            spans = [ev for ev in self.evidence_spans.values() if ev["source_doc_id"] == ntsb_id]
            docs.append(
                {
                    "doc_id": ntsb_id,
                    "source_type": "ntsb",
                    "text": text + " " + " ".join(s["verbatim_quote"] for s in spans),
                    "metadata": inv,
                    "evidence_spans": spans,
                }
            )
        for acn, rep in self.incident_reports.items():
            text = f"ASRS {acn} {rep['synopsis']} {rep['narrative']}".strip()
            spans = [ev for ev in self.evidence_spans.values() if ev["source_doc_id"] == acn]
            docs.append(
                {
                    "doc_id": acn,
                    "source_type": "asrs",
                    "text": text,
                    "metadata": rep,
                    "evidence_spans": spans,
                }
            )
        return sorted(docs, key=lambda doc: doc["doc_id"])

    def get_causal_context_for_docs(self, doc_ids: list[str], max_hops: int = 3) -> dict[str, Any]:
        doc_set = set(doc_ids)
        classified = {
            (edge["source_id"], edge["target_id"])
            for edge in self.edges
            if edge["type"] == "CLASSIFIED_AS" and edge["source_id"] in doc_set
        }
        claims = [claim for claim in self.claims.values() if claim["source_doc_id"] in doc_set]
        evidence = [
            span for span in self.evidence_spans.values() if span["source_doc_id"] in doc_set
        ]
        pairs = [
            {
                "superseded_claim": self.claims[edge["source_id"]],
                "active_claim": self.claims[edge["target_id"]],
            }
            for edge in self.edges
            if edge["type"] == "SUPERSEDED_BY"
            and self.claims[edge["source_id"]]["source_doc_id"] in doc_set
        ]
        related = [
            edge
            for edge in self.edges
            if edge["type"] == "RELATED_REPORT" and edge["target_id"] in doc_set
        ]
        return {
            "occurrences": sorted({code for _, code in classified}),
            "causal_paths": sort_paths(
                [
                    path
                    for doc, code in sorted(classified)
                    for path in self.get_causal_paths(code, max_hops, source_id=doc)
                ]
            ),
            "claims": sorted(claims, key=lambda claim: claim["claim_id"]),
            "superseded_revisions": sorted(
                pairs, key=lambda pair: pair["active_claim"]["claim_id"]
            ),
            "evidence_spans": sorted(evidence, key=lambda span: span["span_id"]),
            "related_reports": sorted(
                related, key=lambda e: (-e["props"]["score"], e["source_id"])
            ),
        }

    def snapshot(self) -> dict[str, Any]:
        return {
            "schema_version": SNAPSHOT_VERSION,
            "investigations": self.investigations,
            "incident_reports": self.incident_reports,
            "aircraft": self.aircraft,
            "claims": self.claims,
            "evidence_spans": self.evidence_spans,
            "edges": self.edges,
        }

    def save(self, path: Path | None = None) -> Path:
        target = path or self.persist_path or graph_path()
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, delete=False
        ) as output:
            staged = Path(output.name)
            try:
                json.dump(self.snapshot(), output, ensure_ascii=False, sort_keys=True)
                output.close()
                os.replace(staged, target)
            finally:
                staged.unlink(missing_ok=True)
        self.persist_path = target
        return target

    def load_snapshot(self, data: dict[str, Any]) -> None:
        if data.get("schema_version") != SNAPSHOT_VERSION:
            raise ValueError("Graph snapshot uses an outdated schema. Rebuild the graph.")
        self.investigations = data["investigations"]
        self.incident_reports = data["incident_reports"]
        self.aircraft = data["aircraft"]
        self.claims = data["claims"]
        self.evidence_spans = data["evidence_spans"]
        self.edges = data["edges"]
        self._edge_keys = {self._edge_key(edge) for edge in self.edges}

    def load(self, path: Path) -> None:
        self.load_snapshot(json.loads(path.read_text(encoding="utf-8")))


def sort_paths(paths: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(
        paths,
        key=lambda p: (
            -len(p["hfacs_chain"]),
            p["source_id"],
            p["target_code"],
            [node["code"] for node in p["hfacs_chain"]],
            p["evidence_span_ids"],
        ),
    )


def graph_path() -> Path:
    return get_settings().ingestion.processed_data_dir / "knowledge_graph.json"


NODE_TYPES = {
    "Investigation": "investigations",
    "IncidentReport": "incident_reports",
    "Aircraft": "aircraft",
    "Claim": "claims",
    "EvidenceSpan": "evidence_spans",
    "OccurrenceCategory": "occurrences",
    "HFACSFactor": "hfacs_factors",
    "FlightPhase": "flight_phases",
}
EDGE_TYPES = frozenset(
    {
        "INVOLVED_AIRCRAFT",
        "OCCURRED_IN_PHASE",
        "CLASSIFIED_AS",
        "EXHIBITS_FACTOR",
        "HAS_CLAIM",
        "SUPPORTED_BY",
        "SUPERSEDED_BY",
        "RELATED_REPORT",
        *CAUSAL_TYPES,
    }
)


class Neo4jGraphStore:
    """Persist the validated graph as typed Neo4j nodes and relationships."""

    def __init__(self, client: GraphClient | None = None) -> None:
        self.client = client or GraphClient()

    def initialize(self) -> None:
        self.client.run_write(
            "CREATE CONSTRAINT aerograph_corpus_key IF NOT EXISTS "
            "FOR (c:AeroGraphCorpus) REQUIRE c.key IS UNIQUE"
        )
        self.client.run_write(
            "CREATE CONSTRAINT aerograph_node_identifier IF NOT EXISTS "
            "FOR (n:AeroGraphNode) REQUIRE (n.kind, n.identifier) IS UNIQUE"
        )

    def replace(self, store: LocalGraphStore) -> None:
        from neo4j import ManagedTransaction

        def write(tx: ManagedTransaction) -> None:
            # Acquire a common write lock so concurrent initializers cannot interleave.
            tx.run(
                "MERGE (c:AeroGraphCorpus {key: 'portfolio'}) SET c.schema_version = $version",
                version=SNAPSHOT_VERSION,
            ).consume()
            tx.run("MATCH (n:AeroGraphNode) DETACH DELETE n").consume()
            for kind, attr in NODE_TYPES.items():
                records = getattr(store, attr)
                tx.run(
                    f"UNWIND $rows AS row CREATE (n:AeroGraphNode:{kind}) "
                    "SET n = row.props, n.kind = $kind, n.identifier = row.id",
                    rows=[{"id": key, "props": value} for key, value in records.items()],
                    kind=kind,
                ).consume()
            for edge_type in sorted({edge["type"] for edge in store.edges}):
                if edge_type not in EDGE_TYPES:
                    raise ValueError(f"Unsupported graph relationship {edge_type}")
                tx.run(
                    "UNWIND $edges AS row "
                    "MATCH (a:AeroGraphNode {kind: row.source_type, identifier: row.source_id}) "
                    "MATCH (b:AeroGraphNode {kind: row.target_type, identifier: row.target_id}) "
                    f"CREATE (a)-[r:{edge_type}]->(b) SET r = row.props",
                    edges=[e for e in store.edges if e["type"] == edge_type],
                ).consume()

        self.initialize()
        with self.client.session() as session:
            session.execute_write(write)

    def is_ready(self) -> bool:
        return bool(
            self.client.run_query(
                "MATCH (c:AeroGraphCorpus {key: 'portfolio', schema_version: $version}) "
                "RETURN c.key",
                {"version": SNAPSHOT_VERSION},
            )
        )

    def _projection(self) -> LocalGraphStore:
        """Read the current corpus and reuse the local store's presentation contract."""
        rows = self.client.run_query(
            """
            MATCH (c:AeroGraphCorpus {key: 'portfolio', schema_version: $version})
            RETURN collect {
                MATCH (n:AeroGraphNode)
                RETURN properties(n) AS node
                ORDER BY n.kind, n.identifier
            } AS nodes,
            collect {
                MATCH (a:AeroGraphNode)-[r]->(b:AeroGraphNode)
                RETURN {source_type: a.kind, source_id: a.identifier, type: type(r),
                        target_type: b.kind, target_id: b.identifier, props: properties(r)} AS edge
            } AS edges
            """,
            {"version": SNAPSHOT_VERSION},
        )
        view = LocalGraphStore()
        if not rows:
            return view
        for item in rows[0]["nodes"]:
            item = dict(item)
            kind, key = item.pop("kind"), item.pop("identifier")
            # Neo4j removes null properties. Restore nullable wire fields for parity.
            if kind == "EvidenceSpan":
                for field in (
                    "section",
                    "page",
                    "char_start",
                    "char_end",
                    "source_url",
                    "document_version",
                ):
                    item.setdefault(field, None)
            elif kind == "Claim":
                for field in ("valid_from", "valid_to", "confidence", "source_investigation_id"):
                    item.setdefault(field, None)
            elif kind == "IncidentReport":
                item.setdefault("date", None)
            getattr(view, NODE_TYPES[kind])[key] = item
        view.edges = sorted(rows[0]["edges"], key=view._edge_key)
        return view

    def get_stats(self) -> dict[str, Any]:
        return self._projection().get_stats()

    def list_investigations(
        self,
        severity: Severity | None = None,
        occurrence: CICTTCode | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        return self._projection().list_investigations(
            severity, occurrence, start_date, end_date, limit, offset
        )

    def get_investigation(self, ntsb_id: str) -> dict[str, Any] | None:
        return self._projection().get_investigation(ntsb_id)

    def get_subgraph(self, center_id: str | None = None, limit: int = 80) -> dict[str, Any]:
        return self._projection().get_subgraph(center_id, limit)

    def get_searchable_documents(self) -> list[dict[str, Any]]:
        return self._projection().get_searchable_documents()

    def get_causal_paths(
        self, occurrence_code: str, max_depth: int = 3, source_id: str | None = None
    ) -> list[dict[str, Any]]:
        if max_depth < 1:
            return []
        hops = min(max_depth, 4) - 1
        paths = self.client.run_query(
            f"""
            MATCH p = (:AeroGraphNode:HFACSFactor)-[:ENABLES*0..{hops}]->
                (:AeroGraphNode:HFACSFactor)-[last:CONTRIBUTED_TO]->
                (o:AeroGraphNode:OccurrenceCategory {{cictt_code: $code}})
            WHERE last.source_doc_id IS NOT NULL AND last.document_version IS NOT NULL
              AND ($source_id IS NULL OR last.source_doc_id = $source_id)
              AND all(r IN relationships(p) WHERE
                r.source_doc_id = last.source_doc_id AND r.document_version = last.document_version
                AND size(r.evidence_span_ids) > 0
                AND all(span_id IN r.evidence_span_ids WHERE EXISTS {{
                    MATCH (e:AeroGraphNode:EvidenceSpan {{span_id: span_id}})
                    WHERE e.source_doc_id = last.source_doc_id
                      AND e.document_version = last.document_version
                }})
              )
            RETURN last.source_doc_id AS source_id, last.document_version AS document_version,
                   o.cictt_code AS target_code, o.description AS target_description,
                   [n IN nodes(p)[0..-1] | {{code: n.code, level: n.level, label: n.label}}]
                   AS hfacs_chain,
                   reduce(ids = [], r IN relationships(p) | ids + r.evidence_span_ids)
                   AS evidence_span_ids
            """,
            {"code": occurrence_code, "source_id": source_id},
        )
        for path in paths:
            path["evidence_span_ids"] = list(dict.fromkeys(path["evidence_span_ids"]))
        return sort_paths(paths)

    def get_causal_context_for_docs(self, doc_ids: list[str], max_hops: int = 3) -> dict[str, Any]:
        view = self._projection()
        context = view.get_causal_context_for_docs(doc_ids, max_hops=0)
        occurrences = {
            (edge["source_id"], edge["target_id"])
            for edge in view.edges
            if edge["type"] == "CLASSIFIED_AS" and edge["source_id"] in doc_ids
        }
        available = {span["span_id"] for span in context["evidence_spans"]}
        context["causal_paths"] = sort_paths(
            [
                path
                for doc, code in sorted(occurrences)
                for path in self.get_causal_paths(code, max_hops, source_id=doc)
                if set(path["evidence_span_ids"]) <= available
            ]
        )
        return context


def build_graph(
    store: GraphStore,
    source: str = "all",
    start_year: int = 2010,
    end_year: int = 2025,
    persist_path: Path | None = None,
) -> tuple[GraphStore, dict[str, Any]]:
    """Validate and publish the selected corpus, keeping the previous snapshot on errors."""
    from aerograph.graph.linker import CrossDatasetLinker
    from aerograph.ingestion.corpus import release_extractions
    from aerograph.ontology.validator import OntologyManager

    if source not in {"all", "ntsb", "asrs"} or start_year > end_year:
        raise ValueError("Choose a valid source and an ordered year range.")
    sources = ["ntsb", "asrs"] if source == "all" else [source]
    validator = OntologyManager()
    snapshot = LocalGraphStore()
    records: dict[str, list[ExtractionResult]] = {"ntsb": [], "asrs": []}
    for result in release_extractions(sources, start_year, end_year):
        report = validator.validate_extraction_result(result)
        if not report.validation_result.is_valid or report.rejected_count:
            raise ValueError(f"Source validation failed for {result.source_id}: {report}")
        snapshot.ingest_extraction_result(report.validated_result)
        records[result.source_type.value].append(report.validated_result)

    links = CrossDatasetLinker(min_score=0.035).link(records["asrs"], records["ntsb"])
    snapshot.add_cross_dataset_links(links)
    stats = snapshot.get_stats()
    stats["related_report_links"] = sum(edge["type"] == "RELATED_REPORT" for edge in snapshot.edges)
    stats["rejected_items"] = 0
    if isinstance(store, Neo4jGraphStore):
        store.replace(snapshot)
        return store, stats
    local_path = store.persist_path if isinstance(store, LocalGraphStore) else None
    snapshot.save(persist_path or local_path or graph_path())
    return snapshot, stats


def build_and_populate_local_graph(
    persist_path: Path | None = None,
) -> tuple[LocalGraphStore, dict[str, Any]]:
    store, stats = build_graph(LocalGraphStore(), persist_path=persist_path)
    assert isinstance(store, LocalGraphStore)
    return store, stats


def get_graph_store(prefer_neo4j: bool = True, load_local: bool = True) -> GraphStore:
    settings = get_settings()
    if prefer_neo4j and settings.graph_backend != "local":
        client = GraphClient()
        if client.verify_connectivity():
            return Neo4jGraphStore(client)
        client.close()
        if settings.graph_backend == "neo4j":
            raise RuntimeError("The configured Neo4j backend is unavailable.")
    if not load_local:
        return LocalGraphStore()
    path = graph_path()
    if path.exists():
        try:
            return LocalGraphStore(persist_path=path)
        except ValueError as exc:
            logger.warning(f"Ignoring outdated local graph: {exc}")
    store, _ = build_and_populate_local_graph(path)
    return store
