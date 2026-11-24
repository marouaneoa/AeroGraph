"""Unified GraphStore backend supporting Neo4j and local JSON/in-memory graph storage.

Allows the full AeroGraph pipeline (ingestion, SHACL validation, cross-dataset linking,
Hybrid Graph-RAG, FastAPI endpoints, Explorer UI, and evaluation benchmarks) to work
seamlessly both against a live Neo4j instance (`docker compose up`) and locally.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Protocol

from aerograph.config import PROJECT_ROOT, get_settings
from aerograph.graph.client import GraphClient, GraphIngestor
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

DEFAULT_GRAPH_PATH = PROJECT_ROOT / "data" / "processed" / "knowledge_graph.json"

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

    def ingest_extraction_result(self, result: ExtractionResult) -> None: ...
    def add_cross_dataset_links(self, links: list[CrossDatasetLink]) -> None: ...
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
        self, occurrence_code: str, max_depth: int = 3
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
        self._edge_keys: set[tuple[str, str, str, str, str]] = set()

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
        key = (source_type, source_id, rel_type, target_type, target_id)
        if key in self._edge_keys:
            if props:
                for edge in self.edges:
                    if (
                        edge["source_type"],
                        edge["source_id"],
                        edge["type"],
                        edge["target_type"],
                        edge["target_id"],
                    ) == key:
                        edge["props"].update(props)
                        break
            return
        self._edge_keys.add(key)
        self.edges.append(
            {
                "source_type": source_type,
                "source_id": source_id,
                "type": rel_type,
                "target_type": target_type,
                "target_id": target_id,
                "props": props or {},
            }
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

        span_ids: list[str] = []
        for span in result.evidence_spans:
            sid = self._stable_id("ev", span.source_doc_id, span.verbatim_quote)
            self.evidence_spans[sid] = {
                "span_id": sid,
                "source_doc_id": span.source_doc_id,
                "section": span.section or "",
                "verbatim_quote": span.verbatim_quote,
                "char_start": span.char_start,
                "char_end": span.char_end,
                "source": span.source.value,
            }
            span_ids.append(sid)

        active_cids: list[str] = []
        superseded_cids: list[str] = []
        src_type = "Investigation" if is_ntsb else "IncidentReport"
        for idx, claim in enumerate(result.claims):
            cid = self._stable_id("cl", result.source_id, claim.statement)
            self.claims[cid] = {
                "claim_id": cid,
                "statement": claim.statement,
                "status": claim.status.value,
                "confidence": claim.confidence,
                "valid_from": str(claim.valid_from) if claim.valid_from else None,
                "valid_to": str(claim.valid_to) if claim.valid_to else None,
                "source_doc_id": result.source_id,
            }
            if result.investigations or result.incident_reports:
                self._add_edge(src_type, result.source_id, "HAS_CLAIM", "Claim", cid)
            if span_ids:
                sid = span_ids[min(idx, len(span_ids) - 1)]
                self._add_edge("Claim", cid, "SUPPORTED_BY", "EvidenceSpan", sid)
            if claim.status == ClaimStatus.SUPERSEDED:
                superseded_cids.append(cid)
            elif claim.status == ClaimStatus.ACTIVE:
                active_cids.append(cid)

        if superseded_cids and active_cids:
            for old_cid in superseded_cids:
                self._add_edge("Claim", old_cid, "SUPERSEDED_BY", "Claim", active_cids[0])

        for triple in result.causal_triples:
            pred = triple.predicate.upper()
            if pred == "ENABLES":
                self._add_edge(
                    "HFACSFactor",
                    triple.subject_id,
                    "ENABLES",
                    "HFACSFactor",
                    triple.object_id,
                    {"confidence": triple.confidence, "source_doc_id": result.source_id},
                )
            elif pred == "CONTRIBUTED_TO":
                self._add_edge(
                    "HFACSFactor",
                    triple.subject_id,
                    "CONTRIBUTED_TO",
                    "OccurrenceCategory",
                    triple.object_id,
                    {"confidence": triple.confidence, "source_doc_id": result.source_id},
                )
            elif pred == "PRECURSOR_FOR":
                self._add_edge(
                    "IncidentReport",
                    triple.subject_id,
                    "PRECURSOR_FOR",
                    "OccurrenceCategory",
                    triple.object_id,
                    {"score": triple.confidence},
                )

    def add_cross_dataset_links(self, links: list[CrossDatasetLink]) -> None:
        """Persist cross-dataset PRECURSOR_FOR links in the local graph."""
        for lnk in links:
            self._add_edge(
                "IncidentReport",
                lnk.asrs_acn,
                "PRECURSOR_FOR",
                "OccurrenceCategory",
                lnk.target_cictt_code,
                {
                    "score": lnk.combined_score,
                    "shared_hfacs": lnk.shared_hfacs,
                    "shared_phases": lnk.shared_phases,
                    "linked_ntsb_ids": lnk.linked_ntsb_ids,
                    "explanation": lnk.explanation,
                },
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
            key=lambda k: self.investigations[k]["event_date"],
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
        evidence = [ev for ev in self.evidence_spans.values() if ev["source_doc_id"] == ntsb_id]
        claims = [c for c in self.claims.values() if c.get("source_doc_id") == ntsb_id]
        return {
            **inv,
            "occurrence_categories": occs,
            "hfacs_factors": hfacs,
            "flight_phases": phases,
            "evidence_spans": evidence,
            "claims": claims,
        }

    def get_causal_paths(self, occurrence_code: str, max_depth: int = 3) -> list[dict[str, Any]]:
        """Traverse multi-hop HFACS ENABLES -> CONTRIBUTED_TO -> OccurrenceCategory paths."""
        # Direct contributors to target occurrence category
        direct_hfacs = {
            e["source_id"]
            for e in self.edges
            if e["type"] == "CONTRIBUTED_TO" and e["target_id"] == occurrence_code
        }

        enables_reverse: dict[str, list[str]] = {}
        for e in self.edges:
            if e["type"] == "ENABLES":
                enables_reverse.setdefault(e["target_id"], []).append(e["source_id"])

        paths: list[dict[str, Any]] = []
        seen_chains: set[tuple[str, ...]] = set()

        def dfs(curr: str, chain: list[str], depth: int) -> None:
            parents = enables_reverse.get(curr, [])
            if not parents or depth >= max_depth:
                full = tuple(chain)
                if full not in seen_chains:
                    seen_chains.add(full)
                    paths.append(self._format_causal_path(list(full), occurrence_code))
                return
            for parent in sorted(set(parents)):
                if parent not in chain:
                    dfs(parent, [parent, *chain], depth + 1)

        for leaf in sorted(direct_hfacs):
            dfs(leaf, [leaf], 1)

        # Sort longer multi-tier chains first
        paths.sort(key=lambda p: len(p["hfacs_chain"]), reverse=True)
        return paths

    def _format_causal_path(self, hfacs_codes: list[str], occurrence_code: str) -> dict[str, Any]:
        """Format a causal chain with human-readable labels, investigations, and precursors."""
        chain_nodes = [
            self.hfacs_factors.get(code, {"code": code, "level": 1, "label": code})
            for code in hfacs_codes
        ]
        supporting_ntsb = sorted(
            {
                e["source_id"]
                for e in self.edges
                if e["type"] == "CLASSIFIED_AS" and e["target_id"] == occurrence_code
            }
        )
        precursor_asrs = sorted(
            {
                e["source_id"]
                for e in self.edges
                if e["type"] == "PRECURSOR_FOR" and e["target_id"] == occurrence_code
            }
        )
        return {
            "target_code": occurrence_code,
            "target_description": CICTT_LABELS.get(occurrence_code, occurrence_code),
            "hfacs_chain": chain_nodes,
            "supporting_investigations": supporting_ntsb[:10],
            "precursor_incidents": precursor_asrs[:10],
        }

    def get_subgraph(self, center_id: str | None = None, limit: int = 80) -> dict[str, Any]:
        """Export nodes and edges formatted for visual graph explorers (Cytoscape.js)."""
        nodes: dict[str, dict[str, Any]] = {}
        edges_out: list[dict[str, Any]] = []

        if center_id and center_id in self.investigations:
            inv = self.investigations[center_id]
            nodes[center_id] = {
                "id": center_id,
                "label": center_id,
                "type": "Investigation",
                "data": inv,
            }
            relevant_edges = [e for e in self.edges if e["source_id"] == center_id]
            occ_codes = {e["target_id"] for e in relevant_edges if e["type"] == "CLASSIFIED_AS"}
            hfacs_codes = {e["target_id"] for e in relevant_edges if e["type"] == "EXHIBITS_FACTOR"}
            for e in self.edges:
                is_enables = e["type"] == "ENABLES" and (
                    e["source_id"] in hfacs_codes or e["target_id"] in hfacs_codes
                )
                is_contrib = (
                    e["type"] == "CONTRIBUTED_TO"
                    and e["target_id"] in occ_codes
                    and e["source_id"] in hfacs_codes
                )
                is_precursor = e["type"] == "PRECURSOR_FOR" and e["target_id"] in occ_codes
                if e["source_id"] == center_id or is_enables or is_contrib or is_precursor:
                    edges_out.append(e)
        elif center_id and center_id in self.occurrences:
            occ = self.occurrences[center_id]
            nodes[center_id] = {
                "id": center_id,
                "label": f"{center_id}: {occ.get('description', '')}",
                "type": "OccurrenceCategory",
                "data": occ,
            }
            edges_out = [
                e for e in self.edges if e["target_id"] == center_id or e["type"] == "ENABLES"
            ]
        else:
            # Default: major Part 121/135 subgraph
            edges_out = [
                e
                for e in self.edges
                if e["type"] in ("CLASSIFIED_AS", "ENABLES", "CONTRIBUTED_TO", "PRECURSOR_FOR")
            ]

        edges_out = edges_out[:limit]
        for e in edges_out:
            self._ensure_visual_node(nodes, e["source_type"], e["source_id"])
            self._ensure_visual_node(nodes, e["target_type"], e["target_id"])

        return {
            "nodes": list(nodes.values()),
            "edges": [
                {
                    "id": f"{e['source_id']}_{e['type']}_{e['target_id']}",
                    "source": e["source_id"],
                    "target": e["target_id"],
                    "type": e["type"],
                    "props": e.get("props", {}),
                }
                for e in edges_out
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
        return docs

    def get_causal_context_for_docs(self, doc_ids: list[str], max_hops: int = 3) -> dict[str, Any]:
        """Collect 2-to-3-hop causal paths, active/superseded claims, and evidence spans."""
        occurrences: set[str] = set()
        hfacs_factors: set[str] = set()
        claims: list[dict[str, Any]] = []
        evidence_spans: list[dict[str, Any]] = []
        precursor_links: list[dict[str, Any]] = []
        superseded_pairs: list[dict[str, Any]] = []

        doc_set = set(doc_ids)
        for e in self.edges:
            if e["source_id"] in doc_set:
                if e["type"] in ("CLASSIFIED_AS", "PRECURSOR_FOR"):
                    occurrences.add(e["target_id"])
                if e["type"] == "EXHIBITS_FACTOR":
                    hfacs_factors.add(e["target_id"])
                if e["type"] == "PRECURSOR_FOR":
                    precursor_links.append(e)

        for claim in self.claims.values():
            if claim.get("source_doc_id") in doc_set:
                claims.append(claim)
                if claim.get("status") == ClaimStatus.SUPERSEDED.value:
                    for e in self.edges:
                        if e["type"] == "SUPERSEDED_BY" and e["source_id"] == claim["claim_id"]:
                            superseded_pairs.append(
                                {
                                    "superseded_claim": claim["statement"],
                                    "active_claim": self.claims.get(e["target_id"], {}).get(
                                        "statement", ""
                                    ),
                                }
                            )

        for ev in self.evidence_spans.values():
            if ev["source_doc_id"] in doc_set:
                evidence_spans.append(ev)

        causal_paths: list[dict[str, Any]] = []
        for occ in sorted(occurrences):
            causal_paths.extend(self.get_causal_paths(occ, max_depth=max_hops))

        # Include precursor ASRS reports linked to matched occurrence categories
        for e in self.edges:
            if e["type"] == "PRECURSOR_FOR" and e["target_id"] in occurrences:
                precursor_links.append(e)

        return {
            "occurrences": sorted(occurrences),
            "hfacs_factors": [
                self.hfacs_factors[h] for h in sorted(hfacs_factors) if h in self.hfacs_factors
            ],
            "causal_paths": causal_paths,
            "claims": claims,
            "superseded_revisions": superseded_pairs,
            "evidence_spans": evidence_spans,
            "precursor_links": precursor_links[:10],
        }

    def save(self, path: Path | None = None) -> Path:
        """Persist local knowledge graph state to JSON."""
        target = path or self.persist_path or DEFAULT_GRAPH_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "investigations": self.investigations,
            "incident_reports": self.incident_reports,
            "aircraft": self.aircraft,
            "claims": self.claims,
            "evidence_spans": self.evidence_spans,
            "edges": self.edges,
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        logger.info(f"Persisted knowledge graph to {target}")
        return target

    def load(self, path: Path) -> None:
        """Load persisted local knowledge graph from JSON."""
        data = json.loads(path.read_text(encoding="utf-8"))
        self.investigations = data.get("investigations", {})
        self.incident_reports = data.get("incident_reports", {})
        self.aircraft = data.get("aircraft", {})
        self.claims = data.get("claims", {})
        self.evidence_spans = data.get("evidence_spans", {})
        self.edges = data.get("edges", [])
        self._edge_keys = {
            (
                e["source_type"],
                e["source_id"],
                e["type"],
                e["target_type"],
                e["target_id"],
            )
            for e in self.edges
        }
        logger.info(
            f"Loaded local knowledge graph from {path}: "
            f"{len(self.investigations)} investigations, "
            f"{len(self.incident_reports)} incident reports, "
            f"{len(self.edges)} edges"
        )


class Neo4jGraphStore:
    """Neo4j-backed Knowledge Graph store implementing GraphStore."""

    def __init__(self, client: GraphClient | None = None) -> None:
        self.client = client or GraphClient()
        self.ingestor = GraphIngestor(self.client)

    def initialize(self) -> None:
        """Create constraints, vector index, and seed taxonomy reference nodes."""
        self.client.setup_constraints()
        self.client.setup_vector_index()
        self.client.seed_taxonomy_nodes()

    def ingest_extraction_result(self, result: ExtractionResult) -> None:
        self.ingestor.ingest_extraction_result(result)

    def add_cross_dataset_links(self, links: list[CrossDatasetLink]) -> None:
        for lnk in links:
            self.ingestor.link_precursor(
                asrs_acn=lnk.asrs_acn,
                cictt_code=lnk.target_cictt_code,
                score=lnk.combined_score,
                explanation=lnk.explanation,
            )

    def get_stats(self) -> dict[str, Any]:
        counts = self.client.run_query(
            """
            RETURN
                count { (:Investigation) } AS total_investigations,
                count { (:IncidentReport) } AS total_incident_reports,
                count { (:Aircraft) } AS total_aircraft,
                count { (:Claim) } AS total_claims,
                count { (:EvidenceSpan) } AS total_evidence_spans,
                count { ()-[r]->() } AS total_relationships
            """
        )
        row = counts[0] if counts else {}
        occ_rows = self.client.run_query(
            "MATCH (:Investigation)-[:CLASSIFIED_AS]->(o:OccurrenceCategory) "
            "RETURN o.cictt_code AS code, count(*) AS cnt"
        )
        sev_rows = self.client.run_query(
            "MATCH (i:Investigation) RETURN i.severity AS sev, count(*) AS cnt"
        )
        return {
            "total_investigations": row.get("total_investigations", 0),
            "total_incident_reports": row.get("total_incident_reports", 0),
            "total_aircraft": row.get("total_aircraft", 0),
            "total_claims": row.get("total_claims", 0),
            "total_evidence_spans": row.get("total_evidence_spans", 0),
            "total_relationships": row.get("total_relationships", 0),
            "occurrence_distribution": {r["code"]: r["cnt"] for r in occ_rows},
            "severity_distribution": {r["sev"]: r["cnt"] for r in sev_rows},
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
        where_clauses: list[str] = []
        params: dict[str, Any] = {"limit": limit, "offset": offset}
        if severity:
            where_clauses.append("i.severity = $severity")
            params["severity"] = severity.value
        if start_date:
            where_clauses.append("toString(i.event_date) >= $start_date")
            params["start_date"] = start_date
        if end_date:
            where_clauses.append("toString(i.event_date) <= $end_date")
            params["end_date"] = end_date
        if occurrence:
            where_clauses.append(
                "EXISTS { MATCH (i)-[:CLASSIFIED_AS]->(:OccurrenceCategory {cictt_code: $occ}) }"
            )
            params["occ"] = occurrence.value

        where_sql = f"WHERE {' AND '.join(where_clauses)}" if where_clauses else ""
        rows = self.client.run_query(
            f"""
            MATCH (i:Investigation)
            {where_sql}
            OPTIONAL MATCH (i)-[:CLASSIFIED_AS]->(o:OccurrenceCategory)
            OPTIONAL MATCH (i)-[:EXHIBITS_FACTOR]->(h:HFACSFactor)
            RETURN i.ntsb_id AS ntsb_id,
                   toString(i.event_date) AS event_date,
                   i.location AS location,
                   i.severity AS severity,
                   i.probable_cause_text AS probable_cause_text,
                   collect(DISTINCT o.cictt_code) AS occurrence_categories,
                   collect(DISTINCT h.code) AS hfacs_factors
            ORDER BY i.event_date DESC
            SKIP $offset LIMIT $limit
            """,
            params,
        )
        return rows

    def get_investigation(self, ntsb_id: str) -> dict[str, Any] | None:
        rows = self.client.run_query(
            """
            MATCH (i:Investigation {ntsb_id: $ntsb_id})
            OPTIONAL MATCH (i)-[:CLASSIFIED_AS]->(o:OccurrenceCategory)
            OPTIONAL MATCH (i)-[:EXHIBITS_FACTOR]->(h:HFACSFactor)
            OPTIONAL MATCH (i)-[:OCCURRED_IN_PHASE]->(fp:FlightPhase)
            OPTIONAL MATCH (i)-[:HAS_CLAIM]->(c:Claim)-[:SUPPORTED_BY]->(e:EvidenceSpan)
            RETURN i.ntsb_id AS ntsb_id,
                   toString(i.event_date) AS event_date,
                   i.location AS location,
                   i.severity AS severity,
                   i.probable_cause_text AS probable_cause_text,
                   i.report_url AS report_url,
                   i.report_status AS report_status,
                   i.far_part AS far_part,
                   collect(DISTINCT o.cictt_code) AS occurrence_categories,
                   collect(DISTINCT h.code) AS hfacs_factors,
                   collect(DISTINCT fp.adrep_phase) AS flight_phases,
                   collect(DISTINCT {
                       source_doc_id: e.source_doc_id,
                       section: e.section,
                       verbatim_quote: e.verbatim_quote
                   }) AS evidence_spans
            """,
            {"ntsb_id": ntsb_id},
        )
        return rows[0] if rows else None

    def get_causal_paths(self, occurrence_code: str, max_depth: int = 3) -> list[dict[str, Any]]:
        rows = self.client.run_query(
            f"""
            MATCH path = (h1:HFACSFactor)-[:ENABLES*0..{max_depth - 1}]->(h2:HFACSFactor)
                         -[:CONTRIBUTED_TO]->(o:OccurrenceCategory {{cictt_code: $code}})
            RETURN [
                n IN nodes(path)[0..-1] |
                {{code: n.code, level: n.level, label: n.label}}
            ] AS hfacs_chain,
                   o.cictt_code AS target_code,
                   o.description AS target_description
            """,
            {"code": occurrence_code},
        )
        return rows

    def get_subgraph(self, center_id: str | None = None, limit: int = 80) -> dict[str, Any]:
        rows = self.client.run_query(
            """
            MATCH (a)-[r]->(b)
            WHERE $center IS NULL OR a.ntsb_id = $center OR b.cictt_code = $center
            RETURN labels(a)[0] AS source_type,
                   coalesce(a.ntsb_id, a.asrs_acn, a.code, a.cictt_code) AS source_id,
                   type(r) AS type,
                   labels(b)[0] AS target_type,
                   coalesce(b.ntsb_id, b.asrs_acn, b.code, b.cictt_code) AS target_id
            LIMIT $limit
            """,
            {"center": center_id, "limit": limit},
        )
        nodes: dict[str, dict[str, Any]] = {}
        edges = []
        for row in rows:
            sid, tid = row["source_id"], row["target_id"]
            if sid and tid:
                nodes.setdefault(
                    sid, {"id": sid, "label": sid, "type": row["source_type"], "data": {}}
                )
                nodes.setdefault(
                    tid, {"id": tid, "label": tid, "type": row["target_type"], "data": {}}
                )
                edges.append(
                    {
                        "id": f"{sid}_{row['type']}_{tid}",
                        "source": sid,
                        "target": tid,
                        "type": row["type"],
                        "props": {},
                    }
                )
        return {"nodes": list(nodes.values()), "edges": edges}

    def get_searchable_documents(self) -> list[dict[str, Any]]:
        rows = self.client.run_query(
            """
            MATCH (i:Investigation)
            OPTIONAL MATCH (i)-[:HAS_CLAIM]->(:Claim)-[:SUPPORTED_BY]->(e:EvidenceSpan)
            RETURN i.ntsb_id AS doc_id, 'ntsb' AS source_type,
                   coalesce(i.probable_cause_text, '') AS text,
                   properties(i) AS metadata,
                   collect(properties(e)) AS evidence_spans
            UNION ALL
            MATCH (r:IncidentReport)
            OPTIONAL MATCH (r)-[:HAS_CLAIM]->(:Claim)-[:SUPPORTED_BY]->(e:EvidenceSpan)
            RETURN r.asrs_acn AS doc_id, 'asrs' AS source_type,
                   coalesce(r.synopsis, '') + ' ' + coalesce(r.narrative, '') AS text,
                   properties(r) AS metadata,
                   collect(properties(e)) AS evidence_spans
            """
        )
        return rows

    def get_causal_context_for_docs(self, doc_ids: list[str], max_hops: int = 3) -> dict[str, Any]:
        occ_rows = self.client.run_query(
            """
            MATCH (n)-[:CLASSIFIED_AS|PRECURSOR_FOR]->(o:OccurrenceCategory)
            WHERE n.ntsb_id IN $ids OR n.asrs_acn IN $ids
            RETURN DISTINCT o.cictt_code AS code
            """,
            {"ids": doc_ids},
        )
        occurrences = [r["code"] for r in occ_rows]
        causal_paths: list[dict[str, Any]] = []
        for occ in occurrences:
            causal_paths.extend(self.get_causal_paths(occ, max_depth=max_hops))
        ev_rows = self.client.run_query(
            "MATCH (e:EvidenceSpan) WHERE e.source_doc_id IN $ids RETURN properties(e) AS ev",
            {"ids": doc_ids},
        )
        return {
            "occurrences": occurrences,
            "hfacs_factors": [],
            "causal_paths": causal_paths,
            "claims": [],
            "superseded_revisions": [],
            "evidence_spans": [r["ev"] for r in ev_rows],
            "precursor_links": [],
        }


def build_and_populate_local_graph(
    persist_path: Path | None = None,
) -> tuple[LocalGraphStore, dict[str, Any]]:
    """Run ingestion, extraction, SHACL validation, and cross-linking into LocalGraphStore."""
    from aerograph.extraction.pipeline import ExtractionPipeline
    from aerograph.graph.linker import CrossDatasetLinker
    from aerograph.ingestion.pipeline import IngestionPipeline

    settings = get_settings()
    target_path = persist_path or (settings.ingestion.processed_data_dir / "knowledge_graph.json")
    rejection_log = settings.ingestion.processed_data_dir / "rejected_triples.jsonl"

    ing_res = IngestionPipeline().run(use_samples=True, fetch_remote=False)
    ext = ExtractionPipeline()
    store = LocalGraphStore()

    ntsb_extracted: list[ExtractionResult] = []
    asrs_extracted: list[ExtractionResult] = []
    rejected_total = 0

    for bundle in ing_res.ntsb_bundles:
        raw_ext = ext.extract_from_ntsb_bundle(bundle)
        report = ext.extract_and_validate(raw_ext, rejection_log_path=rejection_log)
        rejected_total += report.rejected_count
        if report.validation_result.is_valid:
            store.ingest_extraction_result(report.validated_result)
            ntsb_extracted.append(report.validated_result)

    for bundle_asrs in ing_res.asrs_bundles:
        raw_ext = ext.extract_from_asrs_bundle(bundle_asrs)
        report = ext.extract_and_validate(raw_ext, rejection_log_path=rejection_log)
        rejected_total += report.rejected_count
        if report.validation_result.is_valid:
            store.ingest_extraction_result(report.validated_result)
            asrs_extracted.append(report.validated_result)

    links = CrossDatasetLinker().link(asrs_extracted, ntsb_extracted)
    store.add_cross_dataset_links(links)
    store.save(target_path)

    stats = store.get_stats()
    stats["cross_dataset_links"] = len(links)
    stats["rejected_items"] = rejected_total
    return store, stats


def get_graph_store(prefer_neo4j: bool = True) -> GraphStore:
    """Return Neo4jGraphStore if Neo4j is reachable, otherwise LocalGraphStore."""
    if prefer_neo4j:
        client = GraphClient()
        if client.verify_connectivity():
            store = Neo4jGraphStore(client)
            return store

    if DEFAULT_GRAPH_PATH.exists():
        return LocalGraphStore(persist_path=DEFAULT_GRAPH_PATH)
    local_store, _ = build_and_populate_local_graph(DEFAULT_GRAPH_PATH)
    return local_store
