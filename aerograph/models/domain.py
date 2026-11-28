"""Domain models for AeroGraph — Pydantic schemas for all graph node types.

These models define the structured representation of aviation safety data,
grounded in CICTT and HFACS taxonomies. They serve as:
1. Schema validators for LLM extraction output
2. Data contracts between pipeline stages
3. Documentation of the graph schema
"""

from __future__ import annotations

import datetime as dt
import hashlib
from enum import Enum, StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl

# =============================================================================
# Enumerations — Domain Taxonomies
# =============================================================================


class Severity(StrEnum):
    """Investigation severity classification."""

    FATAL = "fatal"
    SERIOUS = "serious"
    MINOR = "minor"
    INCIDENT = "incident"
    NONE = "none"


class CICTTCode(StrEnum):
    """CAST/ICAO Common Taxonomy Team occurrence category codes.

    Reference: https://www.icao.int/safety/AIG/cictt
    """

    ARC = "ARC"  # Abnormal Runway Contact
    BIRD = "BIRD"  # Birdstrike / Wildlife
    CFIT = "CFIT"  # Controlled Flight Into Terrain
    CTOL = "CTOL"  # Collision with Obstacle(s) During Takeoff/Landing
    EVAC = "EVAC"  # Evacuation
    EXTL = "EXTL"  # External Load
    F_NI = "F-NI"  # Fire/Smoke (Non-Impact)
    F_POST = "F-POST"  # Fire/Smoke (Post-Impact)
    GCOL = "GCOL"  # Ground Collision
    GTOW = "GTOW"  # Glider Towing
    ICE = "ICE"  # Icing
    LOC_G = "LOC-G"  # Loss of Control — Ground
    LOC_I = "LOC-I"  # Loss of Control — Inflight
    LOLI = "LOLI"  # Loss of Lifting Conditions
    LALT = "LALT"  # Low Altitude Operations
    MED = "MED"  # Medical
    NAV = "NAV"  # Navigation Errors
    OTHR = "OTHR"  # Other
    RE = "RE"  # Runway Excursion
    RI = "RI"  # Runway Incursion
    SEC = "SEC"  # Security Related
    SCF_NP = "SCF-NP"  # System/Component Failure (Non-Powerplant)
    SCF_PP = "SCF-PP"  # System/Component Failure (Powerplant)
    TURB = "TURB"  # Turbulence Encounter
    USOS = "USOS"  # Undershoot / Overshoot
    UIMC = "UIMC"  # Unintended Flight into IMC
    UNK = "UNK"  # Unknown / Undetermined
    WILD = "WILD"  # Wildlife (non-bird)
    WSTRW = "WSTRW"  # Windshear / Thunderstorm


class FlightPhaseCode(StrEnum):
    """ICAO ADREP standardized flight phase codes."""

    STANDING = "standing"
    TAXI = "taxi"
    TAKEOFF = "takeoff"
    INITIAL_CLIMB = "initial_climb"
    EN_ROUTE = "en_route"
    CRUISE = "cruise"
    DESCENT = "descent"
    APPROACH = "approach"
    LANDING = "landing"
    MANEUVERING = "maneuvering"
    UNKNOWN = "unknown"


class HFACSLevel(int, Enum):
    """HFACS hierarchy levels (Reason's Swiss Cheese Model)."""

    ORGANIZATIONAL_INFLUENCES = 4
    UNSAFE_SUPERVISION = 3
    PRECONDITIONS_FOR_UNSAFE_ACTS = 2
    UNSAFE_ACTS = 1


class HFACSCategory(StrEnum):
    """HFACS detailed category codes.

    Level 4 — Organizational Influences
    """

    # Level 4: Organizational Influences
    ORG_RESOURCE_MANAGEMENT = "ORG-RM"
    ORG_ORGANIZATIONAL_CLIMATE = "ORG-OC"
    ORG_ORGANIZATIONAL_PROCESS = "ORG-OP"

    # Level 3: Unsafe Supervision
    SUP_INADEQUATE_SUPERVISION = "SUP-IS"
    SUP_PLANNED_INAPPROPRIATE_OPS = "SUP-PIO"
    SUP_FAILURE_TO_CORRECT = "SUP-FTC"
    SUP_SUPERVISORY_VIOLATIONS = "SUP-SV"

    # Level 2: Preconditions for Unsafe Acts
    PRE_ADVERSE_MENTAL_STATE = "PRE-AMS"
    PRE_ADVERSE_PHYSIOLOGICAL_STATE = "PRE-APS"
    PRE_PHYSICAL_MENTAL_LIMITATION = "PRE-PML"
    PRE_CRM = "PRE-CRM"
    PRE_PERSONAL_READINESS = "PRE-PR"
    PRE_PHYSICAL_ENVIRONMENT = "PRE-PE"
    PRE_TECHNOLOGICAL_ENVIRONMENT = "PRE-TE"

    # Level 1: Unsafe Acts
    ACT_SKILL_BASED_ERROR = "ACT-SBE"
    ACT_DECISION_ERROR = "ACT-DE"
    ACT_PERCEPTUAL_ERROR = "ACT-PE"
    ACT_ROUTINE_VIOLATION = "ACT-RV"
    ACT_EXCEPTIONAL_VIOLATION = "ACT-EV"


class AircraftCategory(StrEnum):
    """ICAO aircraft category classification."""

    AIRPLANE = "airplane"
    HELICOPTER = "helicopter"
    GLIDER = "glider"
    BALLOON = "balloon"
    GYROPLANE = "gyroplane"
    UAV = "uav"
    OTHER = "other"


class PropulsionType(StrEnum):
    """Aircraft propulsion type."""

    RECIPROCATING = "reciprocating"
    TURBO_PROP = "turbo_prop"
    TURBO_FAN = "turbo_fan"
    TURBO_JET = "turbo_jet"
    TURBO_SHAFT = "turbo_shaft"
    ELECTRIC = "electric"
    NONE = "none"
    UNKNOWN = "unknown"


class ClaimStatus(StrEnum):
    """Status of an extracted causal claim."""

    ACTIVE = "active"
    SUPERSEDED = "superseded"
    RETRACTED = "retracted"
    PRELIMINARY = "preliminary"


class DataSource(StrEnum):
    """Source dataset identifier."""

    NTSB = "ntsb"
    ASRS = "asrs"
    BEA = "bea"


# =============================================================================
# Core Node Models
# =============================================================================


class Investigation(BaseModel):
    """NTSB accident/incident investigation record.

    Maps to: Investigation node in the knowledge graph.
    """

    ntsb_id: str = Field(..., description="NTSB event/investigation ID")
    event_date: dt.date = Field(..., description="Date of the event")
    location: str = Field(..., description="Location description (city, state, country)")
    latitude: float | None = Field(default=None, description="Event latitude")
    longitude: float | None = Field(default=None, description="Event longitude")
    severity: Severity = Field(..., description="Severity classification")
    probable_cause_text: str | None = Field(
        default=None, description="NTSB probable cause narrative"
    )
    report_url: str | None = Field(default=None, description="URL to full NTSB report")
    report_status: str = Field(
        default="final", description="Report status: preliminary, factual, final"
    )
    far_part: str | None = Field(
        default=None, description="FAR Part under which the operation was conducted"
    )
    source: DataSource = Field(default=DataSource.NTSB)

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "ntsb_id": "CEN23FA123",
                "event_date": "2023-05-15",
                "location": "Dallas, TX, United States",
                "severity": "fatal",
                "probable_cause_text": "The pilot's failure to maintain airspeed...",
                "report_url": "https://data.ntsb.gov/carol-main-public/basic-search",
                "far_part": "Part 121",
            }
        }
    )


class IncidentReport(BaseModel):
    """NASA ASRS voluntary incident/near-miss report.

    Maps to: IncidentReport node in the knowledge graph.
    """

    asrs_acn: str = Field(..., description="ASRS Accession Number")
    date: dt.date | None = Field(default=None, description="Approximate date of incident")
    synopsis: str = Field(..., description="Brief synopsis of the event")
    narrative: str | None = Field(default=None, description="Full narrative text")
    primary_problem: str | None = Field(
        default=None, description="Primary problem identified by reporter"
    )
    reporter_type: str | None = Field(
        default=None, description="Reporter role: pilot, controller, mechanic"
    )
    source: DataSource = Field(default=DataSource.ASRS)


class Aircraft(BaseModel):
    """Aircraft involved in an investigation or incident.

    Maps to: Aircraft node in the knowledge graph.
    """

    make: str = Field(..., description="Aircraft manufacturer")
    model: str = Field(..., description="Aircraft model designation")
    category: AircraftCategory = Field(..., description="Aircraft category")
    propulsion_type: PropulsionType = Field(
        default=PropulsionType.UNKNOWN, description="Propulsion type"
    )
    registration: str | None = Field(default=None, description="Aircraft registration number")
    serial_number: str | None = Field(default=None, description="Aircraft serial number")


class FlightPhase(BaseModel):
    """Standardized flight phase per ICAO ADREP taxonomy.

    Maps to: FlightPhase node in the knowledge graph.
    """

    adrep_phase: FlightPhaseCode = Field(..., description="ADREP phase code")
    label: str | None = Field(default=None, description="Human-readable phase label")
    description: str | None = Field(default=None, description="Phase description")


class OccurrenceCategory(BaseModel):
    """CICTT occurrence category.

    Maps to: OccurrenceCategory node in the knowledge graph.
    """

    cictt_code: CICTTCode = Field(..., description="CICTT occurrence code")
    description: str | None = Field(default=None, description="Category description")


class HFACSFactor(BaseModel):
    """Human factor from the HFACS framework.

    Maps to: HFACSFactor node in the knowledge graph.
    """

    level: HFACSLevel = Field(..., description="HFACS tier (1-4)")
    code: HFACSCategory = Field(..., description="HFACS category code")
    label: str = Field(..., description="Human-readable label")
    description: str | None = Field(default=None, description="Detailed description")


class EvidenceSpan(BaseModel):
    """Verbatim quote from a source document supporting a claim.

    Maps to: EvidenceSpan node in the knowledge graph.
    """

    source_doc_id: str = Field(..., description="ID of source document (NTSB/ASRS)")
    section: str | None = Field(
        default=None, description="Document section (e.g., 'Probable Cause', 'Narrative')"
    )
    verbatim_quote: str = Field(..., description="Exact text span from the source document")
    char_start: int | None = Field(default=None, description="Character offset start")
    char_end: int | None = Field(default=None, description="Character offset end")
    source: DataSource = Field(..., description="Source dataset")
    source_url: str | None = None
    document_version: str | None = None
    page: int | None = Field(default=None, ge=1)

    @property
    def span_id(self) -> str:
        locator = (
            self.source_doc_id,
            self.document_version,
            self.section,
            self.page,
            self.char_start,
            self.char_end,
            self.verbatim_quote,
        )
        return "ev_" + hashlib.sha256(repr(locator).encode()).hexdigest()[:32]


class SourceSection(BaseModel):
    """Normalized primary-source text with a document and section fingerprint."""

    section: str
    text: str
    text_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")
    source_url: HttpUrl
    document_version: str = Field(pattern=r"^[a-f0-9]{64}$")
    page: int | None = Field(default=None, ge=1)
    status: Literal["final", "preliminary", "superseded", "reported"]

    def locate(self, source_id: str, source: DataSource, quote: str | None = None) -> EvidenceSpan:
        text = self.text if quote is None else quote
        start = self.text.index(text)
        return EvidenceSpan(
            source_doc_id=source_id,
            source=source,
            section=self.section,
            verbatim_quote=text,
            char_start=start,
            char_end=start + len(text),
            source_url=str(self.source_url),
            document_version=self.document_version,
            page=self.page,
        )


class Claim(BaseModel):
    """Extracted causal claim with temporal validity tracking.

    Maps to: Claim node in the knowledge graph. Supports preliminary vs. final
    docket revisions via the SUPERSEDED_BY relationship.
    """

    statement: str = Field(..., description="The causal claim statement")
    valid_from: dt.date | None = Field(
        default=None, description="Date from which this claim is considered valid"
    )
    valid_to: dt.date | None = Field(
        default=None, description="Date until which this claim was valid (if superseded)"
    )
    status: ClaimStatus = Field(
        default=ClaimStatus.ACTIVE, description="Current status of the claim"
    )
    confidence: float | None = Field(
        default=None, ge=0.0, le=1.0, description="Extraction confidence score"
    )
    source_investigation_id: str | None = Field(
        default=None, description="ID of the investigation this claim was extracted from"
    )
    evidence_span_ids: list[str] = Field(default_factory=list)
    supersedes_span_ids: list[str] = Field(default_factory=list)


# =============================================================================
# Relationship Models (for extraction pipeline output)
# =============================================================================


class CausalTriple(BaseModel):
    """A subject-predicate-object triple representing a causal relationship.

    Used as the structured output format from the LLM extraction pipeline.
    """

    subject_type: str = Field(..., description="Node type of the subject")
    subject_id: str = Field(..., description="Identifier of the subject node")
    predicate: str = Field(..., description="Relationship type")
    object_type: str = Field(..., description="Node type of the object")
    object_id: str = Field(..., description="Identifier of the object node")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0, description="Extraction confidence")
    evidence: EvidenceSpan | None = Field(default=None, description="Supporting evidence span")
    reviewed: bool = False


class ExtractionResult(BaseModel):
    """Complete extraction result from a single document.

    Contains all nodes and relationships extracted by the LLM pipeline
    from one investigation report or incident narrative.
    """

    source_id: str = Field(..., description="Source document ID")
    source_type: DataSource = Field(..., description="Source dataset type")
    investigations: list[Investigation] = Field(default_factory=list)
    incident_reports: list[IncidentReport] = Field(default_factory=list)
    aircraft: list[Aircraft] = Field(default_factory=list)
    flight_phases: list[FlightPhase] = Field(default_factory=list)
    occurrence_categories: list[OccurrenceCategory] = Field(default_factory=list)
    hfacs_factors: list[HFACSFactor] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    source_sections: list[SourceSection] = Field(default_factory=list)
    causal_triples: list[CausalTriple] = Field(default_factory=list)
    extraction_timestamp: dt.datetime = Field(
        default_factory=lambda: dt.datetime.now(dt.UTC),
        description="When extraction was performed",
    )
    model_used: str | None = Field(default=None, description="LLM model used for extraction")
