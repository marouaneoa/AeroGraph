"""Pydantic domain models and standardized aviation safety taxonomies."""

from __future__ import annotations

from datetime import UTC, datetime
from datetime import date as Date
from enum import IntEnum, StrEnum

from pydantic import BaseModel, Field


class DataSource(StrEnum):
    NTSB = "NTSB"
    ASRS = "ASRS"


class Severity(StrEnum):
    NONE = "none"
    FATAL = "fatal"
    SERIOUS = "serious"
    MINOR = "minor"
    INCIDENT = "incident"


class AircraftCategory(StrEnum):
    AIRPLANE = "airplane"
    HELICOPTER = "helicopter"
    GLIDER = "glider"
    BALLOON = "balloon"
    GYROPLANE = "gyroplane"
    UAV = "uav"
    OTHER = "other"


class PropulsionType(StrEnum):
    RECIPROCATING = "reciprocating"
    TURBO_PROP = "turboprop"
    TURBO_FAN = "turbofan"
    TURBO_JET = "turbojet"
    TURBO_SHAFT = "turboshaft"
    ELECTRIC = "electric"
    UNKNOWN = "unknown"


class CICTTCode(StrEnum):
    ARC = "ARC"
    BIRD = "BIRD"
    CFIT = "CFIT"
    CTOL = "CTOL"
    EVAC = "EVAC"
    EXTL = "EXTL"
    F_NI = "F-NI"
    F_POST = "F-POST"
    GCOL = "GCOL"
    GTOW = "GTOW"
    ICE = "ICE"
    LOC_G = "LOC-G"
    LOC_I = "LOC-I"
    LOLI = "LOLI"
    LALT = "LALT"
    MED = "MED"
    NAV = "NAV"
    OTHR = "OTHR"
    RE = "RE"
    RI = "RI"
    SEC = "SEC"
    SCF_NP = "SCF-NP"
    SCF_PP = "SCF-PP"
    TURB = "TURB"
    USOS = "USOS"
    UIMC = "UIMC"
    UNK = "UNK"
    WILD = "WILD"
    WSTRW = "WSTRW"


class HFACSLevel(IntEnum):
    UNSAFE_ACTS = 1
    PRECONDITIONS_FOR_UNSAFE_ACTS = 2
    UNSAFE_SUPERVISION = 3
    ORGANIZATIONAL_INFLUENCES = 4


class HFACSCategory(StrEnum):
    ORG_RESOURCE_MANAGEMENT = "ORG-RM"
    ORG_ORGANIZATIONAL_CLIMATE = "ORG-OC"
    ORG_ORGANIZATIONAL_PROCESS = "ORG-OP"
    SUP_INADEQUATE_SUPERVISION = "SUP-IS"
    SUP_PLANNED_INAPPROPRIATE_OPS = "SUP-PIO"
    SUP_FAILURE_TO_CORRECT = "SUP-FTC"
    SUP_SUPERVISORY_VIOLATIONS = "SUP-SV"
    PRE_ADVERSE_MENTAL_STATE = "PRE-AMS"
    PRE_ADVERSE_PHYSIOLOGICAL_STATE = "PRE-APS"
    PRE_PHYSICAL_MENTAL_LIMITATION = "PRE-PML"
    PRE_CRM = "PRE-CRM"
    PRE_PERSONAL_READINESS = "PRE-PR"
    PRE_PHYSICAL_ENVIRONMENT = "PRE-PE"
    PRE_TECHNOLOGICAL_ENVIRONMENT = "PRE-TE"
    ACT_SKILL_BASED_ERROR = "ACT-SBE"
    ACT_DECISION_ERROR = "ACT-DE"
    ACT_PERCEPTUAL_ERROR = "ACT-PE"
    ACT_ROUTINE_VIOLATION = "ACT-RV"
    ACT_EXCEPTIONAL_VIOLATION = "ACT-EV"


class FlightPhaseCode(StrEnum):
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


class ClaimStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"


class Investigation(BaseModel):
    ntsb_id: str
    event_date: Date | None = None
    location: str = ""
    severity: Severity = Severity.NONE
    probable_cause_text: str | None = None
    report_url: str | None = None
    latitude: float | None = None
    longitude: float | None = None
    report_status: str | None = None
    far_part: str | None = None
    source: DataSource = DataSource.NTSB


class IncidentReport(BaseModel):
    asrs_acn: str
    synopsis: str = ""
    primary_problem: str | None = None
    date: Date | None = None
    narrative: str | None = None
    reporter_type: str | None = None
    source: DataSource = DataSource.ASRS


class Aircraft(BaseModel):
    make: str = ""
    model: str = ""
    category: AircraftCategory = AircraftCategory.OTHER
    propulsion_type: PropulsionType = PropulsionType.UNKNOWN
    registration: str | None = None
    serial_number: str | None = None


class FlightPhase(BaseModel):
    adrep_phase: FlightPhaseCode
    label: str | None = None
    description: str | None = None


class OccurrenceCategory(BaseModel):
    cictt_code: CICTTCode
    description: str | None = None


class HFACSFactor(BaseModel):
    level: HFACSLevel
    code: HFACSCategory
    label: str = ""
    description: str = ""


class EvidenceSpan(BaseModel):
    source_doc_id: str
    section: str = ""
    verbatim_quote: str
    source: DataSource
    char_start: int | None = None
    char_end: int | None = None


class Claim(BaseModel):
    statement: str
    status: ClaimStatus = ClaimStatus.ACTIVE
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source_investigation_id: str | None = None
    valid_from: Date | None = None
    valid_to: Date | None = None


class CausalTriple(BaseModel):
    subject_type: str
    subject_id: str
    predicate: str
    object_type: str
    object_id: str
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class ExtractionResult(BaseModel):
    source_id: str
    source_type: DataSource
    model_used: str | None = None
    extraction_timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    investigations: list[Investigation] = Field(default_factory=list)
    incident_reports: list[IncidentReport] = Field(default_factory=list)
    aircraft: list[Aircraft] = Field(default_factory=list)
    flight_phases: list[FlightPhase] = Field(default_factory=list)
    occurrence_categories: list[OccurrenceCategory] = Field(default_factory=list)
    hfacs_factors: list[HFACSFactor] = Field(default_factory=list)
    evidence_spans: list[EvidenceSpan] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    causal_triples: list[CausalTriple] = Field(default_factory=list)
