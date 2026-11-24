"""Ontology-grounded extraction pipeline for aviation safety documents.

Supports:
1. LLM-based structured extraction (OpenAI, Anthropic, or local vLLM/Ollama)
2. Deterministic ontology-grounded extraction (zero-key local mode & fallback)
3. Verbatim EvidenceSpan grounding with character-offset verification
4. Preliminary vs. final docket claim superseding (SUPERSEDED_BY)
5. Integrated pyshacl validation gate before graph ingestion
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aerograph.config import get_settings
from aerograph.models.domain import (
    CausalTriple,
    CICTTCode,
    Claim,
    ClaimStatus,
    DataSource,
    EvidenceSpan,
    ExtractionResult,
    FlightPhase,
    FlightPhaseCode,
    HFACSCategory,
    HFACSFactor,
    HFACSLevel,
    OccurrenceCategory,
)
from aerograph.ontology.validator import ExtractionValidationReport, OntologyManager
from aerograph.utils.logging import get_logger

if TYPE_CHECKING:
    from aerograph.ingestion.asrs import ASRSRecordBundle
    from aerograph.ingestion.ntsb import NTSBRecordBundle

logger = get_logger(__name__)

# System prompt for structured extraction
EXTRACTION_SYSTEM_PROMPT = """You are an aviation safety analyst expert. Your task is to extract
structured causal knowledge from aviation accident investigation reports and incident narratives.

You MUST map all extracted entities to the following standardized taxonomies:

## CICTT Occurrence Categories
{cictt_codes}

## HFACS Human Factors (4-level hierarchy)
Level 4 - Organizational Influences: ORG-RM, ORG-OC, ORG-OP
Level 3 - Unsafe Supervision: SUP-IS, SUP-PIO, SUP-FTC, SUP-SV
Level 2 - Preconditions for Unsafe Acts: PRE-AMS, PRE-APS, PRE-PML, PRE-CRM, PRE-PR, PRE-PE, PRE-TE
Level 1 - Unsafe Acts: ACT-SBE, ACT-DE, ACT-PE, ACT-RV, ACT-EV

## Instructions
1. Extract ALL occurrence categories (CICTT codes) mentioned or implied
2. Identify ALL human factors (HFACS codes) with their causal relationships
3. For each causal claim, provide the EXACT verbatim quote from the source text
4. If the evidence is ambiguous, mark confidence < 0.7
5. Causal chains must flow from higher HFACS levels to lower levels
   (organizational -> supervisory -> preconditions -> unsafe acts)
6. NEVER invent or hallucinate information not present in the source text
"""

# Canonical HFACS metadata and domain keyword signatures grounded in Shappell & Wiegmann
HFACS_CATALOG: dict[HFACSCategory, tuple[HFACSLevel, str, tuple[str, ...]]] = {
    # Level 4: Organizational Influences
    HFACSCategory.ORG_RESOURCE_MANAGEMENT: (
        HFACSLevel.ORGANIZATIONAL_INFLUENCES,
        "Resource Management",
        (
            "hiring",
            "staffing",
            "budget",
            "equipment maintenance",
            "surface detection radar",
            "resource allocation",
            "runway safety area",
        ),
    ),
    HFACSCategory.ORG_ORGANIZATIONAL_CLIMATE: (
        HFACSLevel.ORGANIZATIONAL_INFLUENCES,
        "Organizational Climate",
        (
            "casual attitude",
            "safety culture",
            "organizational culture",
            "production pressure",
            "safety climate",
        ),
    ),
    HFACSCategory.ORG_ORGANIZATIONAL_PROCESS: (
        HFACSLevel.ORGANIZATIONAL_INFLUENCES,
        "Organizational Process",
        (
            "lack of stabilized approach criteria",
            "safety management",
            "formal safety program",
            "rework documentation",
            "parts removal process",
            "manufacturing process",
            "training program",
            "published material",
            "procedure",
            "sop",
            "standard operating procedure",
            "systemic",
            "audit planning",
            "compliance enforcement",
            "surveillance",
            "inspection interval",
        ),
    ),
    # Level 3: Unsafe Supervision
    HFACSCategory.SUP_INADEQUATE_SUPERVISION: (
        HFACSLevel.UNSAFE_SUPERVISION,
        "Inadequate Supervision",
        (
            "inadequate training",
            "lack of training",
            "insufficient oversight",
            "inadequate oversight",
            "operational oversight",
            "supervision",
            "guidance, and oversight",
            "guidance and oversight",
            "training records",
            "performance evaluation",
        ),
    ),
    HFACSCategory.SUP_PLANNED_INAPPROPRIATE_OPS: (
        HFACSLevel.UNSAFE_SUPERVISION,
        "Planned Inappropriate Operations",
        (
            "crew pairing",
            "inadequate risk assessment",
            "flight risk assessment",
            "scheduling",
            "excessive duty",
            "unsafe crew",
        ),
    ),
    HFACSCategory.SUP_FAILURE_TO_CORRECT: (
        HFACSLevel.UNSAFE_SUPERVISION,
        "Failure to Correct Problem",
        (
            "repetitive nonconformance",
            "failed to adequately identify",
            "known hazard",
            "failed to detect",
            "uncorrected",
            "open discrepancy",
        ),
    ),
    HFACSCategory.SUP_SUPERVISORY_VIOLATIONS: (
        HFACSLevel.UNSAFE_SUPERVISION,
        "Supervisory Violations",
        (
            "supervisory violation",
            "authorized unairworthy",
            "bypassed rest",
        ),
    ),
    # Level 2: Preconditions for Unsafe Acts
    HFACSCategory.PRE_ADVERSE_MENTAL_STATE: (
        HFACSLevel.PRECONDITIONS_FOR_UNSAFE_ACTS,
        "Adverse Mental State",
        (
            "situational awareness",
            "expectation bias",
            "mode confusion",
            "distraction",
            "workload",
            "task saturation",
            "time pressure",
            "stress",
            "complacency",
            "confusion",
        ),
    ),
    HFACSCategory.PRE_ADVERSE_PHYSIOLOGICAL_STATE: (
        HFACSLevel.PRECONDITIONS_FOR_UNSAFE_ACTS,
        "Adverse Physiological State",
        (
            "fatigue",
            "fatigued",
            "hypoxia",
            "incapacitation",
            "medical",
            "late-night",
            "before dawn",
        ),
    ),
    HFACSCategory.PRE_PHYSICAL_MENTAL_LIMITATION: (
        HFACSLevel.PRECONDITIONS_FOR_UNSAFE_ACTS,
        "Physical/Mental Limitation",
        (
            "spatial disorientation",
            "sensory",
            "visual limitation",
            "short final",
        ),
    ),
    HFACSCategory.PRE_CRM: (
        HFACSLevel.PRECONDITIONS_FOR_UNSAFE_ACTS,
        "CRM Failure",
        (
            "crew resource management",
            "crm",
            "communication breakdown",
            "failure to communicate",
            "failed to adequately monitor",
            "inadequate monitoring",
            "coordination",
            "conflicting atc instructions",
            "notam",
        ),
    ),
    HFACSCategory.PRE_PERSONAL_READINESS: (
        HFACSLevel.PRECONDITIONS_FOR_UNSAFE_ACTS,
        "Personal Readiness",
        (
            "manual flying practice",
            "currency",
            "inadequate preflight",
            "unfamiliar",
        ),
    ),
    HFACSCategory.PRE_PHYSICAL_ENVIRONMENT: (
        HFACSLevel.PRECONDITIONS_FOR_UNSAFE_ACTS,
        "Physical Environment",
        (
            "tailwind",
            "low visibility",
            "fog",
            "night",
            "imc",
            "turbulence",
            "icing",
            "snow",
            "contaminated runway",
            "wind shear",
            "crosswind",
            "hydroplaning",
        ),
    ),
    HFACSCategory.PRE_TECHNOLOGICAL_ENVIRONMENT: (
        HFACSLevel.PRECONDITIONS_FOR_UNSAFE_ACTS,
        "Technological Environment",
        (
            "autoflight mode logic",
            "autothrottle",
            "hold mode",
            "flight management computer",
            "markings",
            "signage",
            "hold-short",
            "hold short",
            "stop bar",
            "closure indicator",
            "lit x",
        ),
    ),
    # Level 1: Unsafe Acts
    HFACSCategory.ACT_SKILL_BASED_ERROR: (
        HFACSLevel.UNSAFE_ACTS,
        "Skill-Based Error",
        (
            "failure to maintain airspeed",
            "failure to maintain directional control",
            "failed to monitor airspeed",
            "failure to monitor altitude",
            "inadvertent application of brake",
            "improper landing technique",
            "nose-down control inputs",
            "throttle back",
            "aerodynamic stall",
            "loss of control",
            "airspeed decayed",
        ),
    ),
    HFACSCategory.ACT_DECISION_ERROR: (
        HFACSLevel.UNSAFE_ACTS,
        "Decision Error",
        (
            "decision to continue",
            "unstabilized approach",
            "misidentification",
            "misidentified",
            "incorrect assumption",
            "improper fuel planning",
            "mismanagement",
            "failure to tune",
            "improper configuration",
            "failure to maintain obstacle clearance",
            "troubleshooting",
        ),
    ),
    HFACSCategory.ACT_PERCEPTUAL_ERROR: (
        HFACSLevel.UNSAFE_ACTS,
        "Perceptual Error",
        (
            "misperception",
            "failing to see",
            "did not see",
            "obscuring their view",
            "hard to distinguish",
            "looked to be crossing",
            "illusion",
        ),
    ),
    HFACSCategory.ACT_ROUTINE_VIOLATION: (
        HFACSLevel.UNSAFE_ACTS,
        "Routine Violation",
        (
            "deviations from company standard",
            "deviations from standard operating procedures",
            "without clearance",
            "without a clearance",
            "entered the runway",
            "crossed an active runway",
            "below minimum descent altitude",
        ),
    ),
    HFACSCategory.ACT_EXCEPTIONAL_VIOLATION: (
        HFACSLevel.UNSAFE_ACTS,
        "Exceptional Violation",
        (
            "unauthorized low pass",
            "intentional violation",
            "willful departure",
        ),
    ),
}

# Domain keyword signatures for CICTT occurrence codes
CICTT_KEYWORD_RULES: dict[CICTTCode, tuple[str, ...]] = {
    CICTTCode.RI: (
        "runway incursion",
        "hold short",
        "hold-short",
        "closed parallel runway",
        "taxiway c",
        "active runway",
        "loss of separation",
        "without clearance",
    ),
    CICTTCode.RE: (
        "runway overrun",
        "runway excursion",
        "overran runway",
        "veered off the runway",
        "hydroplaning",
    ),
    CICTTCode.LOC_I: (
        "loss of control",
        "unrecoverable descent",
        "aerodynamic stall",
        "upset",
        "spatial disorientation",
        "uncommanded",
    ),
    CICTTCode.LOC_G: (
        "dynamic rollover",
        "directional control during landing roll",
        "veered left during takeoff",
        "nose over",
    ),
    CICTTCode.CFIT: (
        "controlled flight into terrain",
        "impacted terrain",
        "minimum descent altitude",
        "impact with terrain",
    ),
    CICTTCode.USOS: (
        "short of runway",
        "seawall",
        "undershoot",
        "overshoot",
        "touchdown point",
    ),
    CICTTCode.SCF_PP: (
        "fan blade",
        "fan-blade-out",
        "engine failure",
        "turbine engine",
        "loss of engine power",
        "fuel exhaustion",
        "fuel booster pump",
    ),
    CICTTCode.SCF_NP: (
        "door plug",
        "depressurization",
        "flight control",
        "hydraulic",
        "electrical failure",
        "tires",
        "brakes",
        "torque check",
        "retaining bolts",
        "securing bolts",
    ),
    CICTTCode.TURB: ("turbulence", "moderate turbulence", "severe turbulence"),
    CICTTCode.ARC: ("hard landing", "tail strike", "abnormal runway contact"),
    CICTTCode.CTOL: ("impact with a tree", "collision with obstacle"),
    CICTTCode.EVAC: ("evacuation", "evacuated"),
    CICTTCode.ICE: ("icing", "ice accumulation"),
    CICTTCode.WSTRW: ("tailwind", "wind shear", "windshear", "thunderstorm"),
}

FLIGHT_PHASE_KEYWORDS: dict[FlightPhaseCode, tuple[str, ...]] = {
    FlightPhaseCode.TAXI: ("taxi", "taxiway", "hold short", "hold-short"),
    FlightPhaseCode.TAKEOFF: ("takeoff", "take off", "rejected takeoff"),
    FlightPhaseCode.INITIAL_CLIMB: ("initial climb", "shortly after takeoff", "climbing through"),
    FlightPhaseCode.CRUISE: ("cruise", "fl320"),
    FlightPhaseCode.DESCENT: ("descent", "descending", "descended"),
    FlightPhaseCode.APPROACH: ("approach", "short final", "visual approach", "localizer"),
    FlightPhaseCode.LANDING: ("landing", "touchdown", "rollout"),
    FlightPhaseCode.STANDING: ("parked", "hangar", "standing", "maintenance"),
}


class ExtractionPipeline:
    """Ontology-grounded extraction pipeline for aviation safety knowledge.

    Supports external LLMs (`openai`, `anthropic`, `openai_compatible`) and a
    deterministic ontology-grounded extractor (`local`) with verbatim EvidenceSpan
    verification and integrated SHACL validation gating.
    """

    def __init__(self, ontology_manager: OntologyManager | None = None) -> None:
        self.settings = get_settings()
        self.ontology_manager = ontology_manager or OntologyManager()
        self._client: Any = None

    @property
    def client(self) -> Any:
        """Lazy-load the configured LLM client."""
        if self._client is None:
            provider = self.settings.llm.provider.lower()
            if provider in ("openai", "openai_compatible"):
                try:
                    from openai import OpenAI

                    kwargs: dict[str, Any] = {"api_key": self.settings.llm.api_key or "local-key"}
                    if self.settings.llm.base_url:
                        kwargs["base_url"] = self.settings.llm.base_url
                    self._client = OpenAI(**kwargs)
                except ImportError as exc:
                    raise ImportError("openai package required: pip install openai") from exc
            elif provider == "anthropic":
                try:
                    import anthropic

                    self._client = anthropic.Anthropic(api_key=self.settings.llm.api_key)
                except ImportError as exc:
                    raise ImportError("anthropic package required: pip install anthropic") from exc
            else:
                raise ValueError(f"Unsupported LLM provider: {self.settings.llm.provider}")
        return self._client

    def extract_from_investigation(
        self,
        ntsb_id: str,
        narrative_text: str,
        probable_cause: str | None = None,
        prelim_narrative: str | None = None,
        seed_occurrences: list[OccurrenceCategory] | None = None,
        seed_phases: list[FlightPhase] | None = None,
    ) -> ExtractionResult:
        """Extract structured knowledge from an NTSB investigation."""
        logger.info(f"Extracting from NTSB investigation {ntsb_id}")

        sections: list[tuple[str, str]] = []
        if probable_cause:
            sections.append(("Probable Cause", probable_cause))
        if narrative_text:
            sections.append(("Analysis Narrative", narrative_text))

        combined_text = "\n\n".join(f"{sec}: {txt}" for sec, txt in sections if txt)
        result = self._extract(
            source_id=ntsb_id,
            source_type=DataSource.NTSB,
            text=combined_text,
            sections=sections,
        )

        # Merge authoritative structured CICTT / FlightPhase annotations from CAROL
        if seed_occurrences:
            existing = {o.cictt_code for o in result.occurrence_categories}
            for occ in seed_occurrences:
                if occ.cictt_code not in existing:
                    result.occurrence_categories.append(occ)
                    existing.add(occ.cictt_code)
            # Link extracted HFACS factors to seeded CICTT categories if needed
            existing_links = {
                (t.subject_id, t.object_id)
                for t in result.causal_triples
                if t.predicate == "CONTRIBUTED_TO"
            }
            for factor in result.hfacs_factors:
                for occ in seed_occurrences:
                    pair = (factor.code.value, occ.cictt_code.value)
                    if pair not in existing_links:
                        result.causal_triples.append(
                            CausalTriple(
                                subject_type="HFACSFactor",
                                subject_id=factor.code.value,
                                predicate="CONTRIBUTED_TO",
                                object_type="OccurrenceCategory",
                                object_id=occ.cictt_code.value,
                                confidence=0.85,
                            )
                        )
                        existing_links.add(pair)

        if seed_phases:
            existing_phases = {fp.adrep_phase for fp in result.flight_phases}
            for fp in seed_phases:
                if fp.adrep_phase not in existing_phases:
                    result.flight_phases.append(fp)

        # Track preliminary vs. final docket revisions when preliminary text differs
        if (
            prelim_narrative
            and probable_cause
            and prelim_narrative.strip() != probable_cause.strip()
        ):
            prelim_span = EvidenceSpan(
                source_doc_id=ntsb_id,
                section="Preliminary Report",
                verbatim_quote=prelim_narrative[:240],
                char_start=0,
                char_end=min(240, len(prelim_narrative)),
                source=DataSource.NTSB,
            )
            result.evidence_spans.append(prelim_span)
            result.claims.append(
                Claim(
                    statement=prelim_narrative[:240],
                    status=ClaimStatus.SUPERSEDED,
                    confidence=0.65,
                    source_investigation_id=ntsb_id,
                )
            )

        return result

    def extract_from_ntsb_bundle(self, bundle: NTSBRecordBundle) -> ExtractionResult:
        """Extract structured causal graph elements from a parsed NTSBRecordBundle."""
        result = self.extract_from_investigation(
            ntsb_id=bundle.investigation.ntsb_id,
            narrative_text=bundle.narrative_text,
            probable_cause=bundle.investigation.probable_cause_text,
            prelim_narrative=bundle.prelim_narrative,
            seed_occurrences=bundle.occurrence_categories,
            seed_phases=bundle.flight_phases,
        )
        result.investigations = [bundle.investigation]
        result.aircraft = list(bundle.aircraft)
        return result

    def extract_from_incident_report(
        self,
        asrs_acn: str,
        narrative_text: str,
        synopsis: str | None = None,
        human_factors_hint: list[str] | None = None,
    ) -> ExtractionResult:
        """Extract structured knowledge from an ASRS incident report."""
        logger.info(f"Extracting from ASRS report {asrs_acn}")

        sections: list[tuple[str, str]] = []
        if synopsis:
            sections.append(("Synopsis", synopsis))
        if narrative_text:
            sections.append(("Narrative", narrative_text))

        combined_text = "\n\n".join(f"{sec}: {txt}" for sec, txt in sections if txt)
        if human_factors_hint:
            combined_text += "\n\nHuman Factors Metadata: " + ", ".join(human_factors_hint)

        result = self._extract(
            source_id=asrs_acn,
            source_type=DataSource.ASRS,
            text=combined_text,
            sections=sections,
        )

        # Add PRECURSOR_FOR links for ASRS incidents mapped to CICTT occurrence categories
        existing_precursors = {
            (t.subject_id, t.object_id)
            for t in result.causal_triples
            if t.predicate == "PRECURSOR_FOR"
        }
        for occ in result.occurrence_categories:
            pair = (asrs_acn, occ.cictt_code.value)
            if pair not in existing_precursors:
                result.causal_triples.append(
                    CausalTriple(
                        subject_type="IncidentReport",
                        subject_id=asrs_acn,
                        predicate="PRECURSOR_FOR",
                        object_type="OccurrenceCategory",
                        object_id=occ.cictt_code.value,
                        confidence=0.8,
                    )
                )
                existing_precursors.add(pair)

        return result

    def extract_from_asrs_bundle(self, bundle: ASRSRecordBundle) -> ExtractionResult:
        """Extract structured causal graph elements from an ASRSRecordBundle."""
        result = self.extract_from_incident_report(
            asrs_acn=bundle.report.asrs_acn,
            narrative_text=bundle.report.narrative or "",
            synopsis=bundle.report.synopsis,
            human_factors_hint=bundle.human_factors,
        )
        result.incident_reports = [bundle.report]
        if bundle.flight_phase:
            phase_lower = bundle.flight_phase.lower().strip()
            for code in FlightPhaseCode:
                if code.value.replace("_", " ") in phase_lower:
                    result.flight_phases.append(FlightPhase(adrep_phase=code))
                    break
        return result

    def extract_and_validate(
        self,
        result: ExtractionResult,
        source_text: str | None = None,
        rejection_log_path: Path | None = None,
    ) -> ExtractionValidationReport:
        """Run the neuro-symbolic SHACL validation gate on an ExtractionResult."""
        return self.ontology_manager.validate_extraction_result(
            result=result,
            source_text=source_text,
            rejection_log_path=rejection_log_path,
        )

    def _extract(
        self,
        source_id: str,
        source_type: DataSource,
        text: str,
        sections: list[tuple[str, str]] | None = None,
    ) -> ExtractionResult:
        """Route extraction to configured LLM or ontology-grounded local extractor."""
        provider = self.settings.llm.provider.lower()
        use_llm = provider in ("openai", "anthropic", "openai_compatible") and (
            self.settings.llm.api_key or self.settings.llm.base_url
        )

        if not use_llm:
            return self._extract_grounded_local(
                source_id=source_id,
                source_type=source_type,
                text=text,
                sections=sections,
            )

        try:
            user_prompt = self._build_extraction_prompt(text)
            raw_output = self._call_llm(user_prompt)
            if raw_output:
                parsed = json.loads(raw_output)
                result = self._parse_llm_output(parsed, source_id, source_type)
                self._ground_evidence_spans(result, text)
                logger.info(
                    f"LLM extracted {len(result.hfacs_factors)} HFACS factors, "
                    f"{len(result.occurrence_categories)} occurrences, "
                    f"{len(result.causal_triples)} causal triples"
                )
                return result
        except Exception as e:
            logger.warning(
                f"LLM extraction failed for {source_id} ({e}); falling back to local extractor"
            )

        return self._extract_grounded_local(
            source_id=source_id,
            source_type=source_type,
            text=text,
            sections=sections,
        )

    def _call_llm(self, user_prompt: str) -> str | None:
        """Call OpenAI-compatible or Anthropic client."""
        provider = self.settings.llm.provider.lower()
        if provider == "anthropic":
            resp = self.client.messages.create(
                model=self.settings.llm.model,
                max_tokens=self.settings.llm.max_tokens,
                temperature=self.settings.llm.temperature,
                system=self._get_system_prompt(),
                messages=[{"role": "user", "content": user_prompt}],
            )
            return str(resp.content[0].text) if resp.content else None

        response = self.client.chat.completions.create(
            model=self.settings.llm.model,
            messages=[
                {"role": "system", "content": self._get_system_prompt()},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.settings.llm.temperature,
            max_tokens=self.settings.llm.max_tokens,
            response_format={"type": "json_object"},
        )
        content = response.choices[0].message.content
        return str(content) if content else None

    def _extract_grounded_local(
        self,
        source_id: str,
        source_type: DataSource,
        text: str,
        sections: list[tuple[str, str]] | None = None,
    ) -> ExtractionResult:
        """Deterministic ontology-grounded extractor with exact span grounding."""
        result = ExtractionResult(
            source_id=source_id,
            source_type=source_type,
            model_used="ontology-grounded-local-v1",
        )
        if not text.strip():
            return result

        lowered = text.lower()

        # 1. Extract CICTT occurrence categories
        for cictt_code, keywords in CICTT_KEYWORD_RULES.items():
            if any(kw in lowered for kw in keywords):
                result.occurrence_categories.append(OccurrenceCategory(cictt_code=cictt_code))

        # 2. Extract ADREP flight phases
        for phase_code, keywords in FLIGHT_PHASE_KEYWORDS.items():
            if any(kw in lowered for kw in keywords):
                result.flight_phases.append(FlightPhase(adrep_phase=phase_code))

        # 3. Extract HFACS factors across tiers 1-4
        extracted_factors: list[HFACSFactor] = []
        factor_sentences: dict[HFACSCategory, str] = {}

        sentences = self._split_sentences(text)
        for cat, (level, label, keywords) in HFACS_CATALOG.items():
            matched_sentence = self._find_matching_sentence(sentences, keywords)
            if matched_sentence:
                extracted_factors.append(
                    HFACSFactor(
                        level=level,
                        code=cat,
                        label=label,
                        description=f"Matched evidence: {matched_sentence[:140]}",
                    )
                )
                factor_sentences[cat] = matched_sentence

        # Sort highest tier (Level 4) -> lowest tier (Level 1)
        extracted_factors.sort(key=lambda f: f.level.value, reverse=True)
        result.hfacs_factors = extracted_factors

        # 4. Build valid hierarchical ENABLES causal chains (higher level -> next lower level)
        levels_present = sorted({f.level.value for f in extracted_factors}, reverse=True)
        for idx in range(len(levels_present) - 1):
            upper_lvl = levels_present[idx]
            lower_lvl = levels_present[idx + 1]
            uppers = [f for f in extracted_factors if f.level.value == upper_lvl]
            lowers = [f for f in extracted_factors if f.level.value == lower_lvl]
            for u in uppers:
                for low in lowers:
                    result.causal_triples.append(
                        CausalTriple(
                            subject_type="HFACSFactor",
                            subject_id=u.code.value,
                            predicate="ENABLES",
                            object_type="HFACSFactor",
                            object_id=low.code.value,
                            confidence=0.82,
                        )
                    )

        # 5. Link lowest-tier HFACS factors (or all if flat) to CICTT occurrence categories
        if extracted_factors and result.occurrence_categories:
            lowest_lvl = min(f.level.value for f in extracted_factors)
            terminal_factors = [f for f in extracted_factors if f.level.value == lowest_lvl]
            for factor in terminal_factors:
                for occ in result.occurrence_categories:
                    result.causal_triples.append(
                        CausalTriple(
                            subject_type="HFACSFactor",
                            subject_id=factor.code.value,
                            predicate="CONTRIBUTED_TO",
                            object_type="OccurrenceCategory",
                            object_id=occ.cictt_code.value,
                            confidence=0.85,
                        )
                    )

        # 6. Extract verbatim EvidenceSpans and Claims grounded in sections/sentences
        section_map = sections or [("Narrative", text)]
        seen_quotes: set[str] = set()
        for sec_name, sec_text in section_map:
            if not sec_text or len(sec_text.strip()) < 10:
                continue
            for sent in self._split_sentences(sec_text)[:3]:
                clean_sent = sent.strip()
                if len(clean_sent) < 12 or clean_sent in seen_quotes:
                    continue
                seen_quotes.add(clean_sent)
                start = text.find(clean_sent)
                end = start + len(clean_sent) if start >= 0 else None
                span = EvidenceSpan(
                    source_doc_id=source_id,
                    section=sec_name,
                    verbatim_quote=clean_sent,
                    char_start=start if start >= 0 else None,
                    char_end=end,
                    source=source_type,
                )
                result.evidence_spans.append(span)
                result.claims.append(
                    Claim(
                        statement=clean_sent,
                        status=ClaimStatus.ACTIVE,
                        confidence=0.85 if sec_name == "Probable Cause" else 0.78,
                        source_investigation_id=(
                            source_id if source_type == DataSource.NTSB else None
                        ),
                    )
                )

        return result

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into clean sentences."""
        cleaned = " ".join(text.split())
        parts = re.split(r"(?<=[.!?])\s+", cleaned)
        return [p.strip() for p in parts if len(p.strip()) >= 10]

    @staticmethod
    def _find_matching_sentence(sentences: list[str], keywords: tuple[str, ...]) -> str | None:
        """Find first sentence containing any domain keyword."""
        for sent in sentences:
            low = sent.lower()
            if any(kw in low for kw in keywords):
                return sent
        return None

    @staticmethod
    def _ground_evidence_spans(result: ExtractionResult, source_text: str) -> None:
        """Compute char_start/char_end offsets for LLM-extracted EvidenceSpans."""
        for span in result.evidence_spans:
            if not span.verbatim_quote:
                continue
            idx = source_text.find(span.verbatim_quote)
            if idx >= 0:
                span.char_start = idx
                span.char_end = idx + len(span.verbatim_quote)

    def _get_system_prompt(self) -> str:
        """Build the system prompt with taxonomy codes."""
        cictt_codes = ", ".join(code.value for code in CICTTCode)
        return EXTRACTION_SYSTEM_PROMPT.format(cictt_codes=cictt_codes)

    def _build_extraction_prompt(self, text: str) -> str:
        """Build the user extraction prompt."""
        return f"""Analyze the following aviation safety text and extract structured knowledge.

Return a JSON object with the following fields:
- "occurrence_categories": list of CICTT codes found (e.g., ["LOC-I", "CFIT"])
- "hfacs_factors": list of objects with "code", "level", "label", "description"
- "causal_chains": list of objects with "from_code", "to_code" (HFACS enables links)
- "contributed_to": list of objects with "hfacs_code", "cictt_code"
- "claims": list of objects with "statement", "confidence", "evidence_quote"

TEXT:
{text}
"""

    def _parse_llm_output(
        self,
        parsed: dict[str, Any],
        source_id: str,
        source_type: DataSource,
    ) -> ExtractionResult:
        """Parse LLM JSON output into an ExtractionResult."""
        result = ExtractionResult(
            source_id=source_id,
            source_type=source_type,
            model_used=self.settings.llm.model,
        )

        for code_str in parsed.get("occurrence_categories", []):
            try:
                cictt_code = CICTTCode(code_str)
                result.occurrence_categories.append(OccurrenceCategory(cictt_code=cictt_code))
            except ValueError:
                logger.warning(f"Invalid CICTT code: {code_str}")

        for factor_data in parsed.get("hfacs_factors", []):
            try:
                hfacs_code = HFACSCategory(factor_data["code"])
                level = HFACSLevel(factor_data.get("level", 1))
                result.hfacs_factors.append(
                    HFACSFactor(
                        level=level,
                        code=hfacs_code,
                        label=factor_data.get("label", hfacs_code.name),
                        description=factor_data.get("description"),
                    )
                )
            except (ValueError, KeyError) as e:
                logger.warning(f"Invalid HFACS factor: {e}")

        for chain in parsed.get("causal_chains", []):
            result.causal_triples.append(
                CausalTriple(
                    subject_type="HFACSFactor",
                    subject_id=chain.get("from_code", ""),
                    predicate="ENABLES",
                    object_type="HFACSFactor",
                    object_id=chain.get("to_code", ""),
                )
            )

        for link in parsed.get("contributed_to", []):
            result.causal_triples.append(
                CausalTriple(
                    subject_type="HFACSFactor",
                    subject_id=link.get("hfacs_code", ""),
                    predicate="CONTRIBUTED_TO",
                    object_type="OccurrenceCategory",
                    object_id=link.get("cictt_code", ""),
                )
            )

        for claim_data in parsed.get("claims", []):
            evidence_quote = claim_data.get("evidence_quote", "")
            evidence = EvidenceSpan(
                source_doc_id=source_id,
                verbatim_quote=evidence_quote,
                source=source_type,
            )
            result.evidence_spans.append(evidence)

            claim = Claim(
                statement=claim_data.get("statement", ""),
                status=ClaimStatus.ACTIVE,
                confidence=claim_data.get("confidence", 0.5),
                source_investigation_id=(source_id if source_type == DataSource.NTSB else None),
            )
            result.claims.append(claim)

        return result
