"""LLM-based extraction pipeline for structured knowledge extraction.

Uses an LLM with strict Pydantic schemas to extract structured causal
knowledge from NTSB/ASRS narrative text, mapping entities and relationships
to CICTT and HFACS taxonomies.
"""

from __future__ import annotations

import json
from typing import Any

from aerograph.config import get_settings
from aerograph.models.domain import (
    CausalTriple,
    CICTTCode,
    Claim,
    ClaimStatus,
    DataSource,
    EvidenceSpan,
    ExtractionResult,
    HFACSCategory,
    HFACSFactor,
    HFACSLevel,
    OccurrenceCategory,
)
from aerograph.utils.logging import get_logger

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
   (organizational → supervisory → preconditions → unsafe acts)
6. NEVER invent or hallucinate information not present in the source text
"""


class ExtractionPipeline:
    """LLM-based extraction pipeline for aviation safety knowledge.

    Processes narrative text from NTSB and ASRS reports to extract
    structured knowledge graphs grounded in CICTT and HFACS taxonomies.
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self._client: Any = None

    @property
    def client(self) -> Any:
        """Lazy-load the LLM client."""
        if self._client is None:
            if self.settings.llm.provider == "openai":
                try:
                    from openai import OpenAI

                    self._client = OpenAI(api_key=self.settings.llm.api_key)
                except ImportError as exc:
                    raise ImportError("openai package required: pip install openai") from exc
            else:
                raise ValueError(f"Unsupported LLM provider: {self.settings.llm.provider}")
        return self._client

    def extract_from_investigation(
        self,
        ntsb_id: str,
        narrative_text: str,
        probable_cause: str | None = None,
    ) -> ExtractionResult:
        """Extract structured knowledge from an NTSB investigation narrative.

        Args:
            ntsb_id: NTSB investigation identifier.
            narrative_text: Full narrative text of the investigation.
            probable_cause: Optional probable cause text.

        Returns:
            ExtractionResult with all extracted nodes and relationships.
        """
        logger.info(f"Extracting from NTSB investigation {ntsb_id}")

        combined_text = narrative_text
        if probable_cause:
            combined_text += f"\n\nProbable Cause: {probable_cause}"

        return self._extract(
            source_id=ntsb_id,
            source_type=DataSource.NTSB,
            text=combined_text,
        )

    def extract_from_incident_report(
        self,
        asrs_acn: str,
        narrative_text: str,
        synopsis: str | None = None,
    ) -> ExtractionResult:
        """Extract structured knowledge from an ASRS incident report.

        Args:
            asrs_acn: ASRS Accession Number.
            narrative_text: Full narrative text.
            synopsis: Optional synopsis.

        Returns:
            ExtractionResult with all extracted nodes and relationships.
        """
        logger.info(f"Extracting from ASRS report {asrs_acn}")

        combined_text = narrative_text
        if synopsis:
            combined_text = f"Synopsis: {synopsis}\n\n{combined_text}"

        return self._extract(
            source_id=asrs_acn,
            source_type=DataSource.ASRS,
            text=combined_text,
        )

    def _extract(
        self,
        source_id: str,
        source_type: DataSource,
        text: str,
    ) -> ExtractionResult:
        """Core extraction logic using LLM with structured output.

        Args:
            source_id: Source document identifier.
            source_type: Source dataset type.
            text: Text to extract from.

        Returns:
            ExtractionResult with extracted knowledge.
        """
        result = ExtractionResult(
            source_id=source_id,
            source_type=source_type,
            model_used=self.settings.llm.model,
        )

        try:
            # Build the extraction prompt
            user_prompt = self._build_extraction_prompt(text)

            # Call the LLM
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

            # Parse the structured response
            raw_output = response.choices[0].message.content
            if raw_output:
                parsed = json.loads(raw_output)
                result = self._parse_llm_output(parsed, source_id, source_type)

            logger.info(
                f"Extracted {len(result.hfacs_factors)} HFACS factors, "
                f"{len(result.occurrence_categories)} occurrences, "
                f"{len(result.causal_triples)} causal triples"
            )

        except Exception as e:
            logger.error(f"Extraction failed for {source_id}: {e}")

        return result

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

        # Parse occurrence categories
        for code_str in parsed.get("occurrence_categories", []):
            try:
                cictt_code = CICTTCode(code_str)
                result.occurrence_categories.append(OccurrenceCategory(cictt_code=cictt_code))
            except ValueError:
                logger.warning(f"Invalid CICTT code: {code_str}")

        # Parse HFACS factors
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

        # Parse causal chains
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

        # Parse contributed_to links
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

        # Parse claims with evidence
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
                source_investigation_id=source_id,
            )
            result.claims.append(claim)

        return result
