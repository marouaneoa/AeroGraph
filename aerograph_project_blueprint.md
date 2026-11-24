# AeroGraph: Ontology-Grounded Aviation Safety Knowledge Graph & Graph-RAG

**Goal:** Build an open-source portfolio tool that transforms unstructured aviation crash investigations and near-miss incident reports into a validated causal Knowledge Graph, paired with a citation-grounded, fail-closed Graph-RAG query engine.

**Target Timeline:** 4 Months  
**Primary Domain:** Aviation Safety, Neuro-Symbolic AI, Ontologies, Knowledge Graphs, and Graph-RAG

---

## 1. Project Concept & Key Differentiators

Standard RAG pipelines struggle with aviation safety data because accident causality is **multi-hop**, **hierarchical** (spanning organizational, supervisory, cockpit, and mechanical factors), and **evidence-sensitive** (early hypotheses are often revised by black-box FDR/CVR or metallurgical findings).

**AeroGraph** addresses this with four core capabilities:
1. **Ontology-Grounded Extraction:** Instead of letting an LLM invent ad-hoc graph schemas, every extracted node and edge maps to standardized aviation taxonomies ([CICTT](https://www.icao.int/safety/AIG/cictt) and [HFACS](https://www.hfacs.com/hfacs-framework.html)).
2. **Neuro-Symbolic Validation:** Extracted causal triples are checked against SHACL / ontology rules before entering the graph (e.g., rejecting invalid causal directions or untyped occurrence codes).
3. **Cross-Dataset Causal Linking:** Connects near-miss precursors in [NASA ASRS](https://asrs.arc.nasa.gov/search/database.html) to fatal probable-cause chains in [NTSB CAROL](https://data.ntsb.gov/carol-main-public/).
4. **Fail-Closed Grounded Graph-RAG:** Combines vector search over narrative synopses with multi-hop graph traversal, enforcing span-level citations and explicit abstention when evidence is missing or contested.

---

## 2. Datasets & Official Sources

| Dataset | Coverage & Content | Format & Access | Official Link |
| :--- | :--- | :--- | :--- |
| **NTSB CAROL** | US civil aviation accidents & incidents (1962–present), probable causes, findings, safety recommendations | Web query, JSON/CSV export | [NTSB CAROL](https://data.ntsb.gov/carol-main-public/) |
| **NTSB Downloadable Datasets** | Bulk historical aviation investigation tables (Microsoft Access / CSV exports) | Bulk download | [NTSB AvData](https://data.ntsb.gov/avdata) |
| **ntsb-api (Community CLI)** | Python CLI and local proxy to query/download NTSB CAROL investigations as clean JSON | `pip` / GitHub | [Amineharrabi/NTSB_api](https://github.com/Amineharrabi/NTSB_api) |
| **NASA ASRS Database Online** | 2M+ voluntary, de-identified near-miss & incident narratives from pilots, ATC, and maintenance | Web query & batch export | [NASA ASRS DB](https://asrs.arc.nasa.gov/search/database.html) |
| **NASA ASRS Report Sets** | 30 pre-screened topic sets (50 records each in PDF) for rapid prototyping & benchmarking | Curated PDFs | [ASRS Report Sets](https://asrs.arc.nasa.gov/search/reportsets.html) |
| **BEA Safety Investigations** *(v2)* | Bilingual (French/English) commercial transport & general aviation investigation reports | PDF / web archive | [BEA Reports](https://bea.aero/en/safety-investigations/bea-commercial-transport-reports/) |

**Recommended MVP Scope:** Start with a focused slice—e.g., **2010–2025 Part 121/135 commercial and turboprop investigations** from NTSB plus **3–5 targeted NASA ASRS Report Sets** (e.g., Mode Confusion, Runway Incursions, Maintenance Human Factors)—before scaling to the full historical archive.

---

## 3. Domain Ontologies & Taxonomies

Anchoring the Knowledge Graph in established industry standards makes the project immediately credible to both AI engineers and domain experts:

- **CAST/ICAO Common Taxonomy Team (CICTT):** Standardized occurrence categories such as `LOC-I` (Loss of Control – Inflight), `CFIT` (Controlled Flight Into Terrain), `SCF-NP` (Non-Powerplant System/Component Failure), `RE` (Runway Excursion), and `RI` (Runway Incursion).  
  - Reference: [ICAO AIG CICTT](https://www.icao.int/safety/AIG/cictt) | [NTSB CICTT Occurrence Definitions (PDF)](https://www.ntsb.gov/safety/data/Documents/datafiles/OccurrenceCategoryDefinitions.pdf)
- **ICAO ADREP Taxonomy:** Standardized attributes for aircraft categories, flight phases, event descriptors, and propulsion types.  
  - Reference: [ICAO ADREP Taxonomy](https://www.icao.int/safety/AIG/taxonomy)
- **HFACS (Human Factors Analysis and Classification System):** A 4-tier causal hierarchy based on Reason's Swiss Cheese model:  
  1. *Organizational Influences* (resource management, climate, operational process)  
  2. *Unsafe Supervision* (inadequate supervision, planned inappropriate operations)  
  3. *Preconditions for Unsafe Acts* (fatigue, CRM failure, adverse mental/physiological states)  
  4. *Unsafe Acts* (decision errors, skill-based errors, perceptual errors, violations)  
  - Reference: [The HFACS Framework](https://www.hfacs.com/hfacs-framework.html)

---

## 4. Tools & Tech Stack

| Layer | Recommended Stack | Purpose |
| :--- | :--- | :--- |
| **Language & Core** | Python 3.11+, `pydantic`, `pandas` | Data pipelines, schema validation, structured LLM outputs |
| **Ingestion & Parsing** | `ntsb-api`, `pypdf` / `pdfplumber` | Pulling NTSB JSONs and parsing ASRS/BEA PDF reports |
| **Ontology & Validation** | `rdflib`, `pyshacl`, OWL/Turtle (`.ttl`) | Formal schema definition and neuro-symbolic constraint validation |
| **Knowledge Graph** | Neo4j Community Edition (`neo4j` driver + `neosemantics`) | Property graph storage, Cypher multi-hop traversal, native vector index |
| **Vector & Hybrid Search** | Neo4j Vector Index (or Qdrant) + `sentence-transformers` | Semantic retrieval over narrative chunks linked to graph nodes |
| **LLM & NLI Stack** | OpenAI / Anthropic API or local `vLLM` / `Ollama` (`Qwen2.5`), `DeBERTa-v3` NLI | Triple extraction, entity linking, entailment/contradiction checks |
| **Backend API** | FastAPI | Serving Graph-RAG queries, subgraph exports, and citation payloads |
| **Interactive Explorer UI** | React + Cytoscape.js (or Streamlit + `pyvis` for rapid MVP) | Visual causal-chain explorer with clickable NTSB/ASRS source citations |
| **Testing & DevOps** | Docker Compose, `pytest`, `ruff`, GitHub Actions | One-command reproducible local setup, CI linting, and benchmark tests |

---

## 5. Proposed Graph Schema (High-Level)

### Core Node Types
- `Investigation` (`ntsb_id`, `event_date`, `location`, `severity`, `probable_cause_text`, `report_url`)
- `IncidentReport` (`asrs_acn`, `date`, `synopsis`, `primary_problem`)
- `Aircraft` (`make`, `model`, `category`, `propulsion_type`)
- `FlightPhase` (`adrep_phase`: Takeoff, Cruise, Approach, Landing)
- `OccurrenceCategory` (`cictt_code`: e.g., `LOC-I`, `CFIT`, `SCF-NP`)
- `HFACSFactor` (`level`: 1–4, `code`, `label`)
- `Claim` (`statement`, `valid_from`, `valid_to`, `status`: active / superseded)
- `EvidenceSpan` (`source_doc_id`, `section`, `verbatim_quote`)

### Core Relationships
- `(Investigation)-[:INVOLVED_AIRCRAFT]->(Aircraft)`
- `(Investigation)-[:OCCURRED_IN_PHASE]->(FlightPhase)`
- `(Investigation)-[:CLASSIFIED_AS]->(OccurrenceCategory)`
- `(HFACSFactor)-[:ENABLES]->(HFACSFactor)` *(causal chain across HFACS tiers)*
- `(HFACSFactor)-[:CONTRIBUTED_TO]->(OccurrenceCategory)`
- `(IncidentReport)-[:PRECURSOR_FOR]->(OccurrenceCategory)` *(cross-dataset ASRS → NTSB link)*
- `(Claim)-[:SUPPORTED_BY]->(EvidenceSpan)`
- `(Claim)-[:SUPERSEDED_BY]->(Claim)` *(tracks preliminary vs. final docket revisions)*

---

## 6. Four-Month Roadmap

### Month 1: Data Ingestion & Ontology Design
- Set up the repository structure, Docker Compose (Neo4j + FastAPI), and Python environment.
- Ingest a clean, reproducible subset of NTSB CAROL records and NASA ASRS Report Sets.
- Author the unified OWL/Turtle ontology (`aerograph.ttl`) and SHACL validation shapes (`shapes.shacl`) combining CICTT and HFACS.

### Month 2: Neuro-Symbolic Extraction & KG Construction
- Build the LLM extraction pipeline using strict Pydantic schemas to map narratives into `HFACSFactor`, `OccurrenceCategory`, and `EvidenceSpan` nodes.
- Run `pyshacl` validation gates before Neo4j ingestion; log and inspect rejected triples to refine prompts and rules.
- Link ASRS near-miss narratives to NTSB occurrence categories via shared system/phase/HFACS signatures.

### Month 3: Hybrid Graph-RAG & Evaluation Benchmark
- Implement the hybrid retriever: vector similarity on narrative spans + 2-to-3-hop Cypher causal path expansion.
- Add citation enforcement and fail-closed abstention (if no supporting `EvidenceSpan` or conflicting claims exist, return an explicit abstention reason).
- Build a 50–100 question evaluation benchmark comparing **Naive Vector RAG** vs. **AeroGraph Graph-RAG** on multi-hop causal queries, citation precision, and hallucination rate.

### Month 4: Interactive UI, Polish & Open-Source Release
- Build a clean graph-explorer UI showing returned causal paths alongside original NTSB/ASRS quotes and links.
- Write comprehensive documentation: architecture diagrams, benchmark results table, reproducible `docker compose up` instructions, and a demo notebook.
- Publish the repository with clear licensing (MIT/Apache-2.0) and a technical blog post or walkthrough.

---

## 7. Portfolio Checklist (Definition of Done)

- [ ] One-command reproducible setup via `docker compose up`
- [ ] Versioned ontology (`.ttl`) and SHACL validation rules (`.shacl`) in `/ontology`
- [ ] Automated ingestion + extraction pipeline with unit tests (`pytest`)
- [ ] Quantitative Graph-RAG vs. Vector-RAG evaluation script and results table in `README.md`
- [ ] Interactive UI or CLI demo returning visual causal paths with primary source citations
