# AeroGraph: Ontology-Grounded Aviation Safety Knowledge Graph & Graph-RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Neo4j](https://img.shields.io/badge/Neo4j-5.x-green.svg)](https://neo4j.com/)

**AeroGraph** transforms unstructured aviation crash investigations and near-miss incident reports into a validated causal Knowledge Graph, paired with a citation-grounded, fail-closed Graph-RAG query engine.

## Key Capabilities

1. **Ontology-Grounded Extraction** — Every extracted node and edge maps to standardized aviation taxonomies ([CICTT](https://www.icao.int/safety/AIG/cictt), [ICAO ADREP](https://www.icao.int/safety/AIG/taxonomy), and [HFACS](https://www.hfacs.com/hfacs-framework.html)).
2. **Neuro-Symbolic Validation** — Extracted causal triples are checked against OWL/SHACL rules (including SHACL-SPARQL causal direction checks) before entering the graph.
3. **Cross-Dataset Causal Linking** — Connects near-miss precursors in [NASA ASRS](https://asrs.arc.nasa.gov/search/database.html) to probable-cause chains in [NTSB CAROL](https://data.ntsb.gov/carol-main-public/).
4. **Fail-Closed Grounded Graph-RAG** — Combines vector search with multi-hop causal traversal, enforcing span-level verbatim citations and explicit abstention when evidence is missing or contested.

## Architecture

```
+-------------------------------------------------------------+
|                     AeroGraph Pipeline                      |
+---------------+---------------+---------------+-------------+
|   Ingestion   |  Extraction   |  Validation   |  Graph-RAG  |
|               |               |               |             |
| NTSB CAROL    | LLM / Grounded| pyshacl +     | Hybrid      |
| NASA ASRS PDF | Schema-Bound  | SHACL-SPARQL  | Retriever   |
| Curated JSON  | Extraction    | Constraints   | + Citations |
+-------+-------+-------+-------+-------+-------+------+------+
        |               |               |              |
        v               v               v              v
    Raw / Sample    Structured      Validated       Query
    Datasets        Triples         Knowledge       Engine
                                    Graph (Neo4j    (FastAPI)
                                    / Local Store)
```

## Data Sources

| Dataset | Description |
|---------|-------------|
| **NTSB CAROL** | US civil aviation accidents & incidents (1962–present), `FileExport` JSON/CSV |
| **NASA ASRS** | Voluntary near-miss & incident narratives and curated Report Set PDFs |
| **BEA Reports** | French/English investigation reports *(planned for v2)* |

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose (optional, for running Neo4j 5 Community + containerized API)

### Setup

```bash
# Clone the repository
git clone https://github.com/marouaneoa/AeroGraph.git
cd AeroGraph

# Create a virtual environment and install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Optional: start Neo4j + API via Docker Compose
docker compose up -d
```

### CLI Pipeline Commands

```bash
# 1. Ingest NTSB & ASRS sample datasets (add --fetch-remote for live downloads)
python -m aerograph ingest all

# 2. Validate extracted records against OWL ontology and SHACL shapes
python -m aerograph validate

# 3. Build and populate the Knowledge Graph (Neo4j if available, else local JSON store)
python -m aerograph build-graph

# 4. Run a fail-closed Graph-RAG query
python -m aerograph query "What HFACS factors contributed to DCA24MA063?"

# 5. Run the 50-question evaluation benchmark
python -m aerograph benchmark

# 6. Start the FastAPI server
python -m aerograph.api
```

### Running Tests & Checks

```bash
pytest tests/ -v
ruff check aerograph/ tests/
mypy aerograph/ --ignore-missing-imports
```

## Benchmark Results (50-Question QA Evaluation)

Measured locally on the curated 35 NTSB + 60 NASA ASRS dataset (`python -m aerograph benchmark`):

| Metric (50-Question Benchmark) | Naive Vector RAG | AeroGraph Graph-RAG |
| :--- | :---: | :---: |
| **Answer Keyword Recall** | 71.0% | 86.2% |
| **Multi-Hop Causal Recall** | 45.5% | 88.6% |
| **Citation Precision** | 43.8% | 58.4% |
| **Hallucination / Unsupported Rate** | 30.0% | 18.0% |
| **Fail-Closed Abstention Accuracy** | 0.0% | 40.0% |

## Project Structure

```
AeroGraph/
├── aerograph/              # Main Python package
│   ├── api/                # FastAPI backend
│   ├── evaluation/         # Benchmark suite (Graph-RAG vs Naive Vector RAG)
│   ├── extraction/         # LLM & ontology-grounded extraction pipeline
│   ├── graph/              # Neo4j & local graph backends + cross-dataset linker
│   ├── ingestion/          # Data ingestion (NTSB CAROL, NASA ASRS PDF/CSV)
│   ├── models/             # Pydantic schemas & domain models
│   ├── ontology/           # OWL/Turtle loading & SHACL validation gate
│   ├── rag/                # Hybrid Graph-RAG retriever & query engine
│   └── utils/              # Shared utilities
├── ontology/               # OWL/Turtle ontology & SHACL shapes
├── data/                   # Raw, processed, curated samples, and benchmark data
├── tests/                  # Unit & API test suite (pytest)
├── notebooks/              # Demo notebooks (planned)
├── docker/                 # Docker configurations
├── .github/                # GitHub Actions CI/CD
└── docs/                   # Architecture documentation (planned)
```

## Graph Schema

### Core Node Types
- `Investigation` — NTSB accident/incident records
- `IncidentReport` — NASA ASRS near-miss narratives
- `Aircraft` — Aircraft involved in events
- `FlightPhase` — ADREP-standardized flight phases
- `OccurrenceCategory` — CICTT occurrence codes (`LOC-I`, `CFIT`, `SCF-NP`, `RI`, `RE`, etc.)
- `HFACSFactor` — Human factors across 4 tiers from the HFACS framework
- `Claim` — Extracted causal claims with temporal validity (`active`, `superseded`)
- `EvidenceSpan` — Verbatim source quotes with character offsets supporting claims

### Core Relationships
- `INVOLVED_AIRCRAFT`, `OCCURRED_IN_PHASE`, `CLASSIFIED_AS`, `HAS_CLAIM`, `EXHIBITS_FACTOR`
- `ENABLES` (hierarchical causal chain from higher to lower HFACS tiers)
- `CONTRIBUTED_TO`, `PRECURSOR_FOR` (cross-dataset ASRS to NTSB linking)
- `SUPPORTED_BY`, `SUPERSEDED_BY` (verbatim evidence & docket revision tracking)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## References

- [CAST/ICAO CICTT](https://www.icao.int/safety/AIG/cictt) — Common Taxonomy Team
- [HFACS Framework](https://www.hfacs.com/hfacs-framework.html) — Human Factors Analysis
- [NTSB CAROL](https://data.ntsb.gov/carol-main-public/) — Investigation database
- [NASA ASRS](https://asrs.arc.nasa.gov/search/database.html) — Incident reporting system
