# AeroGraph: Ontology-Grounded Aviation Safety Knowledge Graph & Graph-RAG

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![Neo4j](https://img.shields.io/badge/Neo4j-5.x-green.svg)](https://neo4j.com/)

**AeroGraph** transforms unstructured aviation crash investigations and near-miss incident reports into a validated causal Knowledge Graph, paired with a citation-grounded, fail-closed Graph-RAG query engine.

## 🎯 Key Capabilities

1. **Ontology-Grounded Extraction** — Every extracted node and edge maps to standardized aviation taxonomies ([CICTT](https://www.icao.int/safety/AIG/cictt) and [HFACS](https://www.hfacs.com/hfacs-framework.html)).
2. **Neuro-Symbolic Validation** — Extracted causal triples are checked against SHACL/ontology rules before entering the graph.
3. **Cross-Dataset Causal Linking** — Connects near-miss precursors in [NASA ASRS](https://asrs.arc.nasa.gov/search/database.html) to fatal probable-cause chains in [NTSB CAROL](https://data.ntsb.gov/carol-main-public/).
4. **Fail-Closed Grounded Graph-RAG** — Combines vector search with multi-hop graph traversal, enforcing span-level citations and explicit abstention when evidence is missing.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    AeroGraph Pipeline                     │
├──────────────┬──────────────┬──────────────┬─────────────┤
│  Ingestion   │  Extraction  │  Validation  │  Graph-RAG  │
│              │              │              │             │
│ NTSB CAROL   │ LLM + Pydantic │ pyshacl   │ Hybrid      │
│ NASA ASRS    │ Schema-Bound │ OWL/SHACL    │ Retriever   │
│ BEA Reports  │ Extraction   │ Constraints  │ + Citations │
└──────┬───────┴──────┬───────┴──────┬───────┴──────┬──────┘
       │              │              │              │
       ▼              ▼              ▼              ▼
   Raw Data     Structured      Validated       Query
   Storage      Triples         Knowledge       Engine
                                Graph (Neo4j)   (FastAPI)
```

## 📊 Data Sources

| Dataset | Description |
|---------|-------------|
| **NTSB CAROL** | US civil aviation accidents & incidents (1962–present) |
| **NASA ASRS** | 2M+ voluntary near-miss & incident narratives |
| **BEA Reports** | French/English investigation reports |

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- Neo4j 5.x (included in Docker Compose)

### Setup

```bash
# Clone the repository
git clone https://github.com/marouaneoa/AeroGraph.git
cd AeroGraph

# Start services (Neo4j + API)
docker compose up -d

# Install Python dependencies
pip install -e ".[dev]"

# Run the ingestion pipeline
python -m aerograph.ingest

# Start the API server
python -m aerograph.api
```

### Running Tests

```bash
pytest tests/ -v
```

## 📁 Project Structure

```
AeroGraph/
├── aerograph/              # Main Python package
│   ├── api/                # FastAPI backend
│   ├── extraction/         # LLM extraction pipeline
│   ├── graph/              # Neo4j graph operations
│   ├── ingestion/          # Data ingestion (NTSB, ASRS, BEA)
│   ├── models/             # Pydantic schemas & domain models
│   ├── ontology/           # Ontology loading & SHACL validation
│   ├── rag/                # Graph-RAG retriever & query engine
│   └── utils/              # Shared utilities
├── ontology/               # OWL/Turtle ontology & SHACL shapes
├── data/                   # Data directory (raw & processed)
├── tests/                  # Test suite
├── notebooks/              # Jupyter demo notebooks
├── docker/                 # Docker configurations
├── .github/                # GitHub Actions CI/CD
└── docs/                   # Documentation
```

## 🔬 Graph Schema

### Core Node Types
- `Investigation` — NTSB accident/incident records
- `IncidentReport` — NASA ASRS near-miss narratives
- `Aircraft` — Aircraft involved in events
- `FlightPhase` — ADREP-standardized flight phases
- `OccurrenceCategory` — CICTT occurrence codes (LOC-I, CFIT, etc.)
- `HFACSFactor` — Human factors from the HFACS framework
- `Claim` — Extracted causal claims with temporal validity
- `EvidenceSpan` — Verbatim source quotes supporting claims

### Core Relationships
- `INVOLVED_AIRCRAFT`, `OCCURRED_IN_PHASE`, `CLASSIFIED_AS`
- `ENABLES` (causal chain across HFACS tiers)
- `CONTRIBUTED_TO`, `PRECURSOR_FOR` (cross-dataset linking)
- `SUPPORTED_BY`, `SUPERSEDED_BY` (evidence tracking)

## 📄 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

## 📖 References

- [CAST/ICAO CICTT](https://www.icao.int/safety/AIG/cictt) — Common Taxonomy Team
- [HFACS Framework](https://www.hfacs.com/hfacs-framework.html) — Human Factors Analysis
- [NTSB CAROL](https://data.ntsb.gov/carol-main-public/) — Investigation database
- [NASA ASRS](https://asrs.arc.nasa.gov/search/database.html) — Incident reporting system
