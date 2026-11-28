# AeroGraph

AeroGraph is a portfolio demonstration of an ontology-grounded aviation safety knowledge graph. It serves verified NTSB excerpts, reviewed HFACS causal paths, and links to similar NASA ASRS reports. Each answer includes source evidence. Questions outside the supported case scope return an abstention reason.

## Run the explorer

With Docker and Compose v2 installed:

```bash
docker compose up --build
```

Open [the explorer](http://localhost:8000/explorer) or [the API reference](http://localhost:8000/docs). Compose starts Neo4j, validates and loads the pinned corpus, then starts the API. The demo works offline after the images are built. No LLM API keys are required. Set `NEO4J_PASSWORD` in an optional `.env` to override the local development password.

Try these questions in the explorer:

- `What caused DCA24MA063?`
- `Show reviewed causal paths for DCA23FA149.`
- `List related ASRS reports for DCA23FA149.`
- `Compare preliminary and final reports for DCA24MA063.`
- `What did ASRS 2093064 report?`
- `What caused DCA99MA999?`

Questions use one explicit NTSB investigation ID or ASRS accession number. The release supports findings, event narratives, reviewed HFACS paths, similar ASRS reports, and linked preliminary and final excerpts. A missing final finding, missing reviewed path, or unresolved conflict produces an abstention.

## Run locally without Docker

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
export GRAPH_BACKEND=local

aerograph validate
aerograph build-graph
aerograph query "Show reviewed causal paths for DCA23FA149."
aerograph benchmark
python -m aerograph.api
```

`GRAPH_BACKEND=neo4j` requires a reachable Neo4j instance. Set `NEO4J_URI`, `NEO4J_USER`, and `NEO4J_PASSWORD` for that instance. The default `auto` uses Neo4j when reachable and otherwise uses a local JSON snapshot. Set `AEROGRAPH_DATA_DIR` to control working data and snapshot locations.

`aerograph build-graph` atomically replaces the active AeroGraph corpus with the validated selection. Use `--source ntsb` and `--start-year` or `--end-year` for a narrower graph. The years apply to NTSB events. The API's `POST /api/v1/ingest/trigger` uses the same build flow and keeps the active backend.

`aerograph ingest` exercises the research parsers and legacy fixtures. The release graph uses the pinned corpus described in [Corpus and provenance](docs/corpus.md).

## Evaluation

The 50 development questions and separate 20 holdout questions use the same pinned corpus for both engines. The holdout checks supported single-case requests and abstentions. It includes rephrasings and shares source documents with the development set. The results measure the documented demo scope.

| Holdout metric | TF-IDF text-only | AeroGraph Graph-RAG |
| --- | ---: | ---: |
| Fully supported answerable questions | 5/10 | 10/10 |
| Correct abstentions | 1/10 | 10/10 |
| Unsupported answers | 14/20 | 0/20 |
| Exact citation provenance | 100% | 100% |
| Relevant citations | 31.6% | 100% |
| Whole-path recall | 0% | 100% |

Run `aerograph benchmark --split holdout --json` for per-question results. See the [evaluation report](docs/evaluation.md) for scenarios and a scoring guide.

## Development

```bash
ruff check aerograph tests scripts
ruff format --check aerograph tests scripts
mypy aerograph --ignore-missing-imports
pytest -m "not integration"
```

Set `TEST_NEO4J_URI` to a disposable instance and run `pytest -m integration` to test parity and transaction rollback. CI also exercises a fresh Compose startup.

- [Architecture](docs/architecture.md)
- [Corpus and provenance](docs/corpus.md)
- [Demo walkthrough](docs/walkthrough.md)
- [Runnable notebook](notebooks/aerograph_demo.ipynb)
- [MIT license](LICENSE)
