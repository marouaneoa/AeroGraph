# Architecture

The release pipeline validates the pinned NTSB and ASRS corpus, publishes it to either backend, and uses one deterministic query engine for the CLI and API.

```mermaid
flowchart LR
    A[NTSB findings and NASA ASRS report sets] --> B[Versioned normalized source sections]
    B --> C[Exact claim and evidence span IDs]
    D[Reviewed HFACS annotations] --> C
    C --> E[OWL and SHACL validation]
    E --> F[Local JSON snapshot]
    E --> G[Neo4j knowledge graph]
    F --> H[Case-scoped evidence retrieval]
    G --> H
    H --> I[CLI and FastAPI explorer]
    H --> J[Evidence and path benchmark]
```

## Graph and query behavior

- **Source evidence.** Each `EvidenceSpan` carries a case ID, document checksum, source URL, section, optional PDF page, and exclusive character offsets. A claim has an explicit `SUPPORTED_BY` link to its exact text. The final version links to a superseded preliminary excerpt when that relationship is recorded.
- **Causal assertions.** Reviewed `ENABLES` and `CONTRIBUTED_TO` relationships carry an NTSB case ID, a document version, and supporting span IDs. Traversal joins edges within that pair. Neo4j executes the same bounded traversal in Cypher. Taxonomy nodes remain shared across cases.
- **Cross-source similarity.** `RELATED_REPORT` links store a text and taxonomy similarity score for a NASA ASRS report and an NTSB case. Returned ASRS excerpts are labeled as reporter accounts.
- **Publication.** Both backends build from the same validated dataset. Local publication replaces a JSON snapshot atomically. Neo4j replaces AeroGraph-owned nodes and edges in one transaction. An invalid or interrupted rebuild leaves the prior graph available.
- **Query.** The engine recognizes supported intents around one case. It emits exact excerpts or evidence-bound path labels and abstains when support is missing. A confidence value of 1.0 marks a result that passed those checks.
- **API.** `POST /api/v1/query` returns the answer, citations, related reports, and any reviewed paths. `GET /api/v1/evidence/{source_id}/{span_id}` returns the normalized section and locator data for a citation. `GET /api/v1/subgraph?center_id={id}` serves the Cytoscape.js explorer. `/health` reports API liveness and `/ready` checks the active graph.

The snapshot is sized for the portfolio corpus. Dense indexing, automatic entailment, larger CAROL imports, and BEA reports remain future work.
