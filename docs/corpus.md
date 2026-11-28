# Corpus and provenance

The release corpus freezes public source text for 11 NTSB investigations and 60 NASA ASRS reports. The NTSB subset contains Part 121 and Part 135 operations from 2010–2025. The ASRS reports span runway incursions, maintenance, and aircraft upsets. The sample selection and source fingerprints are recorded in [verified_corpus.json](../data/samples/verified_corpus.json).

## Source selection

- Eight NTSB investigation pages contribute the published **What Happened** and **What We Found** sections. Two verified CAROL preliminary PDFs and one final PDF contribute page-level text. An official preliminary report is also stored for the Alaska Airlines 1282 case. [NTSB case DCA24MA063](https://www.ntsb.gov/investigations/Pages/DCA24MA063.aspx) · [Preliminary report](https://www.ntsb.gov/investigations/Documents/DCA24MA063%20Preliminary%20report.pdf)
- The selection excludes the Part 129 Asiana 214 and Air Canada 759 cases. ANC25FA035, DCA25LA190, DCA25LA185, and GAA25WA137 lacked a usable primary-source snapshot in this capture. The larger JSON files under `data/samples` are legacy parser fixtures, including curated summaries. [Asiana investigation](https://www.ntsb.gov/investigations/Pages/DCA13MA120.aspx) · [Air Canada investigation](https://www.ntsb.gov/investigations/Pages/DCA17IA148.aspx)
- The NASA excerpts come from the official report sets by matching the selected accession numbers. NASA describes the reports as voluntary, de-identified accounts whose details it does not verify. [Report Sets](https://asrs.arc.nasa.gov/search/reportsets.html) · [About ASRS data](https://asrs.arc.nasa.gov/search/dbol/aboutdata.html)

## Attribution

AeroGraph's MIT license covers the project's code and documentation. The corpus includes excerpts from NTSB and NASA ASRS publications with source attribution. NTSB places staff-authored material in the public domain and identifies separately copyrighted material in its publications. NASA publishes the voluntary ASRS narratives in its report sets alongside guidance for using them. [NTSB policies](https://www.ntsb.gov/about/policies/Pages/Policies.aspx) · [NASA ASRS Report Sets](https://asrs.arc.nasa.gov/search/reportsets.html)

## Verify a citation

The document version is the SHA-256 of the downloaded document bytes. Each normalized section also has a SHA-256. The text extractor collapses PDF and HTML presentation whitespace. Offsets are zero-based Unicode character positions in that normalized section, with an exclusive end. A page records where the selected section begins when a PDF location is available. Use the evidence endpoint for the exact pinned section even when a source page or rolling PDF has changed.

```text
GET /api/v1/evidence/{source_id}/{span_id}
```

The `char_start` and `char_end` slice from `section_text` must equal the returned quote. SHA-256 hashes fingerprint the snapshot and can be compared with an archived copy of the downloaded source.

## Taxonomy and annotations

The project implements 29 CICTT occurrences, 19 HFACS labels across four tiers, and a flight-phase subset. Examples of CICTT codes outside the current catalog include `MAC`, `FUEL`, and `RAMP`. CAROL terms that lack a mapping are reported in ingestion logs. For causal evidence, [causal_annotations.json](../data/samples/causal_annotations.json) contains the reviewed relationship, quoted text, and exact document version. The HFACS labels are project annotations on NTSB evidence. [NTSB occurrence categories](https://www.ntsb.gov/safety/data/Documents/datafiles/OccurrenceCategoryDefinitions.pdf)

## Reproduce or refresh the corpus

1. Download each URL in `verified_corpus.json` to its corresponding filename under a temporary directory. Use archived copies with matching document fingerprints to reproduce the pinned version.
2. Run `python scripts/freeze_corpus.py /path/to/downloads --retrieved-on YYYY-MM-DD` from an environment with the project installed.
3. Review added or changed text sections against the primary source. Re-review causal assertions against the new document checksum and refresh any affected benchmark expectations before releasing a new corpus.
4. Run `aerograph validate`, `aerograph build-graph`, and `aerograph benchmark`.
