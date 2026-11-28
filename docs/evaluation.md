# Evaluation

The development set has 30 answerable and 20 unanswerable questions. The separate holdout has 10 answerable and 10 unanswerable questions. Both contain single-case prompts and out-of-scope requests. The ground truth pins case IDs, required excerpts, complete causal paths, and related report IDs where applicable.

| Metric | Dev TF-IDF | Dev graph | Holdout TF-IDF | Holdout graph |
| --- | ---: | ---: | ---: | ---: |
| Fully supported answers | 17/30 | 30/30 | 5/10 | 10/10 |
| Correct abstentions | 0/20 | 20/20 | 1/10 | 10/10 |
| Unsupported answers | 33/50 | 0/50 | 14/20 | 0/20 |
| Claim evidence recall | 63.6% | 100% | 54.5% | 100% |
| Exact citation provenance | 100% | 100% | 100% | 100% |
| Relevant citations | 42.0% | 100% | 31.6% | 100% |
| Whole-path recall | 0% | 100% | 0% | 100% |

`aerograph benchmark --json` includes the scored fields and cited IDs for each question. Both engines see the same normalized source texts and have the same maximum citation budget. The text baseline ranks excerpts with TF-IDF. The graph engine selects evidence by case and traverses curated assertions for path requests.

The scorer checks exact offsets against pinned text, expected evidence for each claim, and whole-path matches with the correct case and version. An answer to an unanswerable question counts as unsupported even if the excerpt is genuine. The holdout shares the corpus and supported query forms with the development set. It measures this release workflow and its abstention behavior over a small fixed question set.

### Examples

- An unknown investigation ID can share words with a real accident. The graph engine abstains even when the text baseline returns a real excerpt from a different case.
- A preliminary-only report can support a narrative request. A probable-cause request for the same case abstains until the corpus contains final findings.
- The runway-incursion path requires both annotated relationships from DCA23FA149. Mentioning a matching HFACS code is insufficient to score a complete path.
