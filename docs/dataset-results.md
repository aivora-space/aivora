# Dataset characterization — recorded results

These are descriptive results from the versioned reports at checkpoint `b0122f6`, not independent reruns or predictive metrics. All rates use explicit denominators.

| Split | Candidates | Exact-cleaned | Parser/lexer accepted | Sensitivity | Class 0 primary | Class 1 primary |
|---|---:|---:|---:|---:|---:|---:|
| Train | 100,000 | 99,991 | 92,253 | 92,253 | 45,970 | 46,283 |
| Validation | 15,000 | 10,686 | 9,579 | 9,516 | 4,774 | 4,805 |
| Test | 15,000 | 10,870 | 9,497 | 9,467 | 4,694 | 4,803 |
| Total | 130,000 | 121,547 | 111,329 | 111,236 | 55,438 | 55,891 |

Exact cleaning excluded 8,453 pairs: 9 oversized, 8,441 historical overlaps, 3 cross-split overlaps. No conflicting labels or duplicate pair exclusions were recorded. Syntax validation excluded 10,218 pairs and recorded 10,897 invalid-syntax fragment occurrences. No lexical rejection or technical failure was recorded in the completed run. The primary cohort retains 85.64% of original candidates and 91.59% of exact-cleaned pairs. Candidate-to-primary retention is 92.253%, 63.86% and 63.31% for train, validation and test, respectively; conditional parser/lexer retention is 92.26%, 89.64% and 87.37%. Candidate-to-primary retention measures the entire selection pipeline, not standalone operational inference coverage.

| Split | Groups | Unique exact snippets | Unique normalized snippets | Token P50 / P95 / P99 / max | Byte P50 / P95 / P99 / max |
|---|---:|---:|---:|---|---|
| Train | 168 | 24,194 | 22,668 | 88 / 342 / 571 / 1456 | 241 / 1173 / 2202 / 24495 |
| Validation | 36 | 4,291 | 4,085 | 95 / 334.3 / 520 / 828 | 267 / 1212 / 2045.43 / 8989 |
| Test | 36 | 4,207 | 3,998 | 104 / 314 / 458 / 1247 | 285 / 1092 / 1690.56 / 7145 |

Percentiles are computed over snippet occurrences using NumPy's default linear interpolation in stage 06; stage 04 used nearest rank. Do not mix estimators without identifying them. There are 32,692 distinct exact snippets across primary splits because exact intersections are zero. Group occurrence frequency (min/median/max): train 575/1149/1266, validation 308/535.5/695, test 320/539/686. These are occurrence counts, not independent observations. Stage 08 reports syntax rejection by maximum snippet byte length of each pair; its buckets are disjoint intervals, despite `le_` names. For example, test rejection in the 1–256 byte bucket is 599/3408 (17.58%), compared with 3006/34942 (8.60%) in train. This is descriptive selection bias evidence, not a causal explanation.

## Leakage

| Comparison | Shared groups | Shared exact snippets | Shared pair hashes | Shared normalized hashes | Affected pairs (first/second) |
|---|---:|---:|---:|---:|---:|
| Train/validation | 0 | 0 | 0 | 9 | 137/63 |
| Train/test | 0 | 0 | 0 | 7 | 93/30 |
| Validation/test | 0 | 0 | 0 | 1 | 6/5 |

Pairwise counts are not necessarily additive. The sensitivity cohort removes 63 validation and 30 test pairs (93 total, 0.084% of primary) and has zero normalized intersections. Historical exact overlap after stage 04: train 3,877 distinct snippets; validation and test zero. This does not demonstrate absence of near-duplicates or historical normalized overlap.

## CNN input-length characterization

For the planned 1,024-token cap, 167 of 222,658 snippet occurrences exceed the cap (162 train, 0 validation, 5 test), affecting 165 of 111,329 pairs. No occurrence has fewer than three tokens. These are pre-encoding statistics; the vocabulary, truncation seam mask and CNN training have not been implemented or validated by these reports.

## Auditor throughput

The recorded full validation run took 6.126588 seconds for 121,547 pairs (approximately 19,840 pairs/s). Of 243,094 snippet occurrences, 34,341 triggered Rust requests and 208,753 were cache hits (85.87%). The measured time includes the validation pipeline and cached reuse; it is not a native inference latency benchmark. The recorded terminal output reports 19 passing Rust unit tests. Synthetic and pilot runs were reported in the development session, but their standalone logs are not versioned in this archive. No hardware-controlled repetitions, tail latency or predictive performance can be inferred.

## Sources

`data-cleaning/reports/{raw_audit,candidate_manifest}.json`, `cleaning_v1/cleaning_manifest.json`, `cleaning_v1/leakage_report.json`, and `validation_v2/{validation_manifest,leakage_report,sensitivity_report,dataset_statistics,label_audit_manifest,dataset_checkpoint}.json` under the same reports directory.

## Dataset Integrity Verification

An independent integrity verification procedure was executed
following the construction of the provisional experimental cohorts.

All 89 SHA-256 and row-count consistency checks passed successfully.

The verification covered the original PoolC artifacts, candidate
partitions, intermediate cleaning outputs, primary and sensitivity
cohorts, exclusion logs, experimental reports, Rust dependency lockfile,
and the preserved V1 baseline.

The initial execution reported four baseline verification failures
caused by duplicated directory prefixes in the verification script.
After correcting path resolution, all four baseline checks passed
independently and the complete verification procedure succeeded.

These results support artifact integrity and preprocessing traceability.
They do not constitute independent reproduction of the preprocessing
pipeline or proof of semantic correctness.

### Evidence

- Verification script: `data-cleaning/scripts/11_verify_integrity.py`
- Verification report: `data-cleaning/reports/validation_v2/integrity_report.json`
- Total checks: 89
- Passed checks: 89
- Failed checks: 0

## Lexical and Syntactic Operational Coverage

### Objective

Operational coverage was measured independently of experimental
retention to distinguish technical compatibility from exclusions
introduced by the experimental preprocessing protocol.

### Methodology

All 130,000 originally sampled candidate pairs were evaluated using
the preserved V1 lexical representation and RustPython Parser 0.4.0.

A pair was considered supported only when both source fragments
satisfied the lexical and syntactic validation requirements.

Historical exclusions, deduplication, and leakage prevention rules
were not applied during this measurement.

The auditor was executed with a 65,536-byte source size limit,
a 512 MiB virtual memory limit, and a two-second communication timeout.

### Results

| Partition | Candidates | Supported | Unsupported | Coverage |
|---|---:|---:|---:|---:|
| Training | 100,000 | 92,253 | 7,747 | 92.25% |
| Validation | 15,000 | 13,474 | 1,526 | 89.83% |
| Test | 15,000 | 13,129 | 1,871 | 87.53% |
| Total | 130,000 | 118,856 | 11,144 | 91.43% |

A total of 248,108 out of 260,000 fragment occurrences passed
validation, corresponding to 95.43% fragment-level coverage.

Among the 11,892 unsupported fragment occurrences, 11,883 were
rejected because of invalid syntax and nine exceeded the source
size limit.

### Class-Conditional Coverage

| Partition | Negative Class | Positive Class |
|---|---:|---:|
| Training | 91.94% | 92.57% |
| Validation | 89.73% | 89.92% |
| Test | 86.28% | 88.77% |
| Overall | 91.03% | 91.82% |

The overall negative-class coverage corresponds to 59,171 supported
pairs out of 65,000 candidates. The positive-class coverage corresponds
to 59,685 supported pairs out of 65,000 candidates.

The observed class-conditional differences indicate that technical
compatibility may introduce selection bias.

### Interpretation

The provisional primary cohort contains 111,329 pairs, whereas
118,856 original candidate pairs satisfy the technical validation
requirements.

The difference of 7,527 supported pairs results from experimental
exclusions rather than lexical or syntactic incompatibility.

The observed operational coverage of 91.43% must therefore be
distinguished from the experimental retention rate of 85.64%.

### Limitations

These measurements characterize the sampled candidates rather than
the entire PoolC dataset or the general population of Python programs.

Syntactic compatibility does not establish semantic correctness,
functional equivalence, or plagiarism.

The reported coverage does not constitute structural extraction
coverage, predictive accuracy, or end-to-end inference coverage.

No classification was assigned to unsupported pairs.

### Reproducibility

- Script: `data-cleaning/scripts/12_measure_operational_coverage.py`
- Report: `data-cleaning/reports/validation_v2/operational_coverage_report.json`
- Parser: RustPython Parser 0.4.0
- Observed execution time: 9.047908 seconds
- Experimental cohorts modified: No
