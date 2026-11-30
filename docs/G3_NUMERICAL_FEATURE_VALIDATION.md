# G3.6 — Canonical Numerical Feature Extraction

## Objective

Generate the canonical numerical representations required
by experiments E01 through E09.

## Architecture

FEATURES-01 is implemented by the independent
aivora-feature-extractor Rust executable.

The existing EXTRACTOR-01 audit executable is preserved.

Numerical computations are delegated to the canonical
aivora-lexical and aivora-ast libraries.

Python performs process supervision, response validation,
dataset orchestration and Parquet persistence.

## Feature contract

The numerical representation contains 22 float64 values.

F01 through F11 are canonical lexical features.

F12 through F22 are canonical structural features.

All feature values are finite and bounded between zero
and one.

Feature orientations and empty-distribution conventions
are preserved without modification.

Metadata and labels are excluded from model inputs.

## Dataset results

| Split | Primary pairs | Sensitivity pairs |
| --- | ---: | ---: |
| Train | 92253 | 92253 |
| Validation | 9579 | 9510 |
| Test | 9497 | 9467 |
| Total | 111329 | 111230 |

The primary representation contains 2449238 values.

The sensitivity representation contains 2447060 values.

Sensitivity features are selected directly from the
primary representation without additional Rust requests.

Cohort membership and original labels remain unchanged.

## Operational results

| Metric | Observed |
| --- | ---: |
| Rust requests | 111329 |
| Operational failures | 0 |
| Parallel workers | 3 |
| Memory limit per worker | 512 MiB |
| Stack limit | 8 MiB |
| Request deadline | 2 seconds |
| Elapsed seconds | 37.449131 |

No pair cache or automatic retries were employed.

## Validation

The Rust extractor passed 19 tests in debug mode
and 19 tests in release mode.

Cargo check and Clippy completed successfully.

Synthetic fixtures verify feature dimensions, ordering,
boundedness, symmetry and deterministic extraction.

The Python client rejects malformed response schemas,
incorrect fingerprints and invalid numerical values.

Transport tests cover deadlines, premature termination,
oversized responses and malformed response framing.

All six generated Parquet artifacts were verified
against their recorded SHA-256 fingerprints.

## Reproducibility

The feature manifest records binary and implementation
fingerprints, cohort provenance, numerical schema,
resource constraints and feature statistics.

Cargo.lock and the original audit executable are unchanged.

Dataset artifacts remain local and are not committed.

## Limitations

The observed extraction duration includes parallel
processing and dataset orchestration.

It is not a single-pair production inference benchmark.

The resource limits are configured constraints,
not measured peak resident memory consumption.

The extraction does not establish predictive performance.

The dataset remains unfrozen.

Dataset authorization and independent human label
review remain outstanding requirements.

## Conclusion

Canonical numerical representation extraction
completed successfully for the entire primary cohort.

The sensitivity representation reuses identical
numerical values for retained records.

No model training has started.
