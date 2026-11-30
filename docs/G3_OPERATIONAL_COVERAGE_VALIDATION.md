# G3.4 — Canonical Operational Coverage

## Objective

Evaluate canonical lexical and structural compatibility
over the original 130000 sampled candidate pairs.

No historical exclusions, deduplication or cohort
modifications were applied.

## Methodology

The evaluation uses EXTRACTOR-01 and ISOLATION-01.

Three independent supervised processes evaluate the
training, validation and test partitions.

The address space limit is 512 MiB per worker.
The communication deadline is two seconds.

Both fragments of every candidate pair are evaluated.

Original nullable pair identifiers are preserved.
Record identity is established using source_file
and source_row.

All 130000 record identities are globally unique.

## Results

| Split | Candidates | Compatible | Coverage |
| --- | ---: | ---: | ---: |
| Train | 100000 | 92253 | 92.2530% |
| Validation | 15000 | 13474 | 89.8267% |
| Test | 15000 | 13129 | 87.5267% |
| Total | 130000 | 118856 | 91.4277% |

The evaluation contains 260000 fragment occurrences.

Of these, 248108 are compatible, corresponding to
95.4262% fragment coverage.

The incompatible fragment occurrences consist of
11883 syntax failures and nine source size rejections.

No operational failures were observed.

## Operational accounting

| Metric | Observed |
| --- | ---: |
| Audit calls | 260000 |
| Actual Rust requests | 187259 |
| Research cache hits | 72732 |
| Local source size rejections | 9 |
| Workers started | 3 |
| Operational failures | 0 |
| Elapsed seconds | 22.68087 |

## Historical comparison

The aggregate compatible pair and fragment counts
match the historical auditor results.

Aggregate agreement does not establish individual
record parity or normalized fingerprint equivalence.

## Development correction

The initial execution incorrectly assumed that pair_id
was a mandatory unique identifier.

The original dataset contains nullable pair identifiers.

The corrected implementation preserves these values
and uses original source provenance for record identity.

The initial failure did not publish partial results.

## Reproducibility

The complete coverage report records input and output
fingerprints, implementation fingerprints, resource
configuration and split-level coverage statistics.

The generated Parquet files remain local.

The historical dataset artifacts remain unchanged.

## Limitations

Coverage depends on the sampled candidate population
and the configured operational policy.

The observed processing duration includes parallel
execution, caching and dataset orchestration.

It is not a production inference latency benchmark.

Class-dependent and split-dependent coverage differences
must be considered when interpreting experimental results.

Dataset permissions and human label review remain
separate requirements.

## Conclusion

The canonical operational coverage evaluation completed
successfully without observed resource or transport failures.

The results support progression to canonical cohort
construction and leakage analysis.

The final experimental dataset is not yet frozen.
Model training has not started.
