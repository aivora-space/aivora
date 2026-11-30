# G3.5 — Canonical Cohort Construction

## Objective

Construct a common experimental cohort using the canonical
extractor measurements and the verified exact-clean population.

## Methodology

Records are joined using original source_file and source_row
identities.

Original labels, exact fingerprints and group assignments
are preserved.

The primary cohort retains canonically compatible pairs
from the exact-clean population.

Normalized fingerprint intersections are reported separately.

The sensitivity cohort removes normalized intersections
using the train-then-validation-then-test precedence rule.

## Population accounting

| Split | Exact-clean | Primary | Sensitivity |
| --- | ---: | ---: | ---: |
| Train | 99991 | 92253 | 92253 |
| Validation | 10686 | 9579 | 9510 |
| Test | 10870 | 9497 | 9467 |
| Total | 121547 | 111329 | 111230 |

Canonical compatibility rejects 10218 exact-clean pairs.

The sensitivity policy excludes an additional 99 pairs
without modifying the primary cohort.

## Leakage verification

All cross-partition group, exact fingerprint, pair
fingerprint and source identity intersections are zero.

Primary normalized fingerprint intersections:

| Intersection | Shared fingerprints |
| --- | ---: |
| Train-validation | 10 |
| Train-test | 7 |
| Validation-test | 1 |

All evaluated sensitivity cohort intersections are zero.

## Historical comparison

Primary cohort membership is identical to the historical
validated population.

The canonical measurements differ in:

- 2315 token count occurrences.
- 2340 normalized fingerprint occurrences.
- 2311 pairs containing measurement differences.

The canonical sensitivity population contains six fewer
pairs than its historical counterpart.

These differences justify using canonical measurements
instead of historical lexical measurements.

## Sequence characteristics

The primary cohort contains 167 fragment occurrences
exceeding the 1024-token sequence limit.

These occurrences affect 165 pairs.

No fragment occurrences contain fewer than three tokens.

## Reproducibility

The cohort manifest records input and output fingerprints,
implementation identity, population accounting, leakage
statistics and historical comparison results.

Historical artifacts remain unchanged.

Generated dataset records and exclusion ledgers remain local.

The observed pipeline duration was 3.820366 seconds.

## Limitations

The primary population retains normalized fingerprint
intersections according to the predefined methodology.

The sensitivity population removes these intersections.

The absence of measured intersections does not establish
the absence of every possible form of semantic leakage.

Dataset permissions and independent human label review
remain unresolved requirements.

## Conclusion

Canonical cohort construction completed successfully.

The resulting cohorts are suitable for subsequent
representation extraction subject to dataset authorization.

The dataset has not been frozen.

Model training has not started.
