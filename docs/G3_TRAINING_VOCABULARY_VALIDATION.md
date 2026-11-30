# G3.7 — Canonical Training Vocabulary

## Objective

Construct a deterministic training-only vocabulary
for the E10 sequence-based experimental model.

## Architecture

TOKENS-01 exposes complete canonical normalized token
sequences using the aivora-token-extractor executable.

Token bytes are serialized as lowercase hexadecimal.

Exact and normalized fingerprints are verified against
the canonical cohort measurements.

The supervised Python client enforces resource limits,
request deadlines and response validation.

## Vocabulary policy

The vocabulary capacity remains fixed at 128 slots.

PAD uses identifier zero.

UNK uses identifier one.

Learned token identifiers begin at two.

Tokens are ranked by descending occurrence frequency,
with ascending token bytes as the tie-breaking rule.

Repeated fragment occurrences contribute independently
to the training frequency distribution.

No sequence truncation is applied during vocabulary fitting.

Validation and test records are not used for fitting.

## Results

| Metric | Observed |
| --- | ---: |
| Training pairs | 92253 |
| Fragment occurrences | 184506 |
| Unique exact fragments | 24194 |
| Total token occurrences | 23238754 |
| Observed token types | 81 |
| Learned token types | 81 |
| Reserved slots | 2 |
| Unused slots | 45 |
| Unknown training tokens | 0 |
| Training occurrence coverage | 100% |

Learned identifiers occupy positions 2 through 82.

Positions 83 through 127 remain unassigned.

The fixed vocabulary capacity is retained for consistency
with the predefined experimental architecture.

## Operational results

| Metric | Observed |
| --- | ---: |
| Rust requests | 73347 |
| Research cache hits | 111159 |
| Cache evictions | 57961 |
| Operational failures | 0 |
| Elapsed seconds | 11.139128 |

The bounded research cache avoids repeated tokenization
without changing token occurrence frequencies.

The memory accounting limit is estimated and does not
represent measured resident memory consumption.

## Validation

The Rust extractor passed 14 tests in debug mode
and 14 tests in release mode.

Cargo check and Clippy completed successfully.

Python fixtures verify token identity, normalized
fingerprints, Unicode input and complete sequences.

Additional checks verify deterministic ranking,
vocabulary capacity and repeated occurrence accounting.

The original auditor, numerical extractor and Cargo.lock
remain unchanged.

## Reproducibility

The vocabulary manifest records training provenance,
implementation fingerprints, ranking policy, resource
constraints and output fingerprints.

The vocabulary and full frequency distribution remain local.

## Limitations

Complete training coverage does not imply complete
validation or test coverage.

Sequence encoding and mask semantics require subsequent
integration with the G2 representation implementation.

The AIVORA-VOCAB-01 format remains subject to G2
integration verification.

Dataset authorization and independent human label
review remain outstanding requirements.

## Conclusion

Training vocabulary construction completed successfully.

No model training has started.

The final experimental dataset has not been frozen.
