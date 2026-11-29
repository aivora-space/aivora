# G1 - Structural Feature Extraction Validation

## 1. Objective

Implement and validate the canonical AST-01 structural representation
and the eleven structural features F12-F22 for the Aivora Sovereign
Engine.

## 2. Baseline

Development branch:

5-feature-extraction-structural

Baseline commit:

2165be5b636e2f456f9bf6c18cc870f763e2a787

The existing aivora-math, aivora-lexer and aivora-lexical
implementations were preserved.

## 3. Implementation

The aivora-ast library provides:

- Canonical feature schema.
- Typed error handling.
- Python syntax parsing without source execution.
- Arena-based canonical tree representation.
- Iterative structural projection.
- SHA-256 subtree fingerprints.
- Structural histograms and profiles.
- Validated numerical feature vectors.
- Public extraction interfaces.

The parser dependency is RustPython Parser 0.4.0.

The structural fingerprint dependency is sha2 0.10.9.

The production extraction implementation is written in Rust.

Python development utilities are used exclusively for generation
and independent validation.

## 4. Canonical specification

The AST-01 specification defines the structural projection rules,
feature identities, numerical conventions and resource limits.

The projection catalog contains:

- 76 projected structures, including the Module root.
- 258 classified upstream fields.
- 5 excluded upstream structures.
- 29 explicit operator labels.
- 9 normalized constant type labels.

The static traversal implementation is generated from
checksum-verified upstream RustPython AST definitions.

The generated traversal uses explicit variant matching and
preserves the canonical order of fields and children.

## 5. Structural feature schema

| ID | Feature |
|---|---|
| F12 | ast_node_cosine |
| F13 | ast_node_jaccard |
| F14 | ast_edge_cosine |
| F15 | ast_subtree_jaccard |
| F16 | ast_path_cosine |
| F17 | ast_depth_cosine |
| F18 | ast_node_difference |
| F19 | ast_max_depth_difference |
| F20 | ast_branch_cosine |
| F21 | ast_loop_cosine |
| F22 | ast_operator_cosine |

The representation contains eleven binary64 values.

The numerical payload occupies 88 bytes.

All feature values are finite and belong to the closed interval
from zero to one.

Nine features express similarity and two express distance.

The numerical operations are provided by aivora-math.

## 6. Structural validation

| Test category | Passed |
|---|---:|
| Feature schema | 7 |
| Python parser | 16 |
| Canonical tree | 10 |
| AST traversal | 18 |
| Structural fingerprints | 12 |
| Structural histograms | 8 |
| Structural profiles | 16 |
| Feature computation | 18 |
| Public extraction API | 16 |
| Independent analytical fixtures | 9 |
| Documentation tests | 1 |
| Total | 131 |

All structural library tests passed.

No structural library tests failed or were ignored.

## 7. Independent numerical validation

Eight synthetic source pairs were evaluated against an independent
Python implementation.

Reference trees were constructed manually without using RustPython
or the production Rust extractor.

The independent implementation calculated 88 reference feature
values.

Each pair was evaluated in both comparison directions, resulting
in 176 numerical comparisons.

All comparisons satisfied the absolute tolerance of 1e-12.

SHA-256 fingerprints were additionally validated against independently
constructed binary payloads using Python hashlib.

## 8. Workspace regression validation

| Build profile | Passed | Failed | Ignored |
|---|---:|---:|---:|
| Debug | 1136 | 0 | 2 |
| Release | 1136 | 0 | 2 |

The two ignored tests are pre-existing documentation examples
from the lexical baseline.

The structural implementation introduced 131 additional passing
tests relative to G0.

The existing libraries showed no test regressions.

## 9. Verification commands

All six verification commands completed successfully.

- cargo fmt --all -- --check
- cargo check --workspace --all-targets --locked --offline
- cargo test --workspace --locked --offline
- cargo clippy --workspace --all-targets --locked --offline -- -D warnings
- cargo test --release --workspace --locked --offline
- RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked --offline

Two unused workspace dependency warnings remain because the
representation integration layer has not yet been introduced.

All direct dependencies of aivora-ast are used.

## 10. Reproducibility

The following artifacts were regenerated and compared byte for byte:

- Canonical projection catalog.
- Formatted static traversal implementation.
- Independent analytical feature fixtures.

All three comparisons succeeded.

Artifact checksums, toolchain metadata, dependency information
and verification summaries are retained under docs/evidence/g1.

Offline compilation verifies dependency availability and does not
constitute proof of runtime network isolation.

## 11. Resource limits

The structural implementation enforces:

- Maximum source size: 65536 bytes.
- Maximum canonical node count: 65536.
- Maximum canonical depth: 256.

Source size is validated before syntax parsing.

Canonical node and depth limits are enforced during projection.

Structural fingerprints are computed without recursive traversal
of the canonical arena.

These restrictions do not provide a complete bound on parser
execution time or memory consumption.

## 12. Known limitations

The parser is not isolated within a supervised worker process.

Hard execution timeouts and external memory limits remain pending.

Some memory allocations are not represented as recoverable
typed allocation errors.

The analytical fixtures do not exhaustively exercise every
upstream AST variant.

Manually constructed canonical trees may contain labels outside
the AST-01 catalog.

Representational similarity does not establish semantic equivalence
or prove plagiarism.

Dataset coverage, model training, predictive evaluation and
operational benchmarking have not been performed during G1.

## 13. Conclusion

The AST-01 structural extraction implementation satisfies the
functional and numerical verification criteria exercised during G1.

The lexical and structural extraction libraries provide the
twenty-two handcrafted numerical features required by the
planned experimental architecture.

Model-specific representation integration is the next engineering
stage.

This checkpoint does not constitute production security
certification or experimental model validation.
