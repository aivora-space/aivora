# G0 - Existing Source Baseline Validation

## Objective

Establish a verified and reproducible baseline of the Aivora Sovereign Engine before implementing structural feature extraction and native model inference.

## Source Provenance

- Repository: alvorai-group/alvoraI-ml
- Branch: 2-feature-extraction-lexical
- Upstream baseline: 3cbf18c70482732fe58d443a4c8a9b0c664c3810
- Validation date: 2026-11-29
- Workspace version: 0.1.0

## Build Environment

- Platform: Ubuntu under WSL2
- Architecture: x86_64-unknown-linux-gnu
- Rust compiler: 1.100.1
- Compiler commit: 20ddd01716a87c0fcf06ae4752d85a4abc15bcdf
- Cargo: 1.100.1
- LLVM: 23.1.5
- Rust edition: 2024
- Workspace resolver: 3

## Canonical Lexical Configuration

- Specification: LEX-01
- Specification ID: aivora-lexical-2026-11-29
- Unicode dependency: unicode-ident =1.0.27
- Unicode version: 18.0.0
- Maximum source size: 65536 bytes
- Feature count: 11
- Numerical type: f64
- Feature payload: 88 bytes
- Analytical tolerance: 1e-12

## Corrective Changes

1. The lexer now inherits the exact Unicode dependency requirement from the workspace.
2. A redundant must_use attribute was removed from LexicalFeature::iter to resolve clippy::double_must_use.
3. Five public API integration tests were introduced.
4. A workspace-local .gitignore excludes generated artifacts.

The original feature extraction algorithms and mathematical computations remain unchanged.

## Verification Results

| Verification | Status |
|---|---|
| Formatting | PASS |
| Workspace compilation | PASS |
| Debug testing | PASS |
| Strict Clippy | PASS |
| Release testing | PASS |
| Offline testing | PASS |
| Strict Rustdoc | PASS |

## Test Inventory

| Component | Passed | Failed | Ignored |
|---|---:|---:|---:|
| Mathematical unit tests | 51 | 0 | 0 |
| Lexer unit tests | 260 | 0 | 0 |
| Lexical unit tests | 578 | 0 | 0 |
| Integration tests | 5 | 0 | 0 |
| Documentation tests | 111 | 0 | 2 |
| Total | 1005 | 0 | 2 |

The final debug and release suites produced identical outcome counts.

## Dependency Integrity

The workspace contains three internal libraries and one external dependency.

Cargo.lock SHA-256:

4593330e7defddab895f6448ad46e7eb30756f641727369794e46375a1184047

The lockfile remained unchanged during validation.

## Known Limitations

The unused aivora-lexical workspace dependency warning is retained for future integration.

Two documentation examples remain explicitly ignored. The quick-start example is independently validated by an integration test. The other example contains illustrative API declarations.

Matching test outcomes do not prove universal numerical equivalence across platforms.

Offline Cargo verification does not establish network isolation of future applications.

Observed test durations are not controlled performance benchmarks.

Full dataset-level LEX-01 revalidation remains deferred to G3.

## Reproduction Commands

    rustc -Vv
    cargo -V
    cargo metadata --locked --no-deps --format-version 1
    cargo fmt --all -- --check
    cargo check --workspace --all-targets --locked --offline
    cargo test --workspace --locked --offline
    cargo clippy --workspace --all-targets --locked --offline -- -D warnings
    cargo test --release --workspace --locked --offline
    RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked --offline
    cargo tree --workspace --locked --offline
    sha256sum Cargo.lock

## Acceptance Status

- Technical baseline validation: PASS
- Original lexical algorithms preserved: YES
- Dataset frozen: NO
- Model training started: NO
- Next engineering gate: G1 - Structural Feature Extraction
