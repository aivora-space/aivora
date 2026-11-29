# Aivora Lexical

**Aivora AI — Sovereign Engine / Research Division**

*Canonical handcrafted lexical feature extraction for
resource-constrained, sovereign machine learning.*

![Language](https://img.shields.io/badge/language-Rust-FE0A62?style=flat-square)
![Edition](https://img.shields.io/badge/edition-2024-FE0A62?style=flat-square)
![Version](https://img.shields.io/badge/version-0.1.0-FE0A62?style=flat-square)
![Features](https://img.shields.io/badge/feature_dimensions-11-FE0A62?style=flat-square)
![Precision](https://img.shields.io/badge/precision-FP64-FE0A62?style=flat-square)
![Payload](https://img.shields.io/badge/output_payload-88_bytes-FE0A62?style=flat-square)
![Dependencies](https://img.shields.io/badge/internal_dependencies-2-FE0A62?style=flat-square)
![External Dependencies](https://img.shields.io/badge/direct_external_dependencies-0-FE0A62?style=flat-square)
![Execution](https://img.shields.io/badge/execution-native-FE0A62?style=flat-square)
![Status](https://img.shields.io/badge/status-in_development-FE0A62?style=flat-square)

---

## Overview

`aivora-lexical` is the handcrafted lexical feature extraction
library of Aivora Sovereign Engine.

The library transforms pairs of source-code fragments into
fixed-dimensional numerical representations suitable for
statistical machine learning and native predictive inference.

It integrates two foundational components:

- `aivora-lexer`, responsible for canonical lexical analysis.
- `aivora-math`, responsible for mathematical comparison.

The library establishes a deterministic transformation between
source-code representations and numerical feature vectors,
without requiring a Python interpreter, external machine
learning runtime, or remote computational service.

Its responsibility is representation construction and pairwise
feature extraction, rather than predictive classification.

## Development Status

This document establishes the initial architectural and
experimental specification of the library.

The feature schema and mathematical conventions are defined
by the Aivora experimental protocol.

Implementation details, public interfaces, validation results,
and measured performance characteristics will be documented
as the corresponding modules are completed.

No implementation-level performance or correctness claims
are established by this initial specification.

## Technical Overview

| Property | Specification |
|---|---|
| Language | Rust |
| Edition | 2024 |
| Library version | 0.1.0 |
| Feature dimensions | 11 |
| Numerical precision | FP64 (`f64`) |
| Numerical output payload | 88 bytes |
| Frequency distributions | 6 |
| Scalar observations | 3 |
| Mathematical primitives | 3 |
| Internal dependencies | 2 |
| Direct third-party dependencies | 0 |
| Unsafe Rust | Forbidden |
| Source-code execution | Not required |
| External inference runtime | Not required |
| Network connectivity | Not required |

The output payload refers exclusively to eleven `f64` values.

It excludes source-code storage, intermediate representations,
collection metadata, and other process-level memory costs.

## Research Context

This library supports the experimental investigation:

**Resource-Constrained Code Clone Detection: An Empirical
Study of Lexical, Structural and Learned Representations
for Sovereign Machine Learning.**

The investigation evaluates the relationship between
representational complexity, predictive quality, computational
requirements, and native deployment efficiency.

Aivora Lexical implements the handcrafted lexical
representation used by six experimental configurations.

| Experiment | Representation | Model family |
|---|---|---|
| E01 | Lexical | Logistic regression |
| E02 | Lexical | Gradient boosting |
| E03 | Lexical | Multilayer perceptron |
| E07 | Hybrid | Logistic regression |
| E08 | Hybrid | Gradient boosting |
| E09 | Hybrid | Multilayer perceptron |

The lexical representation contains eleven numerical features.

The hybrid representation combines these features with eleven
structural features, producing a unified 22-dimensional
representation.

The learned token-sequence architecture consumes canonical
tokens directly and does not require the handcrafted lexical
feature vector.

## Design Philosophy

The library follows the following engineering principles.

- **Canonical representation.** Consume lexical information
  produced by the shared lexical specification.

- **Deterministic processing.** Maintain stable feature
  ordering and reproducible frequency accumulation.

- **Computational reuse.** Avoid redundant construction of
  equivalent intermediate representations.

- **Memory-conscious architecture.** Prefer borrowed token
  data and compact structural representations.

- **Numerical consistency.** Delegate mathematical comparison
  to the shared mathematical library.

- **Explicit contracts.** Document feature semantics,
  supported input domains, and operational limitations.

- **Separation of concerns.** Keep feature extraction
  independent of model training and predictive inference.

- **Operational sovereignty.** Require no external execution
  environment during native feature extraction.

- **Scientific reproducibility.** Preserve representation
  semantics throughout the experimental campaign.

## Architectural Boundaries

Aivora Lexical is responsible for:

- Constructing lexical frequency distributions.
- Generating consecutive token n-grams.
- Constructing normalized lexical line signatures.
- Constructing indentation distributions.
- Preserving scalar lexical metadata.
- Comparing pairs of lexical profiles.
- Producing ordered numerical feature vectors.

Aivora Lexical is not responsible for:

- Defining independent lexical grammar rules.
- Parsing Python abstract syntax trees.
- Validating complete Python syntax.
- Executing source-code fragments.
- Assigning dataset labels.
- Constructing experimental dataset partitions.
- Training machine learning models.
- Performing predictive classification.
- Selecting classification thresholds.
- Constructing learned token vocabularies.

These responsibilities belong to their corresponding
architectural components.

## Software Architecture

```text
                  Source A       Source B
                      |              |
                      v              v
                 Canonical lexical analysis
                      |              |
                      v              v
                  Lexical A      Lexical B
                      |              |
                      v              v
                  Profile A      Profile B
                      |              |
                      +------+-------+
                             |
                             v
                   Mathematical comparison
                             |
                             v
                   Lexical feature vector
                         [f64; 11]
```

The architecture separates per-fragment statistical
representation from pairwise mathematical comparison.

This separation permits intermediate lexical profiles to be
reused when the same source fragment participates in multiple
comparisons.

The primary experimental inference benchmark must preserve
the uncached pairwise processing contract defined by the
research protocol.

Profile reuse may be evaluated independently as an additional
operational optimization.

### Module Organization

```text
aivora-lexical/
├── Cargo.toml
├── README.md
└── src/
    ├── lib.rs
    ├── schema.rs
    ├── error.rs
    ├── ngram.rs
    ├── histogram.rs
    ├── profile.rs
    ├── features.rs
    └── extractor.rs
```

| Module | Responsibility |
|---|---|
| `lib.rs` | Crate configuration and public interface |
| `schema.rs` | Canonical feature identities and ordering |
| `error.rs` | Typed feature extraction errors |
| `ngram.rs` | Consecutive token-window construction |
| `histogram.rs` | Deterministic frequency accumulation |
| `profile.rs` | Per-fragment statistical representation |
| `features.rs` | Fixed-dimensional numerical representation |
| `extractor.rs` | Pairwise feature extraction orchestration |

The module organization establishes responsibility boundaries.

Concrete data structures and public interfaces will be
finalized during implementation.

## Canonical Lexical Input

The library consumes lexical representations generated by
`aivora-lexer`.

The canonical lexical specification is identified as:

```text
aivora-lexical-2026-11-29
```

Lexical recognition rules are owned by the lexer library and
must not be independently reimplemented by feature extraction
components.

The lexical representation provides:

- Original source byte length.
- Raw token projections.
- Normalized token projections.
- Nonempty lexical line descriptors.
- Leading indentation measurements.
- Total emitted token count.
- Total lexical line count.

The maximum accepted source size is inherited from the
canonical lexer input contract.

Source fragments are limited to 65,536 original bytes.

## Token Projections

The library uses two complementary token projections.

### Raw Projection

The raw projection preserves original identifier spellings,
reserved keywords, operators, punctuation, and recognized
fallback symbols.

Numerical and string fragments are replaced by their
canonical lexical categories.

### Normalized Projection

The normalized projection additionally replaces identifiers
with the canonical `IDENT` category.

For example:

```python
return calculate(x) + 42
```

Raw projection:

```text
return calculate ( x ) + NUMBER
```

Normalized projection:

```text
return IDENT ( IDENT ) + NUMBER
```

The normalized projection reduces sensitivity to identifier
renaming while preserving lexical organization.

The raw projection retains additional information about
identifier spelling.

Neither projection constitutes a complete semantic
representation of the original program.

## Canonical Feature Schema

The lexical representation consists of eleven ordered
double-precision numerical features.

The feature order is part of the experimental contract and
must remain stable throughout training and inference.

| ID | Index | Feature | Operation |
|---|---:|---|---|
| F01 | 0 | `token_cosine` | Cosine |
| F02 | 1 | `bigram_cosine` | Cosine |
| F03 | 2 | `trigram_cosine` | Cosine |
| F04 | 3 | `token_jaccard` | Jaccard |
| F05 | 4 | `bigram_jaccard` | Jaccard |
| F06 | 5 | `raw_bigram_cosine` | Cosine |
| F07 | 6 | `line_cosine` | Cosine |
| F08 | 7 | `indent_cosine` | Cosine |
| F09 | 8 | `byte_difference` | Normalized difference |
| F10 | 9 | `token_difference` | Normalized difference |
| F11 | 10 | `line_difference` | Normalized difference |

All feature values are bounded within `[0, 1]`.

Similarity features increase with representational agreement.

Difference features decrease with representational agreement.

The representation does not invert difference features to
produce a uniformly oriented similarity vector.

Such transformations would change the canonical feature
contract and must not be introduced implicitly.

## Feature Definitions

### F01 — Normalized Token Cosine

Cosine similarity between normalized token frequency
distributions.

This feature measures correspondence between token
frequencies independently of absolute distribution magnitude.

### F02 — Normalized Bigram Cosine

Cosine similarity between normalized consecutive two-token
frequency distributions.

This feature captures local token ordering.

### F03 — Normalized Trigram Cosine

Cosine similarity between normalized consecutive three-token
frequency distributions.

This feature captures longer local lexical patterns.

### F04 — Normalized Token Jaccard

Jaccard similarity between the unique normalized token
vocabularies.

Frequency magnitude does not affect the result.

### F05 — Normalized Bigram Jaccard

Jaccard similarity between the unique normalized bigram
vocabularies.

This feature measures overlap between observed local
two-token patterns.

### F06 — Raw Bigram Cosine

Cosine similarity between raw consecutive two-token
frequency distributions.

Unlike normalized bigram similarity, this feature preserves
original identifier spelling.

### F07 — Normalized Line Cosine

Cosine similarity between frequency distributions of
normalized lexical line signatures.

Each line signature consists of an ordered, nonempty
sequence of normalized tokens.

Token boundaries must remain distinguishable within the
line signature.

### F08 — Indentation Cosine

Cosine similarity between lexical indentation frequency
distributions.

Indentation is measured using the canonical lexical
convention:

| Character | Contribution |
|---|---:|
| Space | 1 |
| Horizontal tab | 4 |
| Form feed | 1 |

Only emitted nonempty lexical lines contribute indentation
observations.

### F09 — Source Byte Difference

Normalized difference between the original source byte
lengths.

The original byte length includes whitespace, comments,
and literal contents.

### F10 — Token Count Difference

Normalized difference between the total emitted token
counts.

### F11 — Lexical Line Count Difference

Normalized difference between the total nonempty lexical
line counts.

## N-Gram Construction

An n-gram is an ordered sequence of `n` consecutive tokens.

Given the normalized token stream:

```text
return IDENT * IDENT
```

The consecutive bigrams are:

```text
(return, IDENT)
(IDENT, *)
(*, IDENT)
```

The consecutive trigrams are:

```text
(return, IDENT, *)
(IDENT, *, IDENT)
```

N-grams overlap and preserve token order.

The number of consecutive n-grams is defined as:

```text
windows(t, n) = max(0, t - n + 1)
```

Where:

- `t` is the token count.
- `n` is the positive n-gram width.

If the token count is smaller than the requested width,
the resulting n-gram distribution is empty.

Canonical n-grams may cross lexical line boundaries.

No artificial line-boundary tokens are inserted.

## Lexical Profiles

A lexical profile is a per-fragment statistical
representation used for pairwise feature extraction.

The planned profile contains six frequency distributions
and three scalar observations.

### Frequency Distributions

| Distribution | Consuming features |
|---|---|
| Normalized tokens | F01, F04 |
| Normalized bigrams | F02, F05 |
| Normalized trigrams | F03 |
| Raw bigrams | F06 |
| Normalized lexical lines | F07 |
| Indentation levels | F08 |

### Scalar Observations

| Observation | Consuming feature |
|---|---|
| Original source byte length | F09 |
| Emitted token count | F10 |
| Nonempty lexical line count | F11 |

The normalized token and bigram distributions are shared
between cosine and Jaccard calculations.

This avoids constructing independent set representations
when the corresponding frequency distributions already
exist.

### Representation Ownership

The planned implementation prioritizes borrowed references
to existing lexical token data.

Individual token contents should not be copied merely to
construct frequency keys or consecutive token windows.

Fixed-width n-grams should preserve token boundaries
without ambiguous string concatenation.

Variable-width lexical line signatures require a separate
representation strategy.

Concrete ownership and storage decisions will be documented
when the profile and histogram modules are implemented.

## Mathematical Contract

All mathematical comparisons delegate to `aivora-math`.

The feature extraction library must not independently
reimplement the canonical similarity and distance metrics.

### Cosine Similarity

```text
cos(A, B) = dot(A, B) / (norm(A) * norm(B))
```

If either distribution has zero magnitude, the result
is `0.0`.

Two empty distributions also produce `0.0`.

### Jaccard Similarity

```text
J(A, B) = cardinality(A intersection B)
          / cardinality(A union B)
```

Two empty sets produce `1.0`.

An empty and a nonempty set produce `0.0`.

Frequency magnitude does not affect set membership.

### Normalized Difference

```text
D(a, b) = abs(a - b) / max(1, a, b)
```

Equal observations produce `0.0`.

One zero observation and one positive observation produce
`1.0`.

### Boundary Conditions

| Condition | Cosine | Jaccard | Difference |
|---|---:|---:|---:|
| Both inputs empty or zero | 0.0 | 1.0 | 0.0 |
| One input empty or zero | 0.0 | 0.0 | 1.0 |
| Identical nonempty distributions | 1.0 | 1.0 | 0.0 for equal counts |
| Disjoint nonempty distributions | 0.0 | 0.0 | Count-dependent |

Cosine results remain subject to floating-point rounding.

The empty-representation conventions are mathematical
definitions rather than independent evidence of cloning.

## Numerical Output

The canonical numerical output is an ordered array of
eleven double-precision floating-point values.

```text
[f64; 11]
```

The numerical payload occupies:

```text
11 * 8 bytes = 88 bytes
```

The fixed-dimensional representation is suitable for
native mathematical inference without requiring a
dynamically allocated numerical vector.

The feature schema determines the meaning of every array
position.

The representation must preserve:

- Stable feature ordering.
- Finite numerical output.
- Symmetry under source-pair reversal.
- Values bounded within `[0, 1]`.
- Canonical empty-input conventions.
- Double-precision numerical representation.

## Analytical Reference Example

Consider two source fragments.

Fragment A:

```python
return x * x
```

Fragment B:

```python
return n * n
```

Both fragments produce the same normalized token sequence.

Their raw identifier spellings differ.

The expected feature vector is:

| Feature | Expected value |
|---|---:|
| F01 | 1.0 |
| F02 | 1.0 |
| F03 | 1.0 |
| F04 | 1.0 |
| F05 | 1.0 |
| F06 | 0.0 |
| F07 | 1.0 |
| F08 | 1.0 |
| F09 | 0.0 |
| F10 | 0.0 |
| F11 | 0.0 |

The resulting canonical vector is:

```text
[1, 1, 1, 1, 1, 0, 1, 1, 0, 0, 0]
```

This example represents an analytical reference fixture.

It does not represent a measured classifier prediction
or establish semantic equivalence between arbitrary
source fragments.

## Computational Complexity

The feature extraction pipeline consists of multiple
computational stages.

| Stage | Primary cost |
|---|---|
| Lexical analysis | Source traversal |
| Token projection | Token traversal |
| N-gram generation | Consecutive token windows |
| Histogram construction | Frequency accumulation |
| Line signature construction | Lexical line traversal |
| Mathematical comparison | Ordered distribution traversal |
| Feature output | Fixed-dimensional numerical storage |

For a fixed positive n-gram width, generating consecutive
token windows requires linear traversal of the token stream.

The total cost of histogram construction depends on the
selected collection implementation and key comparison cost.

The mathematical comparison stage operates over existing
ordered representations.

The final numerical output has constant dimensionality
independently of the original source length.

Detailed time and auxiliary-space bounds will be established
after concrete data structures are finalized.

## Memory Architecture

The library is designed to minimize unnecessary allocation
and duplication of lexical information.

The planned architecture prioritizes:

- Borrowed token contents.
- Fixed-width n-gram descriptors.
- Shared frequency distributions.
- Reusable lexical profiles.
- Fixed-dimensional numerical output.
- Explicit ownership boundaries.

Intermediate frequency distributions require storage.

The library must not be described as allocation-free merely
because the final numerical feature vector has fixed size.

Standard ordered collections may allocate internally without
exposing recoverable allocation errors through their public
insertion interfaces.

Allocation behavior and recoverability guarantees must be
documented according to the concrete implementation.

Actual peak memory consumption will be established through
controlled empirical benchmarking.

## Error Handling

The library will expose typed errors for recoverable
feature extraction failures.

The error architecture must distinguish upstream lexical
processing failures from errors originating within feature
representation construction.

Operational failures must not be silently converted into
synthetic numerical feature vectors.

Empty lexical representations are valid mathematical
inputs under the canonical comparison conventions.

Experimental cohort eligibility remains the responsibility
of the dataset-validation pipeline.

The library does not guarantee recovery from every possible
process-level allocation failure.

Concrete error variants and stable identifiers will be
documented when the error module is implemented.

## Safety and Dependency Policy

Unsafe Rust is forbidden within this library.

The implementation uses the Rust Standard Library and
internal Aivora libraries.

| Dependency | Type | Responsibility |
|---|---|---|
| `aivora-math` | Internal | Mathematical comparison |
| `aivora-lexer` | Internal | Canonical lexical analysis |

The lexer introduces a compiled transitive dependency on
`unicode-ident` for Unicode identifier recognition.

Aivora Lexical introduces no additional direct third-party
dependencies.

Native feature extraction requires no:

- Python interpreter.
- External numerical runtime.
- External machine learning runtime.
- Remote computational service.
- Network connection.
- Source-code execution.

Compiled dependencies must remain auditable and reproducible
under the experimental dependency policy.

## Privacy Considerations

Source-code fragments are processed locally.

Raw lexical representations may retain original identifier
spellings and references to original source bytes.

Intermediate profiles must not be treated as anonymized
representations merely because literal values are normalized.

Callers are responsible for controlling the lifetime,
retention, and logging of sensitive source-code information.

The numerical feature vector summarizes pairwise lexical
properties but is not a formal privacy-preserving mechanism.

## Verification and Testing

The validation strategy will combine:

- Analytical reference fixtures.
- Module-level unit testing.
- Executable documentation examples.
- Boundary-condition testing.
- Cross-module integration testing.
- Independent numerical parity validation.
- Deterministic repeated execution.

### Validation Inventory

| Module | Unit tests | Doctests | Status |
|---|---:|---:|---|
| Schema | — | — | Planned |
| Error | — | — | Planned |
| N-gram | — | — | Planned |
| Histogram | — | — | Planned |
| Profile | — | — | Planned |
| Features | — | — | Planned |
| Extractor | — | — | Planned |

The inventory will be updated after implementation and
local verification of each module.

### Required Validation Properties

The completed validation suite must evaluate:

- Exact canonical feature ordering.
- Feature dimensionality.
- Numerical output bounds.
- Finite numerical results.
- Pairwise symmetry.
- Identical source fragments.
- Identifier-renamed source fragments.
- Comment-only differences.
- Literal-value differences.
- Empty source fragments.
- Empty lexical representations.
- Insufficient tokens for n-gram construction.
- Cross-line n-gram generation.
- Unicode source fragments.
- Original source byte measurements.
- Canonical indentation conventions.
- Deterministic frequency accumulation.
- Maximum supported source length.
- Recoverable upstream lexical errors.

### Numerical Parity

The experimental protocol establishes an absolute feature
parity tolerance of `1e-12`.

Independent reference implementations and analytical
fixtures must validate the canonical feature vector.

Token sequences and discrete lexical metadata require
exact agreement rather than floating-point tolerance.

The parity reference is a development and experimental
validation component.

It is not required during native production inference.

## Integration

Aivora Lexical provides the handcrafted lexical
representation consumed by downstream components.

| Consumer | Responsibility |
|---|---|
| `aivora-representation` | Representation orchestration |
| `extractor` | Experimental feature generation |
| `benchmark` | Resource and correctness evaluation |
| `engine` | Native predictive inference integration |

The inference library consumes numerical feature
representations without independently constructing
lexical frequency distributions.

The architecture permits specialized executables to include
only the representation components required by their
selected experimental configuration.

## Build and Verification

Execute the following commands from the workspace root.

### Formatting

```bash
cargo fmt --all -- --check
```

### Compilation

```bash
cargo check -p aivora-lexical
```

### Unit and Documentation Tests

```bash
cargo test -p aivora-lexical
```

### Optimized Validation

```bash
cargo test --release -p aivora-lexical
```

### Static Analysis

```bash
cargo clippy -p aivora-lexical --all-targets -- -D warnings
```

### Locked Offline Validation

```bash
cargo test --locked --offline -p aivora-lexical
```

Offline validation assumes the workspace dependency sources
are already available locally.

### Dependency Inspection

```bash
cargo tree -p aivora-lexical
```

### Release Compilation

```bash
cargo build --release -p aivora-lexical
```

## Documentation

The technical documentation is generated directly from
the source code using Rustdoc.

This README is incorporated into the crate-level
documentation through the `include_str!` macro.

The repository documentation and generated API reference
therefore share a common architectural specification.

### Public Documentation

```bash
cargo doc -p aivora-lexical --no-deps --open
```

### Complete Engineering Documentation

```bash
RUSTDOCFLAGS="-D warnings" \
    cargo doc -p aivora-lexical \
    --no-deps \
    --document-private-items \
    --open
```

### Workspace Documentation

```bash
cargo docs
```

Documentation comments and visual documentation badges
do not introduce an external execution runtime into the
production inference executable.

## Performance Evaluation

The broader experimental campaign evaluates:

- Feature extraction latency.
- Native inference latency.
- Executable footprint.
- Peak resident memory.
- Representation construction overhead.
- Predictive performance.
- Multiobjective resource-efficiency trade-offs.

Theoretical complexity and fixed-dimensional output size
must not be interpreted as measured resource consumption.

Performance claims require controlled experimental
measurement under the research protocol.

## Experimental Reproducibility

The following information must be preserved before the
experimental representation is frozen:

- Canonical lexical specification identifier.
- Unicode character-table version.
- Feature schema and exact feature ordering.
- Source-code revision.
- Rust compiler version.
- Compilation profile.
- Dependency versions and lockfile hash.
- Independent reference fixtures.
- Numerical parity reports.
- Dataset representation audit results.

Feature extraction must remain consistent between training,
validation, sealed testing, and native inference.

Changes to canonical representation semantics require
explicit versioning and regeneration of affected
experimental artifacts.

---

**Aivora AI**

Sovereign Engine / Research Division

*Your intelligence. Your infrastructure. Your rules.*