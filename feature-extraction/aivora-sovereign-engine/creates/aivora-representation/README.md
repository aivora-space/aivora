# Aivora Representation

![Status](https://img.shields.io/badge/status-in_development-FE0A62)
![Language](https://img.shields.io/badge/language-Rust-FE0A62)
![Edition](https://img.shields.io/badge/edition-2024-FE0A62)
![Representations](https://img.shields.io/badge/representations-4-FE0A62)
![Experiments](https://img.shields.io/badge/experiments-10-FE0A62)
![Safety](https://img.shields.io/badge/unsafe-forbidden-FE0A62)
![Inference](https://img.shields.io/badge/inference-local-FE0A62)

**Aivora AI — Sovereign Engine / Research Division**

Canonical typed model representations for resource-constrained,
fully local machine learning.

---

## Overview

`aivora-representation` establishes the canonical model-input
boundary of the Aivora Sovereign Engine.

The library integrates deterministic lexical and structural
feature extraction with fixed-dimensional numerical
representations and normalized token-sequence encoding.

It provides a unified representation contract shared by the
research extraction pipeline and the native inference engine.

The library does not train predictive models, execute submitted
Python source code, or perform remote inference.

---

## Research Context

The Sovereign Engine evaluates compact machine learning
architectures for Python code-clone detection under explicit
computational resource constraints.

The experimental design combines three handcrafted
representations with three supervised classifier families,
alongside a learned Siamese convolutional representation.

The representation library provides the canonical inputs
required by all ten experimental configurations.

The objective is to preserve consistency between:

- Experimental dataset extraction.
- Model training.
- Model parameter export.
- Native Rust inference.
- Scientific benchmarking.
- Reproducibility verification.

---

## Architectural Position

```text
                     Python source pair
                            |
          +-----------------+-----------------+
          |                 |                 |
    aivora-lexical      aivora-ast       aivora-lexer
          |                 |                 |
      F01--F11          F12--F22       Normalized tokens
          |                 |                 |
          +-----------------+-----------------+
                            |
                 aivora-representation
                            |
          +--------+--------+--------+--------+
          |        |        |        |
       Lexical Structural Hybrid  SequencePair
          |        |        |        |
          +--------+--------+--------+
                            |
              +-------------+-------------+
              |                           |
       aivora-extractor           aivora-inference
```

All handcrafted feature mathematics remain delegated to the
existing canonical extraction libraries.

The representation layer must not introduce independently
implemented or divergent definitions of lexical or structural
features.

---

## Architectural Responsibilities

The library is responsible for:

- Canonical representation identities.
- Experimental configuration identities.
- Fixed-dimensional numerical model inputs.
- Lexical feature adaptation.
- Structural feature adaptation.
- Hybrid feature concatenation.
- Vocabulary artifact validation.
- Normalized token-to-ID conversion.
- Fixed-length sequence encoding.
- Padding and truncation.
- Segment-aware convolution masks.
- Representation-specific execution routing.
- Typed operational and validation errors.

The library is not responsible for:

- Dataset acquisition.
- Dataset partitioning.
- Dataset eligibility selection.
- Vocabulary fitting over a research corpus.
- Predictive model training.
- Model parameter optimization.
- Predictive inference.
- Classification threshold selection.
- Scientific performance measurement.
- Desktop interface integration.

---

## Experimental Matrix

The research campaign contains ten experimental configurations.

| ID  | Representation | Model family          |
|-----|----------------|-----------------------|
| E01 | Lexical        | Logistic regression   |
| E02 | Lexical        | Gradient boosting     |
| E03 | Lexical        | Multilayer perceptron |
| E04 | Structural     | Logistic regression   |
| E05 | Structural     | Gradient boosting     |
| E06 | Structural     | Multilayer perceptron |
| E07 | Hybrid         | Logistic regression   |
| E08 | Hybrid         | Gradient boosting     |
| E09 | Hybrid         | Multilayer perceptron |
| E10 | Sequence pair  | Siamese CNN           |

Representation selection is determined by the experimental
configuration.

Model family selection and predictive execution belong to
`aivora-inference`.

---

## Representation Contracts

### Lexical Representation

The lexical representation consists of eleven canonical
double-precision floating-point features.

```text
F01 ... F11
```

| Property       | Value             |
|----------------|-------------------|
| Dimensions     | 11                |
| Numerical type | f64               |
| Payload size   | 88 bytes          |
| Value domain   | [0, 1]            |
| Experiments    | E01, E02, E03     |
| Provider       | aivora-lexical    |

The representation preserves the existing lexical feature
ordering and numerical conventions.

### Structural Representation

The structural representation consists of eleven canonical
abstract-syntax-tree-derived features.

```text
F12 ... F22
```

| Property       | Value             |
|----------------|-------------------|
| Dimensions     | 11                |
| Numerical type | f64               |
| Payload size   | 88 bytes          |
| Value domain   | [0, 1]            |
| Experiments    | E04, E05, E06     |
| Provider       | aivora-ast        |

Structural extraction failures must remain explicit.

Invalid syntax or resource-limit failures must not produce
fabricated numerical representations.

### Hybrid Representation

The hybrid representation concatenates the canonical lexical
and structural feature vectors.

```text
+-----------------------+-----------------------+
|       F01--F11        |       F12--F22        |
|       Lexical         |       Structural      |
+-----------------------+-----------------------+
 0                    10 11                   21
```

| Property       | Value             |
|----------------|-------------------|
| Dimensions     | 22                |
| Numerical type | f64               |
| Payload size   | 176 bytes         |
| Value domain   | [0, 1]            |
| Experiments    | E07, E08, E09     |

Hybrid construction must preserve both input vectors without
reordering, rescaling, or independently recalculating features.

The numerical payload sizes do not represent total process
memory or executable distribution size.

---

## Canonical Feature Schema

| ID  | Index | Feature name               |
|-----|------:|----------------------------|
| F01 |     0 | token_cosine               |
| F02 |     1 | bigram_cosine              |
| F03 |     2 | trigram_cosine             |
| F04 |     3 | token_jaccard              |
| F05 |     4 | bigram_jaccard             |
| F06 |     5 | raw_bigram_cosine          |
| F07 |     6 | line_cosine                |
| F08 |     7 | indent_cosine              |
| F09 |     8 | byte_difference            |
| F10 |     9 | token_difference           |
| F11 |    10 | line_difference            |
| F12 |    11 | ast_node_cosine            |
| F13 |    12 | ast_node_jaccard           |
| F14 |    13 | ast_edge_cosine            |
| F15 |    14 | ast_subtree_jaccard        |
| F16 |    15 | ast_path_cosine            |
| F17 |    16 | ast_depth_cosine           |
| F18 |    17 | ast_node_difference       |
| F19 |    18 | ast_max_depth_difference  |
| F20 |    19 | ast_branch_cosine          |
| F21 |    20 | ast_loop_cosine            |
| F22 |    21 | ast_operator_cosine        |

Feature order is part of the experimental contract.

Any incompatible modification requires explicit schema
versioning and regeneration of affected research artifacts.

---

## Numerical Validation

Handcrafted numerical representations must contain:

- The expected number of features.
- Finite floating-point values.
- Values within the inclusive interval [0, 1].
- Canonical feature ordering.

The library must reject:

- Invalid dimensions.
- NaN values.
- Positive or negative infinity.
- Out-of-domain feature values.
- Unsupported representation requests.

Numerical values must not be silently clamped or repaired.

The feature parity tolerance is an absolute tolerance of
1e-12. This tolerance does not expand the valid numerical
domain.

---

## Learned Sequence Representation

Experiment E10 consumes two normalized token sequences instead
of handcrafted numerical features.

Each fragment is independently processed through the canonical
Aivora lexer.

```text
Source bytes
    |
Canonical lexer
    |
Normalized tokens
    |
Vocabulary lookup
    |
Token IDs
    |
Padding / truncation
    |
Segment-aware masking
    |
EncodedSequence
```

Two encoded sequences constitute an encoded source pair.

### Sequence Configuration

| Property                 | Value |
|--------------------------|------:|
| Vocabulary capacity      |   128 |
| Padding token ID         |     0 |
| Unknown token ID         |     1 |
| Maximum learned entries  |   126 |
| Maximum sequence length  |  1024 |
| Truncation prefix length |   512 |
| Truncation suffix length |   512 |
| Convolution kernel width |     3 |
| Maximum window count     |  1022 |

The vocabulary and sequence configuration must remain
consistent with the exported model and experimental manifest.

---

## Vocabulary Contract

The vocabulary maps exact canonical normalized token bytes
to numerical token identifiers.

Reserved identifiers:

```text
ID 0       PAD
ID 1       UNK
ID 2--127  Learned tokens or reserved unused slots
```

Vocabulary fitting belongs to the research dataset pipeline.

The representation library consumes a supplied, validated
vocabulary artifact.

The research pipeline selects learned vocabulary entries using:

1. Descending frequency over approved training observations.
2. Byte-lexicographic ordering for equal-frequency tokens.
3. At most 126 learned token entries.
4. No validation or test information.

The exact training occurrence-weighting policy must be agreed
before vocabulary fitting.

The serialized vocabulary must preserve exact token bytes,
identifier assignments, specification revisions, and integrity
metadata.

The final serialization and hashing contract must be jointly
approved before integration with the research pipeline.

Unknown token bytes map to UNK.

PAD is reserved for artificial sequence padding and must
never be emitted as a real source token.

---

## Sequence Encoding

Every encoded fragment contains exactly 1024 token positions.

For sequences shorter than 1024 tokens, right padding is
applied.

```text
Real tokens:

[A B C D]

Encoded sequence:

[A B C D PAD PAD ... PAD]
```

For sequences exceeding 1024 tokens, the first 512 and final
512 tokens are preserved.

```text
Original sequence:

[First 512 | Removed middle | Last 512]

Encoded sequence:

[First 512 | Last 512]
```

Truncation creates two independent lexical segments.

The artificial boundary between those segments must not be
interpreted as genuine token adjacency.

Sequence metadata must preserve:

- Original token count.
- Retained token count.
- Padding count.
- Truncation status.
- Segment boundaries.
- Unknown-token count.

The scope of the unknown-token count must be explicitly
defined in the shared representation specification.

---

## Convolution Window Mask

A convolution window is valid only when:

1. All three token positions represent real tokens.
2. None of the positions contains PAD.
3. All positions belong to the same retained segment.

UNK is a valid real token.

For an untruncated sequence, valid convolution windows are:

```text
max(0, retained_token_count - 2)
```

For a truncated sequence, the artificial boundary occurs
between positions 511 and 512.

Windows starting at positions 510 and 511 are invalid because
they cross that boundary.

```text
           Segment A | Segment B

Position:  509 510 511 | 512 513 514
                      |
Valid:     [509---511]|
Invalid:       [510---|---512]
Invalid:           [511---|---513]
Valid:                |[512---514]
```

### Reference Window Counts

| Original tokens | Valid windows |
|----------------:|--------------:|
|               0 |             0 |
|               1 |             0 |
|               2 |             0 |
|               3 |             1 |
|             512 |           510 |
|            1023 |          1021 |
|            1024 |          1022 |
|            1025 |          1020 |
|            2048 |          1020 |

If no valid convolution window exists, the downstream CNN
must produce an all-zero pooled vector.

The sequence representation library exposes sufficient
information for inference to enforce that convention.

---

## Model-Specific Routing

The library must execute only the representation pipeline
required by the requested model.

| Route      | Lexer | Lexical features | AST |
|------------|-------|------------------|-----|
| Lexical    | Yes   | Yes              | No  |
| Structural | No*   | No               | Yes |
| Hybrid     | Yes   | Yes              | Yes |
| Sequence   | Yes   | No               | No  |

*Shared source validation may use the lexer crate without
performing lexical tokenization.

The research extractor may construct all handcrafted features
for a common eligible source pair.

Production inference must not compute unused representations.

---

## Cargo Features

Conditional compilation is used to isolate representation
pipelines and their corresponding dependencies.

The planned Cargo features are:

| Feature    | Responsibility                  |
|------------|---------------------------------|
| lexical    | Lexical numerical representation|
| structural | AST numerical representation    |
| hybrid     | Combined numerical representation|
| sequence   | Vocabulary and token sequences  |
| all        | Complete research representation|

The default configuration enables all representation routes
for convenient development and research integration.

Model-specific executable builds must disable default
features and explicitly select the required routes.

Examples of intended build configurations:

```bash
cargo check -p aivora-representation \
    --no-default-features \
    --features lexical

cargo check -p aivora-representation \
    --no-default-features \
    --features structural

cargo check -p aivora-representation \
    --no-default-features \
    --features hybrid

cargo check -p aivora-representation \
    --no-default-features \
    --features sequence
```

The lexical-only and sequence-only dependency graphs must
exclude `aivora-ast` and RustPython Parser.

The complete workspace may contain additional dependencies
that are not included in a selected executable build.

---

## Module Organization

```text
aivora-representation/
├── Cargo.toml
├── README.md
└── src/
    ├── lib.rs
    ├── schema.rs
    ├── error.rs
    ├── lexical.rs
    ├── structural.rs
    ├── hybrid.rs
    ├── vocabulary.rs
    ├── mask.rs
    ├── sequence.rs
    └── representation.rs
```

| Module         | Responsibility                    |
|----------------|-----------------------------------|
| lib            | Public interface and feature gates|
| schema         | Representation and model contracts|
| error          | Typed operational errors          |
| lexical        | Lexical representation adapter    |
| structural     | Structural representation adapter |
| hybrid         | Canonical feature concatenation   |
| vocabulary     | Validated vocabulary artifacts    |
| mask           | Segment-aware convolution masks   |
| sequence       | Fixed-length sequence encoding    |
| representation | Typed input and route dispatch    |

---

## Dependencies

Internal dependencies:

- `aivora-lexer`
- `aivora-lexical`
- `aivora-ast`

Dependencies are enabled according to the selected
representation features.

Any additional external dependency must be documented,
versioned, and included in the reproducibility evidence.

Vocabulary serialization and integrity dependencies will be
selected after agreement on the artifact contract.

The native inference boundary does not require:

- A Python interpreter.
- PyTorch.
- scikit-learn.
- ONNX Runtime.
- Remote prediction services.
- Mandatory network connectivity.

---

## Error Handling

Operational errors must use explicit typed results.

The representation layer must distinguish:

- Invalid source input.
- Upstream lexical extraction failure.
- Upstream structural extraction failure.
- Invalid feature dimensions.
- Invalid numerical values.
- Invalid vocabulary contents.
- Vocabulary integrity failures.
- Invalid sequence metadata.
- Unsupported experiment identifiers.
- Disabled representation routes.
- Recoverable resource failures.

Technical failures must not be converted into successful
negative-class predictions.

Stable error identifiers should support research rejection
audits without exposing original source contents.

---

## Determinism and Reproducibility

Equivalent inputs processed using the same canonical
specifications and vocabulary must produce equivalent
representations.

The reproducibility boundary includes:

- Rust source revision.
- Cargo.lock.
- Compiler and target configuration.
- Lexical specification revision.
- Structural specification revision.
- Representation schema revision.
- Vocabulary artifact and integrity hash.
- Numerical precision.
- Padding and truncation rules.
- Convolution mask conventions.

The library must not depend on global mutable state or
implicit vocabulary fitting.

---

## Research Integration

The dataset extractor consumes canonical numerical and
sequence representations produced by the Rust libraries.

The approved research artifacts include:

- Canonical feature schema.
- Ordered 22-column numerical feature matrix.
- Common eligible pair identifiers.
- Training-derived vocabulary.
- Encoded sequence pairs.
- Sequence metadata and masks.
- Artifact integrity manifests.
- Rejection and coverage reports.

All ten experiments must consume the same approved cohort.

Vocabulary fitting must occur exclusively using approved
training observations.

The representation library may be developed and verified
using synthetic vocabulary fixtures before the real dataset
and vocabulary are frozen.

---

## Verification

Required verification includes:

- Exact experimental configuration mapping.
- Canonical feature ordering.
- Numerical dimensionality validation.
- Lexical and structural adapter parity.
- Hybrid concatenation correctness.
- Vocabulary validation.
- Unknown-token handling.
- Padding behavior.
- Truncation behavior.
- Segment boundary handling.
- Convolution window validity.
- Source error propagation.
- Pairwise symmetry where applicable.
- Deterministic representation construction.
- Conditional compilation and route isolation.
- Independent cross-language reference fixtures.

Standard workspace verification:

```bash
cargo fmt --all -- --check

cargo check -p aivora-representation --all-targets

cargo test -p aivora-representation

cargo clippy -p aivora-representation \
    --all-targets -- -D warnings

cargo test --release -p aivora-representation

cargo test --locked --offline -p aivora-representation

RUSTDOCFLAGS="-D warnings" \
    cargo doc -p aivora-representation --no-deps
```

Model-specific feature configurations must additionally be
checked independently.

No verification results are claimed until the corresponding
commands and independent fixtures have been executed.

---

## Implementation Status

| Component       | Status  |
|-----------------|---------|
| Crate manifest  | Planned |
| Public API      | Planned |
| Schema          | Pending |
| Error contract  | Pending |
| Lexical adapter | Pending |
| AST adapter     | Pending |
| Hybrid vector   | Pending |
| Vocabulary      | Pending |
| Window mask     | Pending |
| Sequence encoder| Pending |
| Route dispatch  | Pending |
| Integration     | Pending |

---

## Scientific Boundaries

This library provides model representations, not predictive
results.

The existence of deterministic numerical features does not
establish classification accuracy, semantic equivalence,
plagiarism detection, or operational superiority.

All predictive and resource-efficiency claims require
experimental measurement under the approved research
protocol.

---

## License and Distribution

Internal research component.

Publication and redistribution terms remain subject to the
project's approved licensing and dependency review.

---

**Aivora AI**

Your intelligence. Your infrastructure. Your rules.