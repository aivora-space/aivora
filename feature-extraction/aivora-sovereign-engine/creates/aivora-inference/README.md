# Aivora Inference

![Rust](https://img.shields.io/badge/Rust-2024-FE0A62)
![Models](https://img.shields.io/badge/models-4-FE0A62)
![Experiments](https://img.shields.io/badge/experiments-10-FE0A62)
![Safety](https://img.shields.io/badge/unsafe-forbidden-FE0A62)
![Execution](https://img.shields.io/badge/execution-offline-FE0A62)

**Aivora AI — Sovereign Engine / Research Division**

Native machine learning inference for sovereign computational
environments.

## Overview

`aivora-inference` implements the mathematical execution layer
of the Aivora Sovereign Engine, providing compact, validated
machine learning architectures for source-code similarity
classification.

All mathematical inference is implemented directly in Rust,
without requiring Python, PyTorch, scikit-learn, ONNX Runtime
or remote computational services at runtime.

### Core Capabilities

- Native logistic regression.
- Gradient boosting with validated regression trees.
- Multilayer perceptrons.
- Siamese convolutional neural networks.
- Unified model execution.
- Versioned binary model artifacts.
- SHA-256 integrity verification.
- Configurable resource limits.
- Feature-isolated compilation.
- Structured numerical diagnostics.

## Architecture

```text
                Source-code pair
                       |
              aivora-representation
                       |
          +------------+------------+
          |                         |
   Numerical features        Token sequences
          |                         |
          +------------+------------+
                       |
                aivora-inference
                       |
       +---------+-----+-----+---------+
       |         |           |         |
    Logistic  Boosting      MLP       CNN
       |         |           |         |
       +---------+-----+-----+---------+
                       |
                   Prediction
```

Model training is performed independently. Trained parameters
are transferred into the native engine through binary artifacts.

## Crate Structure

```text
aivora-inference/
├── Cargo.toml
├── README.md
└── src/
    ├── lib.rs
    ├── activation.rs
    ├── artifact.rs
    ├── boosting.rs
    ├── cnn.rs
    ├── error.rs
    ├── logistic.rs
    ├── mlp.rs
    ├── model.rs
    ├── parameters.rs
    ├── prediction.rs
    └── schema.rs
```

| Module | Responsibility |
|---|---|
| `activation` | Stable sigmoid and ReLU functions |
| `artifact` | Binary persistence and integrity |
| `boosting` | Regression trees and additive ensembles |
| `cnn` | Siamese convolutional inference |
| `error` | Structured inference diagnostics |
| `logistic` | Logistic regression |
| `mlp` | Dense neural networks |
| `model` | Unified model dispatch |
| `parameters` | Parameter and resource validation |
| `prediction` | Scores, thresholds, classes and parity |
| `schema` | Canonical experimental contracts |

## Experimental Configuration

The library supports ten canonical experimental architectures.

| ID | Representation | Model | Parameters |
|---|---|---|---:|
| E01 | Lexical | Logistic regression | 12 |
| E02 | Lexical | Gradient boosting | Variable |
| E03 | Lexical | MLP | 337 |
| E04 | Structural | Logistic regression | 12 |
| E05 | Structural | Gradient boosting | Variable |
| E06 | Structural | MLP | 337 |
| E07 | Hybrid | Logistic regression | 23 |
| E08 | Hybrid | Gradient boosting | Variable |
| E09 | Hybrid | MLP | 513 |
| E10 | Sequence pair | Siamese CNN | 3649 |

### Input Representations

| Representation | Input dimensions |
|---|---|
| Lexical | 11 numerical features |
| Structural | 11 numerical features |
| Hybrid | 22 numerical features |
| Sequence pair | Two sequences of 1024 token IDs |

Numerical features must be finite and belong to `[0, 1]`.

Representation identity is validated independently of input
cardinality.

Sequence-based inference additionally requires compatible
vocabulary identities.

## Mathematical Models

### Logistic Regression

```math
z = w^Tx+b
```

```math
p = \sigma(z)
```

Double-precision weighted accumulation followed by sigmoid
activation.

### Gradient Boosting

```math
z(x)=b_0+\eta\sum_{t=1}^{T}h_t(x)
```

```math
p(x)=\sigma(z(x))
```

Additive regression-tree execution with single-precision
input conversion and double-precision split thresholds,
leaf values and ensemble accumulation.

The default research configuration supports up to 128 trees
with a maximum depth of four.

### Multilayer Perceptron

```text
Input(d)
    |
Dense(d, 16) + ReLU
    |
Dense(16, 8) + ReLU
    |
Dense(8, 1)
    |
Sigmoid
```

All neural parameters and mathematical execution use `f32`.

### Siamese CNN

```text
 Sequence A             Sequence B
      |                      |
      +--- Shared encoder ---+
      |                      |
 Embedding              Embedding
      |                      |
 Conv1D + ReLU          Conv1D + ReLU
      |                      |
 Masked max pool        Masked max pool
      |                      |
      +----------+-----------+
                 |
       Absolute difference
                 |
            Dense(32, 1)
                 |
              Sigmoid
```

| Property | Value |
|---|---:|
| Vocabulary capacity | 128 |
| Sequence length | 1024 |
| Embedding dimension | 16 |
| Convolution filters | 32 |
| Kernel width | 3 |
| Pooled dimension | 32 |
| Numerical parameters | 3649 |
| Parameter payload | 14596 bytes |

The Siamese branches share their numerical parameters.

Convolution windows containing padding or crossing truncation
boundaries are excluded from pooling.

## Numerical Contract

| Model | Input execution | Parameters | Score | Parity tolerance |
|---|---|---|---|---|
| Logistic | f64 | f64 | f64 | 1e-8 |
| Boosting | f32 | f64 | f64 | 1e-8 |
| MLP | f32 | f32 | f32 | 1e-5 |
| CNN | u8 / f32 | f32 | f32 | 1e-5 |

Neural scores are widened exactly to `f64` within the common
prediction interface.

Decision thresholds retain double precision.

Classification uses an inclusive decision boundary:

```math
\hat{y}=
\begin{cases}
1 & p \geq \tau \\
0 & p < \tau
\end{cases}
```

- Class `0`: Dissimilar.
- Class `1`: Similar.

Numerical parity and classification agreement are evaluated
independently.

## Model Artifacts

Models can be serialized into a portable binary format
independent of native Rust memory layouts.

```text
+----------------------+
| Header: 128 bytes    |
+----------------------+
| Model payload        |
+----------------------+
| SHA-256: 32 bytes    |
+----------------------+
```

| Property | Specification |
|---|---|
| Magic signature | `AIVORAML` |
| Format version | 1 |
| Byte order | Little-endian |
| Floating-point encoding | IEEE 754 |
| Integrity | SHA-256 |
| Default size limit | 1 MiB |

Artifact metadata preserves experiment identity, representation,
parameter precision, cardinality, decision threshold and
vocabulary identity when applicable.

Artifact inspection is available independently of mathematical
model execution.

Full reconstruction validates numerical parameters and
model-specific structural invariants.

### Artifact Sizes

| Experiments | Numerical payload | Complete artifact |
|---|---:|---:|
| E01 / E04 | 96 B | 256 B |
| E07 | 184 B | 344 B |
| E03 / E06 | 1348 B | 1508 B |
| E09 | 2052 B | 2212 B |
| E10 | 14596 B | 14756 B |

Gradient boosting artifact size depends on fitted tree topology:

```math
S=180+4T+24N
```

Where `T` is the tree count and `N` is the total node count.

Numerical payload sizes exclude executable size, allocator
overhead and external vocabulary storage.

## Feature Configuration

| Feature | Description |
|---|---|
| `all` | Complete inference configuration |
| `logistic` | Logistic regression |
| `boosting` | Gradient boosting |
| `mlp` | Multilayer perceptron |
| `cnn` | Siamese CNN and sequence representation |
| `lexical` | Lexical representation route |
| `structural` | Structural representation route |
| `hybrid` | Hybrid representation route |
| `artifact` | Binary model persistence |

The default configuration enables `all`.

Numerical model families can operate on pre-extracted feature
vectors without enabling their typed extraction routes.

### Isolated Build

```bash
cargo build -p aivora-inference \
    --release \
    --no-default-features \
    --features logistic,lexical,artifact
```

## Dependencies

| Dependency | Purpose |
|---|---|
| `aivora-representation` | Canonical model inputs and identities |
| `sha2` | Optional artifact integrity verification |

Dependency versions are managed by the workspace.

## Usage

### Native Inference

```rust
use aivora_inference::{
    InferenceResult,
    lexical_logistic_regression,
};

fn main() -> InferenceResult<()> {
    let model = lexical_logistic_regression(
        [0.125; 11],
        -0.25,
        0.5,
    )?;

    let output = model.forward(&[0.75; 11])?;

    println!("Score: {}", output.score_value());
    println!("Class: {}", output.class());

    Ok(())
}
```

The example uses synthetic parameters rather than a trained
classifier.

### Model Serialization

```rust
use aivora_inference::{
    ArtifactLimits,
    InferenceModel,
    InferenceResult,
    lexical_logistic_regression,
};

fn main() -> InferenceResult<()> {
    let native = lexical_logistic_regression(
        [0.125; 11],
        -0.25,
        0.5,
    )?;

    let model = InferenceModel::from(native);

    let artifact = model.to_artifact(
        ArtifactLimits::default(),
    )?;

    artifact.save_new("e01.aivora")?;

    Ok(())
}
```

### Load and Execute

```rust
use aivora_inference::{
    ArtifactLimits,
    InferenceResult,
    RepresentationKind,
    load_model,
};

fn main() -> InferenceResult<()> {
    let model = load_model(
        "e01.aivora",
        ArtifactLimits::default(),
    )?;

    let output = model.forward_features(
        RepresentationKind::Lexical,
        &[0.75; 11],
    )?;

    println!("Experiment: {}", output.experiment());
    println!("Score: {}", output.score_value());
    println!("Class: {}", output.class());

    Ok(())
}
```

## Safety and Integrity

The inference crate forbids unsafe Rust code.

Model and artifact validation includes:

- Numerical parameter finiteness.
- Exact dimensions and cardinality.
- Representation compatibility.
- Non-finite intermediate computation detection.
- Regression-tree topology validation.
- Vocabulary compatibility.
- Checked resource arithmetic.
- Bounded artifact loading.
- SHA-256 integrity verification.

Embedded SHA-256 verification establishes integrity, not
producer authenticity. Trusted external digests are supported
for independent artifact verification.

Resource limits constrain logical model dimensions and
artifact sizes rather than complete process memory.

## Testing

The recorded engineering validation includes:

| Test suite | Passed |
|---|---:|
| Core inference regression | 1071 |
| Unified model tests | 64 |
| Artifact tests | 98 |
| Core documentation tests | 22 |

**Total discovered unit tests: 1233.**

The final integrated unfiltered regression remains a separate
acceptance check.

### Quality Gates

```bash
cargo fmt --all -- --check

cargo clippy -p aivora-inference \
    --all-features --all-targets -- -D warnings

cargo test -p aivora-inference \
    --locked --all-features

cargo test -p aivora-inference \
    --locked --all-features --release

cargo test -p aivora-inference \
    --locked --all-features --profile tiny

cargo test -p aivora-inference \
    --locked --offline --all-features
```

### Feature Isolation

```bash
cargo test -p aivora-inference \
    --no-default-features

cargo test -p aivora-inference \
    --no-default-features \
    --features artifact
```

Individual model families can be tested independently through
their corresponding Cargo features.

## Documentation

Generate the complete API documentation:

```bash
RUSTDOCFLAGS="-D warnings" \
cargo doc -p aivora-inference \
    --all-features \
    --no-deps \
    --document-private-items \
    --open
```

## License

Governed by the repository-level licensing terms.

---

**Aivora AI — Sovereign Engine**

Native computation. Explicit numerical contracts.
Reproducible machine learning.
