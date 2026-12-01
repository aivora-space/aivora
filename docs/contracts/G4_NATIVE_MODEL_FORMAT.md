# AIVORA-MODEL-01

## Purpose

Versioned native serialization format for the ten experimental
models of Aivora Sovereign Engine V2.

The format supports inference without Python, PyTorch,
scikit-learn, network access, or external ML runtimes.

## General encoding

- Byte order: little-endian.
- Floating-point encoding: IEEE 754.
- Maximum artifact size: 262144 bytes.
- External integrity verification: SHA-256.
- Classification rule: score >= threshold.
- Nonfinite parameters are forbidden.

## Header

| Offset | Size | Type | Field |
|--------|------|------|-------|
| 0 | 8 | bytes | Magic AIVMOD01 |
| 8 | 2 | u16 | Schema version |
| 10 | 1 | u8 | Model identifier |
| 11 | 1 | u8 | Algorithm family |
| 12 | 4 | u32 | Payload length |
| 16 | 8 | f64 | Classification threshold |
| 24 | 32 | bytes | Vocabulary digest |

Header size: 56 bytes.

Schema version: 1.

The vocabulary digest must be zero for numerical models
and nonzero for E10.

## Model registry

| ID | Representation | Algorithm | Input width |
|----|----------------|-----------|-------------|
| 1 | Lexical | Logistic Regression | 11 |
| 2 | Lexical | Gradient Boosting | 11 |
| 3 | Lexical | MLP | 11 |
| 4 | Structural | Logistic Regression | 11 |
| 5 | Structural | Gradient Boosting | 11 |
| 6 | Structural | MLP | 11 |
| 7 | Hybrid | Logistic Regression | 22 |
| 8 | Hybrid | Gradient Boosting | 22 |
| 9 | Hybrid | MLP | 22 |
| 10 | Sequential | Siamese CNN | 1024 |

## Family 1: Logistic Regression

Payload:

- Bias: f64.
- Weight vector: N consecutive f64 values.

Inference:

    z = bias + sum(weight[i] * input[i])
    score = sigmoid(z)

## Family 2: Gradient Boosting

Payload prefix:

- Initial raw prediction: f64.
- Learning rate: f64.
- Tree count: u16.

Each tree begins with its node count as u16.

Each node occupies 24 bytes.

| Field | Type |
|-------|------|
| Feature index | i16 |
| Left child | u16 |
| Right child | u16 |
| Reserved | u16 |
| Split threshold | f64 |
| Leaf value | f64 |

Leaf feature index: -1.
Absent child: 65535.
Reserved field: 0.

Maximum tree count: 128.
Maximum nodes per tree: 31.
Maximum tree depth: 4.

Input features are converted to f32 before comparison
against f64 split thresholds.

## Family 3: Multilayer Perceptron

Architecture:

    N -> 16 -> 8 -> 1

Activation: ReLU in hidden layers.

Payload order:

1. First layer weights [16, N].
2. First layer biases [16].
3. Second layer weights [8, 16].
4. Second layer biases [8].
5. Output weights [1, 8].
6. Output bias [1].

All parameters use f32 and row-major order.

The final logit is transformed using a sigmoid.

## Family 4: Siamese CNN

Architecture:

- Vocabulary capacity: 128.
- Sequence length: 1024.
- Window mask length: 1022.
- Embedding dimension: 16.
- Convolution filters: 32.
- Kernel width: 3.
- Shared branch parameters.
- ReLU activation.
- Masked global maximum pooling.
- Absolute difference comparison.
- Single-output dense layer.

Payload order:

1. Embedding weights [128, 16].
2. Convolution weights [32, 16, 3].
3. Convolution biases [32].
4. Output weights [1, 32].
5. Output bias [1].

All parameters use f32 and row-major order.

The PAD embedding must contain only zeros.

Invalid convolution windows must not contribute to
global maximum pooling.

A branch with no valid windows produces a zero vector.

Vocabulary compatibility is checked during inference.

## Integrity and validation

The loader validates:

- Artifact size.
- External SHA-256.
- Magic and schema version.
- Model and algorithm compatibility.
- Payload length.
- Threshold range.
- Parameter finiteness.
- Tree topology and maximum depth.
- Vocabulary digest requirements.
- Absence of trailing bytes.

## Numerical parity requirements

| Family | Absolute score tolerance |
|--------|--------------------------|
| Logistic Regression | 1e-8 |
| Gradient Boosting | 1e-8 |
| MLP | 1e-5 |
| Siamese CNN | 1e-5 |

Required classification agreement: 100 percent.

The primary validation partition is used for
engineering parity verification.

The test partition remains reserved for G6.

## Status

Implemented and validated against all ten trained models.
Final validation parity: 95790 predictions, zero numerical
failures and zero classification mismatches.
E10 uses the documented decision boundary stabilization amendment.
