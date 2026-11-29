# Aivora AST

Canonical structural representation and feature extraction for the
Aivora Sovereign Engine.

## Overview

The library implements the AST-01 structural specification and the
F12-F22 experimental feature schema.

Python source code is parsed without execution using RustPython
Parser 0.4.0.

Structural fingerprints use SHA-256.

The numerical representation contains eleven validated binary64
values, occupying 88 bytes of numerical payload.

## Quick start

```rust
use aivora_ast::{extract_features, AstFeature};

let features = extract_features("x + 1", "y + 900").unwrap();

assert_eq!(features.as_array().len(), 11);

assert!(
    (features[AstFeature::NodeCosine] - 1.0).abs() <= 1e-12
);
```

## Architecture

The extraction pipeline consists of:

1. Source validation.
2. RustPython syntax parsing.
3. Iterative canonical AST projection.
4. SHA-256 subtree fingerprint computation.
5. Structural histogram and profile construction.
6. Numerical feature computation.

## Public extraction interfaces

- extract_features
- extract_features_bytes
- extract_features_from_trees
- extract_features_from_profiles

All extraction interfaces return typed results.

Invalid inputs do not produce fabricated feature vectors.

## Numerical contract

Feature identities, ordering and mathematical meanings are defined
by AST-01.

Cosine and Jaccard features express representational similarity.

Normalized difference features express numerical distance.

Structural agreement does not establish semantic equivalence or
prove plagiarism.

## Resource limits

- Maximum source size: 65536 bytes.
- Maximum canonical node count: 65536.
- Maximum canonical depth: 256.

Canonical tree limits are enforced during projection.

Parsing is not process-isolated by this library.

External supervision is required for hard timeouts, memory budgets
and containment of parser failures.

## Reproducibility

The canonical projection catalog and static traversal implementation
are generated from checksum-verified RustPython AST definitions.

Python development utilities are not required during runtime
feature extraction.

## Status

Functional implementation.

Full experimental validation and operational benchmarking pending.
