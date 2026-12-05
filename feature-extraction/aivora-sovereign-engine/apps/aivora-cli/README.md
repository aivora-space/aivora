
# Aivora CLI

**Sovereign machine intelligence, directly from your terminal.**

[![Rust](https://img.shields.io/badge/Rust-Native-black?logo=rust)](https://www.rust-lang.org/)
![Version](https://img.shields.io/badge/version-0.1.0-fe0a62)
![Execution](https://img.shields.io/badge/execution-local-111111)
![Interface](https://img.shields.io/badge/interface-CLI-fe0a62)

Part of the [Aivora AI](https://aivora.space) research ecosystem.

---

## Overview

Aivora CLI is the public command-line interface of the
Aivora Sovereign Engine.

It enables developers and researchers to perform native
source-code similarity analysis directly from the terminal.

The application integrates the canonical representation
and inference libraries into a user-facing executable,
without requiring cloud-based inference or a Python
inference runtime.

## Features

- Pairwise source-code comparison.
- Native machine-learning inference.
- Model inspection.
- Experimental model discovery.
- Explicit artifact integrity verification.
- Machine-readable JSON output.
- Feature-isolated experimental builds.
- Local execution.

## Architecture

```text
Source A        Source B
    |               |
    +-------+-------+
            |
            v
        Aivora CLI
            |
            +-- Argument validation
            +-- Configuration resolution
            +-- Source input
            +-- Model verification
            |
            v
       Aivora Engine
            |
            +-- Representation
            +-- Native inference
            |
            v
       Analysis output
```

The CLI does not implement its own independent
representation or prediction algorithms.

These responsibilities belong to the shared native
libraries of the Aivora Sovereign Engine.

## Requirements

- Rust and Cargo.
- A compatible native compilation toolchain.
- A compatible native model artifact.
- The trusted SHA-256 digest of that artifact.
- A canonical vocabulary when using E10.

## Build from source

Run all commands from the
`aivora-sovereign-engine` workspace.

### Recommended E10 build

```bash
cargo build \
    -p aivora-cli \
    --release \
    --no-default-features \
    --features e10 \
    --locked
```

E10 is the Siamese CNN candidate used by
Aivora Studio v0.1.0.

### Build with all experimental candidates

```bash
cargo build \
    -p aivora-cli \
    --release \
    --all-features \
    --locked
```

The generated executable is normally located at:

```text
target/release/aivora
```

On Windows:

```text
target/release/aivora.exe
```

## Getting started

```bash
./target/release/aivora --version
./target/release/aivora --help
```

## Commands

| Command | Description |
|---------|-------------|
| `compare` | Compare two source files |
| `inspect` | Inspect a model configuration |
| `models` | List compiled experimental candidates |
| `help` | Display command documentation |
| `version` | Display version information |

### List available models

```bash
./target/release/aivora models
```

### List models as JSON

```bash
./target/release/aivora models --format json
```

### Compare two source files

Define the paths and independently trusted model
digest corresponding to your deployment artifacts.

```bash
export MODEL_PATH="/path/to/E10.bin"
export VOCABULARY_PATH="/path/to/vocabulary.json"
export TRUSTED_SHA256="YOUR_TRUSTED_MODEL_DIGEST"
```

Replace the example values before execution.

```bash
./target/release/aivora compare \
    source_a.py \
    source_b.py \
    --experiment E10 \
    --model "$MODEL_PATH" \
    --model-sha256 "$TRUSTED_SHA256" \
    --vocabulary "$VOCABULARY_PATH"
```

### JSON output

```bash
./target/release/aivora compare \
    source_a.py \
    source_b.py \
    --experiment E10 \
    --model "$MODEL_PATH" \
    --model-sha256 "$TRUSTED_SHA256" \
    --vocabulary "$VOCABULARY_PATH" \
    --format json
```

JSON output is intended for integration with
external tools, scripts and automated workflows.

### Inspect a model

```bash
./target/release/aivora inspect \
    --experiment E10 \
    --model "$MODEL_PATH" \
    --model-sha256 "$TRUSTED_SHA256" \
    --vocabulary "$VOCABULARY_PATH"
```

Inspect mode does not require source file arguments.

## Model configuration

| Argument | Purpose |
|----------|---------|
| `--experiment` | Select experimental identity |
| `--model` | Native model artifact |
| `--model-sha256` | Trusted artifact digest |
| `--vocabulary` | Canonical vocabulary for E10 |
| `--format` | Output format |

For numerical experiments E01–E09, use the
corresponding model artifact without a vocabulary.

The selected candidate must be enabled in the
compiled executable.

Consult `aivora --help` for the complete command
interface.

## Experimental model families

| Family | Description |
|--------|-------------|
| LR | Logistic Regression |
| GB | Gradient Boosting |
| MLP | Multilayer Perceptron |
| CNN | Convolutional Neural Network |

Aivora combines numerical and sequence-based
representations with native model execution.

The CLI exposes experimental candidates according
to the features included at build time.

## Artifact integrity

Native model artifacts are part of a versioned
deployment configuration.

When configuring an explicit model:

1. Select the correct experimental identity.
2. Locate the corresponding native model artifact.
3. Obtain its trusted SHA-256 digest.
4. Supply the matching vocabulary when required.
5. Keep all artifacts associated with the same
   validated deployment configuration.

A digest calculated from an arbitrary local file
does not independently establish its authenticity.

## Local execution

Aivora CLI performs inference through the native
Sovereign Engine.

Its inference architecture does not require:

- A remote inference API.
- A cloud-hosted model.
- A Python inference service.
- A large language model.

Source files are provided directly to the local
execution interface.

## Interpretation and limitations

Aivora estimates source-code similarity using
learned representations and trained classifiers.

Its predictions should not be interpreted as
conclusive proof of plagiarism, authorship or
semantic equivalence.

Results must be considered within the limitations
of the training dataset, supported source inputs,
representation strategy and experimental protocol.

Aivora is intended to support technical analysis,
not replace human judgment.

## Source organization

```text
aivora-cli/
├── Cargo.toml
├── README.md
├── src/
│   ├── args.rs
│   ├── commands.rs
│   ├── config.rs
│   ├── error.rs
│   ├── input.rs
│   ├── lib.rs
│   ├── main.rs
│   └── output.rs
└── tests/
    ├── arguments.rs
    ├── configuration.rs
    ├── input.rs
    ├── integration.rs
    └── output.rs
```

## Verification

### Unit and integration tests

```bash
cargo test \
    -p aivora-cli \
    --all-features \
    --locked
```

### Static analysis

```bash
cargo clippy \
    -p aivora-cli \
    --all-targets \
    --all-features \
    --locked \
    -- -D warnings
```

### Isolated experimental verification

```bash
for experiment in e01 e02 e03 e04 e05 \
                  e06 e07 e08 e09 e10
do
    cargo test \
        -p aivora-cli \
        --no-default-features \
        --features "$experiment" \
        --locked || exit 1
done
```

## API documentation

```bash
cargo doc \
    -p aivora-cli \
    --all-features \
    --no-deps \
    --locked \
    --open
```

## Related components

- [Aivora Engine](../../creates/aivora-engine/)
- [Aivora Inference](../../creates/aivora-inference/)
- [Aivora Representation](../../creates/aivora-representation/)
- [Aivora Benchmark](../aivora-benchmark/)
- [Aivora Studio](../../../../aivora-studio/)
- [Reproducibility](../../../../REPRODUCIBILITY.md)

## Desktop experience

For a graphical source-code analysis environment,
use Aivora Studio.

Desktop releases are available through the
[official Aivora website](https://aivora.space).

---

**Aivora AI — Engineering Division, 2026.**

Your intelligence. Your infrastructure. Your rules.

[Official website](https://aivora.space)
