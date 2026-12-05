
# Aivora Benchmark

**Native execution. Controlled measurement. Scientific reproducibility.**

[![Rust](https://img.shields.io/badge/Rust-Native-black?logo=rust)](https://www.rust-lang.org/)
![Version](https://img.shields.io/badge/version-0.1.0-fe0a62)
![Protocol](https://img.shields.io/badge/protocol-NDJSON-111111)
![Experiments](https://img.shields.io/badge/experiments-E01--E10-fe0a62)

Part of the [Aivora AI](https://aivora.space) research ecosystem.

---

## Overview

`aivora-benchmark` is the native benchmarking executable
of the Aivora Sovereign Engine.

It provides a persistent, machine-readable execution
interface for controlled evaluation of source-code
similarity models.

Unlike Aivora Studio or the public command-line interface,
this application is designed primarily for scientific
orchestration, repeatable measurements and experimental
validation.

It executes inference using the native Rust engine,
without requiring a Python inference runtime.

## Responsibilities

- Initialize and verify native model artifacts.
- Validate experimental identity.
- Process sequential inference requests.
- Expose structured execution measurements.
- Support persistent worker execution.
- Provide initialization and resource-probe metadata.
- Separate protocol responses from process diagnostics.
- Support controlled evaluation of experiments E01–E10.

The benchmark does not train models, select candidates
or modify classification thresholds.

## Architecture

```text
Scientific Evaluation
        |
        | NDJSON / stdin
        v
aivora-benchmark
        |
        +-- Argument validation
        +-- Artifact verification
        +-- Protocol handling
        +-- Persistent worker
        |
        v
aivora-engine
        |
        +-- Source representation
        +-- Native inference
        +-- Instrumentation
        |
        v
Structured response / stdout
```

The application is a transport and measurement adapter.
Canonical representation and inference logic belong
to the Sovereign Engine libraries.

## Experimental configuration

| Experiments | Representation | Model family |
|-------------|----------------|--------------|
| E01–E09 | Numerical feature representations | LR, GB, MLP |
| E10 | Token sequences | Siamese CNN |

Model availability is determined by the Cargo features
enabled at compilation time.

## Build from source

Execute the following commands from the
`aivora-sovereign-engine` workspace.

### All experimental candidates

```bash
cargo build \
    -p aivora-benchmark \
    --release \
    --all-features \
    --locked
```

### Isolated E10 build

```bash
cargo build \
    -p aivora-benchmark \
    --release \
    --no-default-features \
    --features e10 \
    --locked
```

The executable is normally generated at:

```text
target/release/aivora-benchmark
```

On Windows, the executable includes the `.exe` extension.

## Command-line interface

```bash
./target/release/aivora-benchmark --help
./target/release/aivora-benchmark --version
```

### Arguments

| Argument | Description |
|----------|-------------|
| `--experiment` | Experimental identity, E01–E10 |
| `--model` | Native model artifact path |
| `--model-sha256` | Independently trusted SHA-256 digest |
| `--vocabulary` | Canonical vocabulary required by E10 |
| `--mode` | Execution mode: `ndjson` or `probe` |
| `--ready-handshake` | Emit an initialization readiness record |
| `--help` | Display command documentation |
| `--version` | Display executable version |

The vocabulary must not be supplied for numerical
experiments E01–E09.

## Execution modes

### NDJSON worker

The persistent worker initializes a verified model
and processes newline-delimited JSON requests through
standard input.

```bash
./target/release/aivora-benchmark \
    --experiment E10 \
    --model "$MODEL_PATH" \
    --model-sha256 "$TRUSTED_SHA256" \
    --vocabulary "$VOCABULARY_PATH" \
    --mode ndjson \
    --ready-handshake
```

The worker is intended to be controlled by the
scientific evaluation pipeline.

Request and response structures are defined in
[`src/protocol.rs`](src/protocol.rs).

### Initialization probe

Probe mode initializes and verifies the worker,
emits structured initialization metadata and exits.

```bash
./target/release/aivora-benchmark \
    --experiment E10 \
    --model "$MODEL_PATH" \
    --model-sha256 "$TRUSTED_SHA256" \
    --vocabulary "$VOCABULARY_PATH" \
    --mode probe
```

Before executing either example, define the model
and vocabulary paths and obtain the trusted digest
from the corresponding release manifest.

## Artifact integrity

Model verification requires an independently trusted
SHA-256 digest.

The model, experimental identity, vocabulary and
associated manifest must correspond to the same
deployment configuration.

Do not combine artifacts from incompatible experimental
or stabilization stages.

## Standard streams

| Stream | Responsibility |
|--------|----------------|
| `stdin` | Protocol requests |
| `stdout` | Structured responses and command output |
| `stderr` | Process-level diagnostics |

## Exit status

| Code | Meaning |
|------|---------|
| `0` | Successful process completion |
| `1` | Operational process failure |
| `2` | Invalid command-line invocation |

## Scientific interpretation

Benchmark measurements must be interpreted according
to the corresponding experimental protocol.

Native inference latency is not equivalent to:

- End-to-end desktop application latency.
- Worker initialization time.
- Process startup time.
- Protocol serialization overhead.
- Complete scientific evaluation runtime.

Resource consumption and timing measurements depend
on the execution environment, build configuration,
hardware and measurement procedure.

This application does not independently establish
predictive superiority over external models.

## Source organization

```text
aivora-benchmark/
├── Cargo.toml
├── README.md
├── src/
│   ├── args.rs
│   ├── error.rs
│   ├── lib.rs
│   ├── main.rs
│   ├── protocol.rs
│   ├── transport.rs
│   └── worker.rs
└── tests/
    ├── arguments.rs
    ├── integration.rs
    └── protocol.rs
```

## Verification

```bash
cargo test \
    -p aivora-benchmark \
    --all-features \
    --locked
```

### Static analysis

```bash
cargo clippy \
    -p aivora-benchmark \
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
        -p aivora-benchmark \
        --no-default-features \
        --features "$experiment" \
        --locked || exit 1
done
```

## API documentation

```bash
cargo doc \
    -p aivora-benchmark \
    --all-features \
    --no-deps \
    --locked \
    --open
```

## Related components

- [Aivora Engine](../../creates/aivora-engine/)
- [Aivora CLI](../aivora-cli/)
- [Aivora Parity](../aivora-parity/)
- [Aivora Extractor](../aivora-extractor/)
- [Scientific Evaluation](../../../../scientific-evaluation/)
- [Reproducibility](../../../../REPRODUCIBILITY.md)

---

**Aivora AI — Engineering Division, 2026.**

Your intelligence. Your infrastructure. Your rules.

[Official website](https://aivora.space)
