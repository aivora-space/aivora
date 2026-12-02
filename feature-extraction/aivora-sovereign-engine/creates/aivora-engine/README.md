
# Aivora Engine

![Language](https://img.shields.io/badge/language-Rust-FE0A62)
![Edition](https://img.shields.io/badge/edition-2024-FE0A62)
![Architecture](https://img.shields.io/badge/architecture-native-FE0A62)
![Experiments](https://img.shields.io/badge/experiments-10-FE0A62)
![Execution](https://img.shields.io/badge/execution-offline-FE0A62)
![Safety](https://img.shields.io/badge/unsafe-forbidden-FE0A62)
![Instrumentation](https://img.shields.io/badge/instrumentation-native-FE0A62)

**Aivora AI — Sovereign Engine / Research Division**

Unified native source-to-prediction execution for
resource-constrained, fully local machine learning.

---

## Overview

`aivora-engine` provides the public orchestration interface of the
Aivora Sovereign Engine.

The library connects canonical source validation, lexical and
structural representations, sequence encoding, verified model
artifacts, and native machine-learning inference through a single
strongly typed execution interface.

Its purpose is to make locally executed predictive intelligence
available to applications without requiring external inference
services, Python interpreters, external machine-learning runtimes,
or network connectivity during prediction.

The engine supports ten experimental configurations across four
representation strategies and four mathematical model families.

It is designed to serve as the shared execution foundation for:

- Command-line applications.
- Reproducible scientific benchmarking.
- Native desktop applications.
- Embedded local analytical workflows.
- Resource-constrained machine-learning research.

The library does not train models or independently implement
representation and inference algorithms. Instead, it coordinates
the canonical components of the sovereign execution architecture.

---

## Design Principles

| Principle | Implementation |
|-----------|----------------|
| Sovereignty | Local native prediction |
| Integrity | Verified model artifact initialization |
| Privacy | No source-code transmission |
| Numerical preservation | Original logits, scores and decisions |
| Modularity | Feature-controlled experimental configurations |
| Resource awareness | Bounded source and artifact inputs |
| Reproducibility | Canonical representation and inference |
| Observability | Optional native execution instrumentation |
| Safety | Typed errors and forbidden unsafe code |
| Portability | Platform-independent library architecture |

Sovereignty is treated as an execution property rather than a
requirement to minimize every resource independently.

Predictive quality, resource consumption, reproducibility, and
deployment feasibility must be evaluated together.

---

## Architecture

```mermaid
flowchart TD
    CLI["Command-line interface"]
    BENCH["Scientific benchmark"]
    GUI["Native desktop application"]

    CLI --> API
    BENCH --> API
    GUI --> API

    subgraph ENGINE["Aivora Engine"]
        API["Public SDK"]
        CFG["Verified configuration"]
        INPUT["Source-pair validation"]
        REP["Representation dispatch"]
        INF["Native inference"]
        OUTPUT["Validated prediction"]

        API --> CFG
        API --> INPUT
        INPUT --> REP
        REP --> INF
        INF --> OUTPUT
    end

    CFG --> ART["Model artifact"]
    CFG --> VOC["Optional vocabulary"]

    REP --> LEX["Lexical representation"]
    REP --> AST["Structural representation"]
    REP --> HYB["Hybrid representation"]
    REP --> SEQ["Sequence representation"]

    INF --> LR["Logistic regression"]
    INF --> GB["Gradient boosting"]
    INF --> MLP["Multilayer perceptron"]
    INF --> CNN["Siamese CNN"]

    classDef accent fill:#FE0A62,stroke:#FE0A62,color:#ffffff;
    class API,OUTPUT accent;
```

The engine is an orchestration layer, not an independent
mathematical implementation.

Canonical representation and inference behavior remains owned
by the corresponding lower-level crates.

---

## Workspace Structure

```text
aivora-engine/
├── Cargo.toml
├── README.md
├── src/
│   ├── lib.rs
│   ├── config.rs
│   ├── error.rs
│   ├── input.rs
│   ├── output.rs
│   ├── engine.rs
│   └── instrumentation.rs
└── tests/
    ├── common/
    │   └── mod.rs
    ├── configuration.rs
    ├── integration.rs
    ├── instrumentation.rs
    └── symmetry.rs
```

### Module Responsibilities

| Module | Responsibility |
|--------|----------------|
| `lib.rs` | Public SDK façade |
| `config.rs` | Configuration and artifact identity |
| `error.rs` | Unified typed operational errors |
| `input.rs` | Borrowed source input and validation |
| `output.rs` | Lossless native prediction output |
| `engine.rs` | Verified initialization and execution |
| `instrumentation.rs` | Optional native timing |

---

## Internal Dependencies

```mermaid
flowchart TD
    ENGINE["aivora-engine"]

    ENGINE --> LEXER["aivora-lexer"]
    ENGINE --> REP["aivora-representation"]
    ENGINE --> INF["aivora-inference"]

    REP --> LEX["aivora-lexical"]
    REP --> AST["aivora-ast"]

    LEX --> LEXER
    LEX --> MATH["aivora-math"]
    AST --> MATH

    INF --> REP
    INF --> MATH

    classDef accent fill:#FE0A62,stroke:#FE0A62,color:#ffffff;
    class ENGINE accent;
```

The engine introduces no independent third-party runtime
dependency of its own.

Lower-level crates may depend on external Rust libraries.
Their inclusion depends on the selected feature configuration.

Dependency-tree inspection and release-distribution measurements
must be performed for each independently compiled candidate.

---

## Experimental Configurations

| ID | Representation | Model | Input | Feature |
|----|----------------|-------|-------|---------|
| E01 | Lexical | LR | 11 features | `e01` |
| E02 | Lexical | GB | 11 features | `e02` |
| E03 | Lexical | MLP | 11 features | `e03` |
| E04 | Structural | LR | 11 features | `e04` |
| E05 | Structural | GB | 11 features | `e05` |
| E06 | Structural | MLP | 11 features | `e06` |
| E07 | Hybrid | LR | 22 features | `e07` |
| E08 | Hybrid | GB | 22 features | `e08` |
| E09 | Hybrid | MLP | 22 features | `e09` |
| E10 | Sequence | CNN | Token pairs | `e10` |

The experimental identity determines the canonical
representation, model architecture, numerical contract, and
artifact compatibility requirements.

Equal feature counts do not imply equivalent experimental
representations.

The engine rejects a verified artifact when its experimental
identity differs from the configured identity.

---

## Feature Configuration

The engine supports independently selected experimental builds.

An application requiring only E01 can declare:

```toml
[dependencies.aivora-engine]
path = "../../creates/aivora-engine"
default-features = false
features = ["e01"]
```

An application requiring E10 can declare:

```toml
[dependencies.aivora-engine]
path = "../../creates/aivora-engine"
default-features = false
features = ["e10"]
```

The dependency path must be adjusted to the consuming crate's
position within the workspace.

Cargo features are additive. A workspace build can unify features
requested by multiple packages.

Independent experimental release builds should therefore be
performed explicitly rather than inferred from a workspace-wide
build.

### Complete Development Build

```bash
cargo build -p aivora-engine --all-features
```

### Individual Experimental Build

```bash
cargo build \
    --release \
    -p aivora-engine \
    --no-default-features \
    --features e01
```

Building the library does not produce a standalone executable.

Executable distribution size must be measured using the actual
consuming CLI or application package.

---

## Public SDK

The primary public types are available directly from the crate
root.

```rust
use aivora_engine::{
    ArtifactIdentity,
    Engine,
    EngineConfig,
    EngineError,
    EngineOutput,
    ExperimentId,
    SourcePair,
};
```

### Core Operations

| Operation | Responsibility |
|-----------|----------------|
| `ArtifactIdentity::new` | Trusted artifact identity |
| `EngineConfig::new` | Configuration validation |
| `Engine::load` | Verified initialization |
| `Engine::predict` | Borrowed source-pair execution |
| `Engine::predict_text` | UTF-8 source execution |
| `Engine::predict_bytes` | Raw byte execution |
| `Engine::predict_measured` | Instrumented execution |
| `Engine::config` | Immutable configuration access |

The engine exposes immutable model metadata without providing
a public operation to modify the loaded model's learned
parameters or classification threshold.

---

## Quick Start

### Initialize a Verified Numerical Model

```rust
use std::path::PathBuf;

use aivora_engine::{
    ArtifactIdentity,
    Engine,
    EngineConfig,
    EngineResult,
    ExperimentId,
};

fn compare(
    artifact_path: PathBuf,
    expected_digest: [u8; 32],
) -> EngineResult<()> {
    let identity = ArtifactIdentity::new(
        artifact_path,
        expected_digest,
    )?;

    let config = EngineConfig::new(
        ExperimentId::E01,
        identity,
        None,
    )?;

    let engine = Engine::load(config)?;

    let output = engine.predict_text(
        "def square(x): return x * x",
        "def square(n): return n * n",
    )?;

    println!("Logit: {}", output.logit());
    println!("Score: {}", output.score_value());
    println!("Threshold: {}", output.threshold_value());
    println!("Class: {}", output.class_id());

    Ok(())
}
```

The example requires a compatible E01 artifact, an independently
trusted SHA-256 digest, and an E01-enabled engine build.

The expected digest must come from a trusted experimental or
release manifest.

It must not be obtained solely by hashing an untrusted artifact
immediately before loading it.

---

## Sequence-Based Model Initialization

Sequence-based CNN execution requires a compatible vocabulary.

```rust
use std::path::PathBuf;

use aivora_engine::{
    ArtifactIdentity,
    Engine,
    EngineConfig,
    EngineResult,
    ExperimentId,
};

fn initialize_cnn(
    model_path: PathBuf,
    vocabulary_path: PathBuf,
    expected_digest: [u8; 32],
) -> EngineResult<Engine> {
    let identity = ArtifactIdentity::new(
        model_path,
        expected_digest,
    )?;

    let config = EngineConfig::new(
        ExperimentId::E10,
        identity,
        Some(vocabulary_path),
    )?;

    Engine::load(config)
}
```

The vocabulary is decoded through the canonical representation
library and verified against the vocabulary identity embedded
in the verified native model artifact.

A vocabulary with incompatible identity is rejected.

---

## Engine Lifecycle

```mermaid
stateDiagram-v2
    [*] --> Configuration

    Configuration --> Verification
    Configuration --> Rejected

    Verification --> Initialized
    Verification --> Rejected

    Initialized --> Prediction

    Prediction --> Success
    Prediction --> Failure

    Success --> Initialized
    Failure --> Initialized

    Initialized --> Released

    Rejected --> [*]
    Released --> [*]
```

### Initialization

Initialization is responsible for:

1. Validating engine configuration.
2. Verifying model artifact integrity.
3. Decoding the canonical model artifact.
4. Verifying experimental identity.
5. Verifying representation availability.
6. Loading and verifying vocabulary, when required.

Initialization is performed once per engine instance.

### Prediction

Each prediction performs:

1. Canonical source validation.
2. Experiment-specific representation extraction.
3. Native mathematical inference.
4. Validated output construction.

The engine reuses immutable model and vocabulary storage across
independent predictions.

Submitted source fragments and intermediate representations are
not retained between prediction calls.

---

## Source Input Contract

| Property | Contract |
|----------|----------|
| Source encoding | UTF-8 |
| Maximum size per source | 65,536 bytes |
| Maximum combined input | 131,072 bytes |
| Ownership | Borrowed |
| Source execution | Never |
| Automatic truncation at input boundary | None |
| Automatic text normalization | None |

Source limits are expressed in encoded bytes rather than
Unicode character counts.

The input boundary does not independently guarantee syntactic
validity.

Representation-specific acceptance rules remain the
responsibility of the canonical representation pipeline.

Sequence models may apply their own canonical token retention
and truncation policy after source validation.

### Borrowed Input

```rust,ignore
use aivora_engine::SourcePair;

let first = String::from("x = 1");
let second = String::from("y = 2");

let pair = SourcePair::from_text(
    &first,
    &second,
);

let validated = pair.validate().unwrap();

assert_eq!(
    validated.first().as_ptr(),
    first.as_ptr(),
);
```

Source-pair creation and validation require no source-code
copying.

This does not imply allocation-free representation extraction
or inference.

---

## Prediction Contract

Successful native predictions preserve:

| Property | Meaning |
|----------|---------|
| Experiment | Canonical experimental identity |
| Representation | Model-input representation |
| Model family | Native mathematical architecture |
| Native logit | Original numerical precision |
| Score | Finite value in the interval [0, 1] |
| Threshold | Verified artifact decision threshold |
| Class | Canonical binary decision |
| Signed margin | Score minus threshold |

The original native inference result remains accessible through
`EngineOutput::as_model_output`.

The engine does not independently recalculate sigmoid values,
round scores, or optimize classification thresholds.

### Binary Decision

The canonical classification policy is:

```text
positive = score >= threshold
negative = score < threshold
```

Classification is performed by the canonical inference library.

Applications should display the native decision rather than
recompute it using rounded presentation values.

A similarity score is not automatically a calibrated probability
of plagiarism, authorship, or academic misconduct.

---

## Error Handling

The engine exposes `EngineResult<T>` as its operational result
contract.

```rust
use aivora_engine::{Engine, SourcePair};

fn compare(engine: &Engine) {
    let pair = SourcePair::new(
        &[0xFF],
        b"x = 1",
    );

    match engine.predict(pair) {
        Ok(output) => {
            println!("{}", output.score_value());
        }

        Err(error) => {
            eprintln!("{}", error.code());
        }
    }
}
```

### Operational Categories

| Category | Responsibility |
|----------|----------------|
| Configuration | Initialization configuration |
| Input | Source encoding and size |
| Artifact | Model loading and verification |
| Vocabulary | Vocabulary loading and identity |
| Representation | Canonical input construction |
| Inference | Native mathematical execution |
| Resource | Recoverable resource failures |

Representative diagnostic identifiers include:

```text
ENGINE_CONFIGURATION
ENGINE_SOURCE_VALIDATION
ENGINE_ARTIFACT
ENGINE_EXPERIMENT_MISMATCH
ENGINE_MISSING_VOCABULARY
ENGINE_UNEXPECTED_VOCABULARY
ENGINE_VOCABULARY_IO
ENGINE_VOCABULARY_TOO_LARGE
ENGINE_VOCABULARY
ENGINE_VOCABULARY_MISMATCH
ENGINE_REPRESENTATION
ENGINE_INFERENCE
ENGINE_ALLOCATION
```

Diagnostic identifiers provide a structured classification
boundary for application interfaces and scientific records.

Operational failures must never be counted as successful
negative predictions.

Upstream error sources remain available for controlled
diagnostic inspection.

---

## Native Instrumentation

The engine provides two execution modes.

```mermaid
flowchart TD
    SOURCE["Borrowed source pair"]

    SOURCE --> NORMAL["Ordinary prediction"]
    SOURCE --> MEASURED["Measured prediction"]

    NORMAL --> PIPELINE
    MEASURED --> PIPELINE

    subgraph PIPELINE["Shared mathematical execution"]
        VALIDATE["Source validation"]
        REPRESENT["Representation extraction"]
        INFER["Native inference"]

        VALIDATE --> REPRESENT
        REPRESENT --> INFER
    end

    PIPELINE --> RESULT["Predictive result"]
    PIPELINE -. "Measured execution only" .-> TIME["Timing report"]

    classDef accent fill:#FE0A62,stroke:#FE0A62,color:#ffffff;
    class PIPELINE,RESULT accent;
```

Both modes execute the same canonical mathematical pipeline.

Ordinary execution does not perform instrumentation clock
reads.

Measured execution collects individual stage durations and an
independently measured total duration.

### Instrumented Prediction

```rust
use aivora_engine::{
    Engine,
    ExecutionStage,
};

fn inspect(engine: &Engine) {
    let measured = engine.predict_text_measured(
        "x = 1",
        "y = 2",
    );

    for stage in ExecutionStage::ALL {
        println!(
            "{}: {:?} ns",
            stage,
            measured.timings().elapsed_ns(stage),
        );
    }

    println!(
        "Total: {} ns",
        measured.timings().total_ns(),
    );

    match measured.result() {
        Ok(output) => {
            println!("Score: {}", output.score_value());
        }

        Err(error) => {
            eprintln!("{}", error.code());
        }
    }
}
```

### Timing Boundaries

| Operation | Steady-state prediction timing |
|-----------|-------------------------------|
| Source validation | Included |
| Representation extraction | Included |
| Native inference | Included |
| Prediction construction | Included |
| Model initialization | Excluded |
| Vocabulary initialization | Excluded |
| Dataset loading | Excluded |
| Transport decoding | Excluded |
| Output serialization | Excluded |
| Terminal output | Excluded |
| Process startup | Excluded |

The instrumented total also includes instrumentation overhead.

The total is measured directly rather than reconstructed by
adding individual stage durations.

### Failed Execution

Timing reports retain the durations of all reached stages,
including a stage that returns an operational error.

An unreached stage is represented by `None`.

A measured zero-duration operation is represented by
`Some(Duration::ZERO)`.

The distinction prevents unreached stages from being interpreted
as successful zero-cost computations.

---

## Scientific Benchmark Integration

Primary end-to-end latency can be measured around an ordinary
prediction using a monotonic clock.

```rust
use std::hint::black_box;
use std::time::Instant;

use aivora_engine::{Engine, SourcePair};

fn measure(engine: &Engine, pair: SourcePair<'_>) {
    let started = Instant::now();

    let result = black_box(
        engine.predict(black_box(pair)),
    );

    let elapsed_ns = started.elapsed().as_nanos();

    println!("Elapsed: {elapsed_ns} ns");

    if let Err(error) = result {
        eprintln!("{}", error.code());
    }
}
```

Stage-level timing should be collected through instrumented
predictions as a separate diagnostic measurement mode.

Ordinary and instrumented latency observations must not be
combined into an indistinguishable timing population.

The scientific campaign should explicitly record:

- Experimental identity.
- Artifact and vocabulary identity.
- Executable identity.
- Build feature configuration.
- Hardware and operating-system metadata.
- Measurement mode.
- Dataset and partition identity.
- Execution status and diagnostic code.
- Observed latency.
- Distribution size.
- Peak resident memory.

The engine itself does not calculate dataset-level predictive
metrics, confidence intervals, Pareto frontiers, or model
selection decisions.

Those responsibilities belong to the experimental analysis
pipeline.

---

## Numerical Preservation and Symmetry

The canonical cross-runtime numerical acceptance tolerances are:

| Family | Absolute tolerance |
|--------|-------------------:|
| Logistic regression | 1e-8 |
| Gradient boosting | 1e-8 |
| Multilayer perceptron | 1e-5 |
| Siamese CNN | 1e-5 |

Binary classification agreement is required independently of
numerical tolerance.

These tolerances do not authorize changing numerical values,
learned parameters, or model thresholds.

Source-pair reversal is tested to identify orientation-dependent
representation or inference behavior.

Synthetic integration tests establish engineering invariants.
Scientific parity must additionally be established using the
approved trained artifacts and canonical validation dataset.

---

## Resource Ownership

The engine owns:

- One initialized native model.
- One immutable initialization configuration.
- One compatible vocabulary when required.

The engine borrows:

- The first submitted source buffer.
- The second submitted source buffer.

The engine constructs per request:

- A validated source-pair view.
- The required canonical representation.
- A native predictive result.
- Optional timing metadata.

The engine does not maintain an implicit representation cache.

Concurrent callers may share an initialized engine when the
compiled types satisfy the required `Send` and `Sync` contracts.

Application-level concurrency must remain bounded according to
available system resources.

Official single-threaded scientific measurements must not use
concurrent prediction execution.

---

## Security and Privacy

The native engine:

- Does not execute submitted source fragments.
- Does not require network connectivity during prediction.
- Does not upload submitted source code.
- Does not require an external ML runtime during prediction.
- Does not train models during execution.
- Does not modify loaded classification thresholds.
- Rejects incompatible model artifact identities.
- Validates source encoding and input-size limits.
- Applies serialized artifact resource limits.
- Uses typed operational error handling.
- Forbids unsafe code within the engine crate.

These properties describe the engine's implementation boundary.

They do not establish equivalent guarantees for every
application, dependency, operating-system service, or release
distribution.

A trusted digest establishes integrity relative to an expected
artifact identity. Publisher authenticity requires a trusted
distribution or signing mechanism.

The engine is not an operating-system sandbox.

---

## Verification

### Formatting

```bash
cargo fmt --all -- --check
```

### Complete Regression Suite

```bash
cargo test -p aivora-engine --all-features
```

### Strict Static Analysis

```bash
cargo clippy \
    -p aivora-engine \
    --all-targets \
    --all-features \
    -- -D warnings
```

### Independent Experimental Configurations

```bash
for experiment in e01 e02 e03 e04 e05 e06 e07 e08 e09 e10
do
    cargo test \
        -p aivora-engine \
        --no-default-features \
        --features "$experiment" || exit 1

    cargo clippy \
        -p aivora-engine \
        --all-targets \
        --no-default-features \
        --features "$experiment" \
        -- -D warnings || exit 1
done
```

### Minimal Configuration

```bash
cargo test \
    -p aivora-engine \
    --no-default-features
```

### API Documentation

```bash
cargo doc \
    -p aivora-engine \
    --all-features \
    --no-deps \
    --open
```

---

## Acceptance Test Organization

| Suite | Purpose |
|-------|---------|
| Configuration | Public configuration and input contract |
| Integration | Verified source-to-prediction execution |
| Instrumentation | Timing and result preservation |
| Symmetry | Source-order invariance |

External tests consume the public engine API as independent
application crates.

Synthetic fixtures are generated through the canonical
artifact serializer and require no access to trained models or
scientific evaluation datasets.

Passing engineering tests does not replace:

- Trained-artifact numerical parity.
- End-to-end validation dataset execution.
- Scientific performance measurement.
- Independent release distribution verification.
- Cross-platform application acceptance.

---

## Scope and Limitations

The native engine performs pairwise source-code similarity
prediction.

It does not independently provide:

- Repository-wide candidate discovery.
- Model training or hyperparameter optimization.
- Automatic model selection.
- Dataset ingestion.
- Statistical performance analysis.
- Graphical user interfaces.
- Network APIs.
- Application installation or updating.
- A calibrated determination of academic misconduct.

These responsibilities are intentionally separated from the
core mathematical execution library.

---

## Aivora AI

Aivora explores resource-conscious native machine learning as
an execution foundation for locally controlled intelligence.

The Sovereign Engine investigates the relationship between
predictive quality, representation complexity, computational
cost, model distribution, and operational independence.

Its architecture is designed to support the transition from
remote inference dependencies toward computational systems
capable of performing meaningful analytical work directly
within the user's environment.

**Intelligence should be capable of operating where its data
already resides.**

---
