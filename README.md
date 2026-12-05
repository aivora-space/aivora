
<div align="center">

<img src="./aivora-studio/public/alvora_logo_pink.svg" width="110" alt="Aivora AI">

# Aivora AI

### Sovereign machine intelligence.

**Your intelligence. Your infrastructure. Your rules.**

A native research and engineering ecosystem for local,
machine-learning-powered source-code similarity analysis.

[Official Website](https://aivora.space) ·
[Desktop Application](./aivora-studio/) ·
[Scientific Reproducibility](./REPRODUCIBILITY.md) ·
[Documentation](./docs/)

![Version](https://img.shields.io/badge/release-0.1.0-fe0a62?style=flat-square)
![Rust](https://img.shields.io/badge/Rust-Native-111111?style=flat-square&logo=rust)
![Python](https://img.shields.io/badge/Python-Research-111111?style=flat-square&logo=python)
![Tauri](https://img.shields.io/badge/Tauri-Desktop-111111?style=flat-square&logo=tauri)
![React](https://img.shields.io/badge/React-Interface-111111?style=flat-square&logo=react)
![Inference](https://img.shields.io/badge/Inference-Local-fe0a62?style=flat-square)
![Research](https://img.shields.io/badge/Research-S1_Validation-fe0a62?style=flat-square)
![Tests](https://img.shields.io/badge/tests-4460_passing-fe0a62?style=flat-square)
![Doctests](https://img.shields.io/badge/doctests-182_passing-111111?style=flat-square)
![Configurations](https://img.shields.io/badge/configurations-20%2F20-fe0a62?style=flat-square)
![Rustdoc](https://img.shields.io/badge/Rustdoc-Strict_PASS-111111?style=flat-square)

</div>

---

## 01 / Introduction

Aivora is a research and engineering initiative exploring
the feasibility of compact, sovereign machine intelligence
through native software architecture, controlled
experimentation and local model execution.

Its first research application addresses supervised
Python source-code similarity classification.

Rather than relying on remote inference services or
large pretrained language models, Aivora investigates
how specialized representations, lightweight machine
learning models and native Rust execution can provide
useful analytical capabilities directly on user-controlled
infrastructure.

The project integrates the complete research lifecycle:

- Dataset acquisition and validation.
- Canonical source-code representation.
- Supervised machine learning.
- Native model serialization.
- Numerical parity verification.
- Controlled scientific evaluation.
- Command-line deployment.
- Cross-platform desktop integration.

Aivora originated as an undergraduate engineering
research project at Tecnológico de Monterrey,
Campus Puebla, Mexico.

It represents an exploration of a broader architectural
question:

> How much useful machine intelligence can be delivered
> through compact, specialized and locally executable
> systems?

---

## 02 / Research at a glance

<table>
  <tr>
    <td align="center">
      <h2>111,329</h2>
      Compatible source-code pairs
    </td>
    <td align="center">
      <h2>10</h2>
      Experimental candidates
    </td>
    <td align="center">
      <h2>92</h2>
      Training fits
    </td>
  </tr>
  <tr>
    <td align="center">
      <h2>287,370</h2>
      Native validation requests
    </td>
    <td align="center">
      <h2>07</h2>
      Native Rust libraries
    </td>
    <td align="center">
      <h2>01</h2>
      Desktop application
    </td>
  </tr>
</table>

### Selected model — E10

The E10 Siamese Convolutional Neural Network was selected
for desktop integration through the project's
multiobjective experimental selection protocol.

| Metric | Recorded S1 result |
|---|---:|
| Average Precision | **95.95%** |
| F1-score | **88.93%** |
| Recall | **90.11%** |
| Native p95 latency | **0.7092 ms** |
| Stored model parameters | **3,649** |
| Native validation coverage | **100%** |
| Reported validation request failures | **0** |

These results correspond to the documented S1 validation
campaign, completed on December 2, 2026.

The evaluation covered ten experimental candidates,
9,579 validation pairs and three execution repetitions.

The 287,370 requests represent repeated execution
measurements, not 287,370 independent source-code pairs.

Native latency was measured in a controlled WSL2
environment using a single logical CPU on an Intel
Core i7-13650HX processor.

The reported latency includes the measured native
processing stages and excludes process startup,
external I/O and desktop interface overhead.

**These are validation results, not independent
held-out test results.**

The reserved S2 test evaluation remains outstanding
in the documented evidence.

---

## 03 / The Aivora ecosystem

Aivora separates research, model development, native
execution and product integration into independently
defined architectural responsibilities.

```mermaid
flowchart TD
    A["Source Dataset"] --> B["Data Cleaning and Validation"]

    B --> C["Canonical Feature Extraction"]

    C --> D["Lexical Representation"]
    C --> E["Structural Representation"]
    C --> F["Hybrid Representation"]
    C --> G["Token Sequences"]

    D --> H["Model Training"]
    E --> H
    F --> H
    G --> H

    H --> I["Native Model Artifacts"]

    I --> J["Aivora Sovereign Engine"]

    J --> K["Aivora CLI"]
    J --> L["Aivora Benchmark"]
    J --> M["Aivora Parity"]
    J --> N["Aivora Studio"]

    L --> O["Scientific Evaluation"]
    M --> O

    classDef research fill:#f8f8fa,color:#111111,stroke:#d9dce3
    classDef native fill:#111111,color:#ffffff,stroke:#fe0a62
    classDef product fill:#fe0a62,color:#ffffff,stroke:#fe0a62

    class A,B,C,D,E,F,G,H,I,O research
    class J,K,L,M native
    class N product
```

The native engine provides a shared implementation
boundary between research artifacts and operational
applications.

Representation and inference are not independently
reimplemented in each user interface.

Instead, the applications consume the shared contracts
provided by the Rust libraries.

---

## 04 / Sovereign Engine V2

The Aivora Sovereign Engine is the native computational
foundation of the project.

It provides canonical source-code representation,
model artifact handling, native prediction and
execution instrumentation.

### Native libraries

| Library | Responsibility |
|---|---|
| [`aivora-math`](./feature-extraction/aivora-sovereign-engine/creates/aivora-math/) | Mathematical operations and similarity functions |
| [`aivora-lexer`](./feature-extraction/aivora-sovereign-engine/creates/aivora-lexer/) | Lexical analysis and token contracts |
| [`aivora-lexical`](./feature-extraction/aivora-sovereign-engine/creates/aivora-lexical/) | Lexical feature extraction |
| [`aivora-ast`](./feature-extraction/aivora-sovereign-engine/creates/aivora-ast/) | Abstract syntax tree analysis and structural representation |
| [`aivora-representation`](./feature-extraction/aivora-sovereign-engine/creates/aivora-representation/) | Canonical numerical and sequence representations |
| [`aivora-inference`](./feature-extraction/aivora-sovereign-engine/creates/aivora-inference/) | Model loading, artifact validation and native inference |
| [`aivora-engine`](./feature-extraction/aivora-sovereign-engine/creates/aivora-engine/) | Integrated execution and instrumentation |

### Native applications

| Application | Responsibility |
|---|---|
| [`aivora-cli`](./feature-extraction/aivora-sovereign-engine/apps/aivora-cli/) | Public command-line analysis interface |
| [`aivora-benchmark`](./feature-extraction/aivora-sovereign-engine/apps/aivora-benchmark/) | Persistent native benchmarking worker |
| [`aivora-extractor`](./feature-extraction/aivora-sovereign-engine/apps/aivora-extractor/) | Research data and representation extraction |
| [`aivora-parity`](./feature-extraction/aivora-sovereign-engine/apps/aivora-parity/) | Numerical verification between reference and native implementations |

The extractor application package includes additional
specialized executable entry points for the research
pipeline.

### Architectural principles

**Native execution**

Model inference is implemented in Rust without requiring
a Python inference runtime or a general-purpose machine
learning framework.

**Canonical representations**

Research and deployment use explicitly defined
representation contracts to reduce discrepancies
between training and operational execution.

**Artifact integrity**

Native model artifacts are associated with experimental
identities, schemas and cryptographic digests.

**Component isolation**

Libraries and application packages separate
computational responsibilities from transport,
presentation and research orchestration.

**Feature-isolated deployment**

Experimental model availability can be controlled
through Cargo compilation features.

**Local processing**

Native inference can operate without submitting
source-code inputs to a remote inference service.

---

## 05 / Aivora Studio

### Machine intelligence, made tangible.

Aivora Studio is the graphical desktop application
built on top of the Sovereign Engine.

It provides an interactive environment for comparing
source-code samples, inspecting representations and
exploring native machine-learning predictions.

The application integrates the selected E10 model
through the shared Rust execution architecture.

### Application capabilities

- Side-by-side source-code editing.
- Python syntax highlighting.
- Pairwise source-code comparison.
- Canonical representation analysis.
- Native machine-learning predictions.
- Visual classification reports.
- Interactive prediction visualizations.
- Local processing through the Rust backend.

### Technology

| Layer | Technology |
|---|---|
| Desktop runtime | Tauri 2 |
| User interface | React |
| Build system | Vite |
| Source-code editor | Monaco Editor |
| Native backend | Rust |
| Selected model | E10 Siamese CNN |

### Application architecture

```mermaid
flowchart LR
    A["React Interface"] --> B["Tauri Commands"]
    B --> C["Aivora Engine"]
    C --> D["Representation"]
    C --> E["Native Inference"]
    F["E10 Model Artifact"] --> E
    G["Canonical Vocabulary"] --> D
    C --> H["Analysis Response"]
    H --> A
```

Aivora Studio does not require a remote model inference
API for its native analysis workflow.

Operating-system components, WebView infrastructure
and third-party dependencies remain part of the
application's broader trust boundary.

For implementation details, see the
[Aivora Studio documentation](./aivora-studio/README.md).

### Desktop downloads

Release packages are intended for the following targets:

| Platform | Architecture | Distribution |
|---|---|---|
| macOS | Apple Silicon / ARM64 | DMG |
| Windows | x64 | MSI / EXE |
| Linux | AMD64 | AppImage / DEB |

<div align="center">

### [Download Aivora Studio](https://aivora.space/#downloads)

</div>

Consult the official release instructions for platform
compatibility, installation requirements and package
verification.

---

## 06 / Experimental methodology

The research investigates supervised agreement with
binary similarity labels obtained from the PoolC
source-code similarity dataset.

The classification target is agreement with the
dataset's labels.

It is not a formal determination of plagiarism,
authorship or semantic equivalence.

### Dataset composition

The primary compatible cohort contains 111,329
source-code pairs.

| Partition | Pairs |
|---|---:|
| Training | 92,253 |
| Validation | 9,579 |
| Reserved test | 9,497 |
| **Total** | **111,329** |

A separate normalized-overlap sensitivity cohort was
constructed to support additional research analysis.

The data preparation pipeline includes acquisition,
sampling, cleaning, compatibility checks, leakage
auditing and canonical representation extraction.

The primary and sensitivity cohorts must not be
treated as interchangeable evaluation populations.

### Experimental candidates

The experimental design combines three numerical
representation strategies with three supervised
classifier families.

| Representation | Logistic Regression | Gradient Boosting | MLP |
|---|:---:|:---:|:---:|
| Lexical | ✓ | ✓ | ✓ |
| Structural | ✓ | ✓ | ✓ |
| Hybrid | ✓ | ✓ | ✓ |

These combinations produce nine numerical experimental
candidates.

The tenth candidate, E10, uses a sequence-based
Siamese Convolutional Neural Network.

### E10 — Siamese CNN

E10 uses shared model weights to independently encode
the two source-code inputs.

The resulting representations are compared through
a symmetric absolute-difference operation.

```mermaid
flowchart TD
    A["Source A"] --> C["Canonical Token Sequence A"]
    B["Source B"] --> D["Canonical Token Sequence B"]

    C --> E["Shared Embedding and CNN"]
    D --> F["Shared Embedding and CNN"]

    E --> G["Global Representation A"]
    F --> H["Global Representation B"]

    G --> I["Absolute Difference"]
    H --> I

    I --> J["Binary Classification Head"]
    J --> K["Sigmoid Score"]
    K --> L["Frozen Decision Threshold"]
```

The architecture contains 3,649 stored model
parameters, including the fixed padding row.

The model is designed for compact execution rather
than general-purpose language understanding.

### Training and selection

The documented training campaign includes 92 fits
across exploration and confirmation stages.

Model selection considers predictive performance and
operational characteristics under the experimental
selection protocol.

E10 was selected through a multiobjective procedure
and subsequently integrated into the desktop
application.

The held-out S2 partition remains separate from the
S1 validation and model-selection process.

---

## 07 / Repository structure

```text
.
├── aivora-studio/
│   ├── src/
│   ├── src-tauri/
│   ├── tests/
│   └── README.md
│
├── baseline/
│   └── v1/
│
├── data-cleaning/
│   ├── config/
│   ├── reports/
│   ├── scripts/
│   └── tests/
│
├── feature-extraction/
│   └── aivora-sovereign-engine/
│       ├── apps/
│       │   ├── aivora-benchmark/
│       │   ├── aivora-cli/
│       │   ├── aivora-extractor/
│       │   └── aivora-parity/
│       │
│       ├── creates/
│       │   ├── aivora-ast/
│       │   ├── aivora-engine/
│       │   ├── aivora-inference/
│       │   ├── aivora-lexer/
│       │   ├── aivora-lexical/
│       │   ├── aivora-math/
│       │   └── aivora-representation/
│       │
│       ├── docs/
│       ├── tools/
│       └── Cargo.toml
│
├── model-training/
│   ├── config/
│   ├── deployment/
│   ├── deployment-canonical/
│   ├── src/
│   └── tests/
│
├── scientific-evaluation/
│   ├── config/
│   ├── src/
│   └── tests/
│
├── rust/
│   └── representation/
│
├── docs/
│   ├── contracts/
│   ├── evidence/
│   └── ...
│
├── REPRODUCIBILITY.md
└── README.md
```

### Directory responsibilities

| Directory | Purpose |
|---|---|
| `aivora-studio/` | Desktop product implementation |
| `baseline/` | Preserved historical research baseline |
| `data-cleaning/` | Dataset acquisition, preparation and validation |
| `feature-extraction/` | Native Rust engine and executable packages |
| `model-training/` | Training, model selection and native artifact export |
| `scientific-evaluation/` | Experimental orchestration and evaluation |
| `rust/` | Earlier representation implementation and research components |
| `docs/` | Scientific documentation, evidence and technical contracts |

Historical implementations are retained to support
traceability across research stages.

They must not be confused with the canonical V2
deployment implementation.

---

## 08 / Getting started

### Prerequisites

The required toolchain depends on which part of the
repository is being used.

| Component | Requirements |
|---|---|
| Sovereign Engine | Rust, Cargo and native compilation tools |
| Native CLI applications | Rust and Cargo |
| Aivora Studio | Rust, Node.js, npm and platform-specific Tauri prerequisites |
| Research pipeline | Python and the corresponding locked dependencies |

See the component-specific documentation for
additional requirements.

### Build the Sovereign Engine

From the repository root:

```bash
cd feature-extraction/aivora-sovereign-engine

cargo build \
    --workspace \
    --release \
    --locked
```

To build with all available experimental features:

```bash
cargo build \
    --workspace \
    --all-features \
    --release \
    --locked
```

### Build the public CLI

For an isolated E10 deployment:

```bash
cargo build \
    -p aivora-cli \
    --release \
    --no-default-features \
    --features e10 \
    --locked
```

The generated executable is normally located at:

```text
target/release/aivora
```

Inspect the available commands:

```bash
./target/release/aivora --help
```

List the compiled experimental candidates:

```bash
./target/release/aivora models
```

### Compare two source-code files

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

Before execution, define the environment variables
using the corresponding validated model artifact,
canonical vocabulary and trusted model digest.

The model and vocabulary must belong to the same
deployment configuration.

For additional commands, consult the
[Aivora CLI documentation](./feature-extraction/aivora-sovereign-engine/apps/aivora-cli/).

### Build the benchmark worker

```bash
cargo build \
    -p aivora-benchmark \
    --all-features \
    --release \
    --locked
```

```bash
./target/release/aivora-benchmark --help
```

See the
[benchmark documentation](./feature-extraction/aivora-sovereign-engine/apps/aivora-benchmark/)
for execution modes, protocol requirements and
measurement boundaries.

---

## 09 / Desktop development

Install the platform-specific prerequisites described
in the [Tauri documentation](https://v2.tauri.app/start/prerequisites/).

From the repository root:

```bash
cd aivora-studio

npm ci
```

### Development mode

```bash
npx tauri dev
```

### Production build

```bash
npx tauri build
```

Platform-specific compilation and packaging requirements
depend on the selected operating system and target.

Building the desktop interface does not independently
reproduce the scientific evaluation campaign.

Refer to the
[Studio README](./aivora-studio/README.md)
for application-specific details.

---

## 10 / Verification and API documentation

### Engineering verification results

The December 2026 verification campaign recorded **4,460 passing
automated test executions** across the successfully executed suites.
The campaign covers numerical computation, representation contracts,
model artifact integrity, application behavior and executable documentation.

| Component | Passed | Failed | Ignored | Status |
|---|---:|---:|---:|---|
| Sovereign Engine — unit and integration | 4,228 | 0 | 1 | PASS |
| Sovereign Engine — documentation | 182 | 0 | 3 | PASS |
| Aivora Studio — native backend | 11 | 0 | 0 | PASS |
| Aivora Studio — frontend | 20 | 0 | 0 | PASS |
| Historical representation | 19 | 0 | 0 | PASS |
| **Primary campaign total** | **4,460** | **0** | **4** | **Partial campaign** |

The archived V1 baseline did not execute because its Cargo manifest
has no configured targets. The data-cleaning, model-training and
scientific-evaluation Python suites did not execute because pytest
was unavailable in the active environment. These four suites are
excluded from the passing total; repository-wide acceptance is not
claimed.

### Experimental feature isolation results

The CLI and benchmark were additionally tested under individual
experimental feature configurations for E01–E10.

| Metric | Recorded result |
|---|---:|
| Experimental candidates verified | 10/10 |
| Application-feature configurations verified | 20/20 |
| Additional passing test executions | 3,333 |
| Failed tests | 0 |
| Ignored tests | 10 |

Across both campaigns, **7,793 test executions passed**. The isolated
campaign is reported separately because tests can recur under different
compilation configurations. This cumulative figure is not a count of
unique test cases. The 182 doctests are already included in the primary
total.

### Documentation acceptance

All eleven native workspace packages were documented successfully with
Rustdoc warnings and missing documentation treated as errors. The
recorded doctest campaign reported 182 passed, zero failed and three
ignored tests.

Software test executions are distinct from the 287,370 native inference
requests recorded during S1 scientific validation. Passing software tests
do not establish complete code coverage, independent predictive validity,
or cross-platform desktop runtime acceptance.

### Native formatting verification

From the Sovereign Engine workspace:

```bash
cargo fmt --all -- --check
```

### Workspace tests

```bash
cargo test \
    --workspace \
    --all-features \
    --locked
```

### Static analysis

```bash
cargo clippy \
    --workspace \
    --all-targets \
    --all-features \
    --locked \
    -- -D warnings
```

### Generate Rust API documentation

```bash
RUSTDOCFLAGS="-D warnings -D missing_docs" cargo doc \
    --workspace \
    --all-features \
    --no-deps \
    --locked \
    --open
```

Cargo generates the documentation under its configured
target directory, normally:

```text
target/doc/
```

Generated build artifacts and API documentation
do not need to be committed to the source repository.

### Feature-isolated verification

Applications supporting individual experiment features
can be verified separately for E01–E10.

For example:

```bash
for experiment in e01 e02 e03 e04 e05 \
                  e06 e07 e08 e09 e10
do
    cargo test \
        -p aivora-cli \
        --no-default-features \
        --features "$experiment" \
        --locked || exit 1

    cargo test \
        -p aivora-benchmark \
        --no-default-features \
        --features "$experiment" \
        --locked || exit 1
done
```

Consult each application README for its specific
verification procedures.

---

## 11 / Scientific reproducibility

Aivora maintains a separation between experimental
implementation, generated research artifacts and
operational deployment.

The repository preserves relevant source code,
configuration files, validation reports, manifests,
checksums and implementation contracts.

### Reproducibility resources

| Resource | Description |
|---|---|
| [`REPRODUCIBILITY.md`](./REPRODUCIBILITY.md) | Research reproduction instructions |
| [`data-cleaning/config/`](./data-cleaning/config/) | Dataset preparation configuration |
| [`data-cleaning/reports/`](./data-cleaning/reports/) | Recorded data preparation evidence |
| [`model-training/config/`](./model-training/config/) | Experimental training configuration |
| [`model-training/deployment/`](./model-training/deployment/) | Recorded native model artifacts |
| [`model-training/deployment-canonical/`](./model-training/deployment-canonical/) | Canonical deployment metadata |
| [`scientific-evaluation/config/`](./scientific-evaluation/config/) | Evaluation policies |
| [`docs/evidence/`](./docs/evidence/) | Preserved validation evidence |
| [`docs/contracts/`](./docs/contracts/) | Cross-component technical contracts |

### Artifact verification

Aivora uses SHA-256 digests to associate model artifacts
and research outputs with their recorded identities.

Artifact verification should use independently trusted
manifests rather than treating a digest calculated
from an arbitrary file as proof of authenticity.

Model artifacts from different research checkpoints,
stabilization stages or deployment configurations
must not be combined without explicit verification.

### Dataset availability

The complete locally generated Parquet datasets and
historical source archives are not distributed in
this repository.

Reproducing the complete research campaign requires
access to the appropriate upstream datasets,
compatible dependencies and the documented artifacts.

Some generated artifacts may need to be reconstructed
using the corresponding research pipeline.

Upstream data and third-party materials remain subject
to their respective licenses and redistribution terms.

The availability of source code alone does not
guarantee bitwise reproduction of every recorded
research result across hardware and software
environments.

---

## 12 / Research status and limitations

The project has progressed beyond its initial
provisional dataset checkpoint.

The documented work includes dataset preparation,
native representation implementation, supervised
model training, artifact export, numerical parity
verification and S1 validation.

### Research status

| Research component | Status |
|---|---|
| Dataset acquisition and cleaning | Implemented |
| Dataset validation and canonical preparation | Implemented |
| Native Rust representation libraries | Implemented |
| Experimental model training | Completed for documented campaign |
| Native model serialization | Implemented |
| Python–Rust numerical parity | Verified in documented campaign |
| Native S1 validation | Completed |
| Multiobjective model selection | Completed |
| E10 desktop integration | Implemented |
| Independent S2 test evaluation | Reserved / not yet reported |
| Generalization beyond the evaluated domain | Not established |

### Interpretation boundaries

The following limitations are fundamental to the
correct interpretation of the project:

- The research targets binary similarity labels
  associated with Python source-code pairs.

- Validation results were used during model
  development and selection.

- The reported S1 metrics must not be presented
  as independent held-out test performance.

- Dataset compatibility filtering may introduce
  selection effects.

- Exact-overlap and leakage audits do not eliminate
  every possible form of semantic contamination.

- Native execution measurements depend on the
  hardware, software environment and experimental
  procedure.

- Native latency must not be interpreted as
  complete desktop application latency.

- Similarity scores are not calibrated probabilities
  of plagiarism or common authorship.

- Results from different external datasets and
  evaluation protocols are not necessarily
  directly comparable.

Aivora is a research-oriented analytical system.

Its outputs should support informed technical
judgment rather than replace it.

---

## 13 / Technical documentation

The repository contains detailed documentation of
the project's methodology, architecture, validation
gates and scientific evidence.

### Research methodology

- [Data methodology](./docs/data-methodology.md)
- [Dataset provenance](./docs/dataset-provenance.md)
- [Dataset results](./docs/dataset-results.md)
- [Research decisions and validity](./docs/research-validity.md)
- [Experiment management](./docs/experiment-management.md)
- [Implementation audit](./docs/implementation-audit.md)
- [Evidence index](./docs/evidence-index.md)

### Technical contracts

- [G2–G3 sequence contract](./docs/contracts/G2_G3_SEQUENCE_CONTRACT.md)
- [G4 native model format](./docs/contracts/G4_NATIVE_MODEL_FORMAT.md)

### Research validation

- [Baseline validation](./docs/G3_BASELINE_VALIDATION.md)
- [Canonical auditor validation](./docs/G3_CANONICAL_AUDITOR_VALIDATION.md)
- [Canonical cohort validation](./docs/G3_CANONICAL_COHORT_VALIDATION.md)
- [Numerical feature validation](./docs/G3_NUMERICAL_FEATURE_VALIDATION.md)
- [Training vocabulary validation](./docs/G3_TRAINING_VOCABULARY_VALIDATION.md)
- [Final dataset validation](./docs/G3_FINAL_DATASET_VALIDATION.md)
- [Final model training](./docs/G4_FINAL_MODEL_TRAINING.md)
- [Training-to-evaluation handover](./docs/G4_TO_G5_HANDOVER.md)

### Native engineering

- [Sovereign Engine documentation](./feature-extraction/aivora-sovereign-engine/docs/)
- [Model parity documentation](./model-training/README_PARITY.md)
- [Scientific evaluation](./scientific-evaluation/README.md)
- [Desktop application](./aivora-studio/README.md)

Historical documents describe their corresponding
research checkpoints and should be interpreted within
that context.

---

## 14 / Research publications

Aivora's research and engineering work is organized
into three complementary documents.

| Publication | Scope |
|---|---|
| Scientific manuscript | Research methodology, experimental results and scientific limitations |
| The Experimental Record | Detailed experimental development, evaluation and evidence |
| Sovereign Systems | Native architecture, implementation contracts and engineering reference |

Publication availability and the latest research
resources are maintained through the official website.

**[Explore Aivora's research](https://aivora.space/#research)**

The manuscript and associated research reports must
not be interpreted as peer-reviewed publications unless
their formal publication status explicitly states
otherwise.

---

## 15 / Citation

When referencing Aivora, identify the specific
software version, research document and experimental
checkpoint being used.

The official website provides the current project
information and publication resources.

```bibtex
@misc{aivora2026,
  title        = {Aivora AI: Sovereign Engine V2},
  year         = {2026},
  howpublished = {Research software, version 0.1.0},
  url          = {https://aivora.space},
  note         = {S1 validation release}
}
```

This entry is a provisional software reference.

Use the finalized author list and persistent
publication identifier when citing the corresponding
scientific manuscript.

---

## 16 / Contributors

Aivora originated through an undergraduate
engineering initiative at Tecnológico de Monterrey,
Campus Puebla.

The project brings together research, software
engineering, experimentation, documentation and
product development.

Scientific authorship and individual contributions
should be interpreted according to the corresponding
research publication and contribution records.

Participation in the broader project does not
automatically imply authorship of every research
artifact.

---

## 17 / Acknowledgements

### No future is built alone.

Aivora marks the culmination of years of learning,
curiosity, experimentation and academic guidance.

Beyond its technical implementation, this project
reflects the influence of educators and mentors
who encouraged us to question assumptions, explore
new ideas and grow as engineers.

We extend our deepest gratitude to our academic
directors, professors and mentors at Tecnológico
de Monterrey and throughout our educational journey.

Their recognition is an expression of gratitude
and does not imply authorship, formal participation
in the research or institutional endorsement.

The complete academic dedication is available on
the [official Aivora website](https://aivora.space/#thanks).

> To all our professors: thank you for teaching us
> not only how to build the future, but why it is
> worth building.

---

## 18 / Licensing

Source code, research documents, model artifacts,
datasets and third-party components may be subject
to distinct licensing and redistribution conditions.

Consult the applicable license and attribution
notices before redistributing or incorporating
these materials into other projects.

Public availability does not, by itself, constitute
permission to reuse or redistribute copyrighted
materials.

---

<div align="center">

<img src="./aivora-studio/public/alvora_logo_pink.svg" width="56" alt="Aivora AI">

### Aivora AI

**Research. Engineering. Sovereign Intelligence.**

Your intelligence. Your infrastructure. Your rules.

[www.aivora.space](https://aivora.space)

Engineering Class of 2026  
Tecnológico de Monterrey  
Campus Puebla · Mexico

</div>
