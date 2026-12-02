# Aivora Parity

**Aivora AI — Sovereign Engine / Research Division**

Native cross-language inference verification for the Aivora
resource-constrained code-clone detection research program.

---

## Overview

`aivora-parity` is an internal scientific verification application
that connects independently trained Python reference models to
the canonical Rust inference implementation.

The application verifies the native execution boundary without
introducing Python, PyTorch, scikit-learn, ONNX or another machine
learning runtime into the Rust executable.

The application supports all ten canonical experimental
configurations.

## Architectural Responsibilities

| Component | Responsibility |
|-----------|----------------|
| Representation | Canonical numerical and sequence inputs |
| Inference | Mathematical model execution |
| Parity | Artifact loading, transport and native execution |
| Python evaluator | Independent references and comparison |

The parity application does not implement:

- Model training or parameter optimization.
- Mathematical inference algorithms.
- Feature extraction from original source code.
- Threshold optimization.
- Statistical evaluation.
- Benchmark timing instrumentation.
- Pareto selection.

These responsibilities remain in their respective project
components.

## Supported Experiments

| Experiment | Representation | Model |
|------------|----------------|-------|
| E01 | Lexical | Logistic regression |
| E02 | Lexical | Gradient boosting |
| E03 | Lexical | MLP |
| E04 | Structural | Logistic regression |
| E05 | Structural | Gradient boosting |
| E06 | Structural | MLP |
| E07 | Hybrid | Logistic regression |
| E08 | Hybrid | Gradient boosting |
| E09 | Hybrid | MLP |
| E10 | Sequence pair | Siamese CNN |

All ten experiments are enabled in the parity application.

Independent model compilation and minimum-size deployment
are responsibilities of the experimental and production
engine applications.

## Project Structure

```text
aivora-parity/
├── Cargo.toml
├── README.md
├── src/
│   ├── lib.rs
│   ├── error.rs
│   ├── protocol.rs
│   ├── execution.rs
│   └── main.rs
└── tests/
    ├── protocol.rs
    └── integration.rs
```

## Dependencies

The application uses two workspace dependencies:

- `aivora-inference`
- `aivora-representation`

Both dependencies are enabled with their complete experimental
feature configuration.

No additional third-party application dependency is required.

## Build

Execute from the Rust workspace root:

```bash
cargo build --release -p aivora-parity
```

The resulting executable is:

```text
target/release/aivora-parity
```

The precise path may differ when a custom Cargo target directory
is configured.

## Command-Line Interface

```text
aivora-parity <artifact> <sha256> <EID> [vocabulary.json]
```

Arguments:

| Argument | Description |
|----------|-------------|
| artifact | Canonical AIVORAML model file |
| sha256 | Trusted complete-file SHA-256 digest |
| EID | Expected experiment identifier |
| vocabulary.json | Canonical vocabulary, required for E10 |

For handcrafted representations, supplying a vocabulary is
prohibited.

The artifact digest must originate from a trusted deployment
manifest. Computing a new digest from an arbitrary untrusted
artifact does not establish artifact provenance.

For E10, the vocabulary's canonical identity must match the
identity contained in the verified model artifact.

### Numerical Model Example

```bash
target/release/aivora-parity \
    E01.bin \
    "$EXPECTED_SHA256" \
    E01 \
    < request.bin \
    > response.bin
```

### CNN Model Example

```bash
target/release/aivora-parity \
    E10.bin \
    "$EXPECTED_SHA256" \
    E10 \
    vocabulary.json \
    < request.bin \
    > response.bin
```

The caller must close standard input after transmitting the
complete request frame.

## Transport Protocol

Protocol version 1 uses a binary little-endian representation.

Each invocation processes one request frame and, on success,
returns exactly one response frame.

### Request Header

The request header contains 16 bytes.

| Offset | Bytes | Encoding | Field |
|--------|-------|----------|-------|
| 0 | 8 | ASCII | AIVPAR01 |
| 8 | 1 | u8 | Experiment number |
| 9 | 1 | u8 | Representation |
| 10 | 2 | u16 | Reserved, zero |
| 12 | 4 | u32 | Row count |

Experiment numbers range from 1 through 10.

Representation identifiers:

| Identifier | Representation |
|------------|----------------|
| 0 | Lexical |
| 1 | Structural |
| 2 | Hybrid |
| 3 | Sequence pair |

The experiment identity determines the canonical representation.

Equal numerical cardinality does not establish semantic
compatibility between different representations.

### Numerical Request Record

Each numerical record contains canonical f64 features in the
frozen representation order.

| Representation | Features | Record bytes |
|----------------|----------|--------------|
| Lexical | 11 | 88 |
| Structural | 11 | 88 |
| Hybrid | 22 | 176 |

No alignment padding or additional record header is present.

The inference library validates feature cardinality, numerical
finiteness and the canonical feature domain.

### CNN Request Record

Each CNN record contains 4,100 bytes.

| Offset | Bytes | Field |
|--------|-------|-------|
| 0 | 4 | Original token count A |
| 4 | 4 | Original token count B |
| 8 | 1024 | Token IDs A |
| 1032 | 1024 | Token IDs B |
| 2056 | 1022 | Reference window mask A |
| 3078 | 1022 | Reference window mask B |

Original token counts use little-endian u32 encoding.

Token identifiers and mask values use u8 encoding.

Reference masks must contain exactly 0 or 1 for each window.

Original token counts describe the sequence before truncation
and padding. In particular, an original count greater than
1024 distinguishes a truncated sequence from an untruncated
sequence containing exactly 1024 tokens.

The application reconstructs both canonical encoded sequences
and obtains valid windows from the representation library.

Reference masks are checked against those canonical windows.
The received masks are not allowed to override native sequence
semantics.

This prevents padding windows or artificial truncation-seam
windows from influencing inference.

### Response Header

The response header has the same structure as the request
header, except its magic value is:

```text
AIVRES01
```

The experiment, representation and row count match the
successfully processed request.

### Prediction Response Record

Each response record contains exactly 17 bytes.

| Offset | Bytes | Encoding | Field |
|--------|-------|----------|-------|
| 0 | 8 | f64 | Native logit |
| 8 | 8 | f64 | Native score |
| 16 | 1 | u8 | Binary class |

The class identifier is either 0 or 1.

Neural logits and scores are widened from f32 to f64 without
recomputing the original numerical values.

No alignment padding is present.

### Python Wire Format

The Python caller can use the following structures:

```python
import struct

HEADER = struct.Struct("<8sBBHI")
PREDICTION = struct.Struct("<ddB")

assert HEADER.size == 16
assert PREDICTION.size == 17
```

For a numerical request:

```python
import numpy as np

features = np.asarray(
    features,
    dtype="<f8",
    order="C",
)

request = HEADER.pack(
    b"AIVPAR01",
    experiment_number,
    representation_number,
    0,
    len(features),
) + features.tobytes(order="C")
```

For each CNN record:

```python
record = (
    struct.pack(
        "<II",
        original_count_a,
        original_count_b,
    )
    + ids_a_bytes
    + ids_b_bytes
    + mask_a_bytes
    + mask_b_bytes
)

assert len(record) == 4100
```

These fragments describe the wire contract. The complete
Python evaluator must additionally verify dataset identity,
array shapes, dtypes, reference ordering and checksums.

### Response Decoding

```python
import numpy as np

PREDICTION_DTYPE = np.dtype([
    ("logit", "<f8"),
    ("score", "<f8"),
    ("label", "u1"),
], align=False)

assert PREDICTION_DTYPE.itemsize == 17
```

The caller must verify:

1. Successful process exit status.
2. Exact response magic and header fields.
3. Expected experiment and representation identity.
4. Exact row population.
5. Exact complete response length.
6. Finite logits and scores.
7. Scores within the canonical domain.
8. Binary class identifiers.
9. Agreement with frozen threshold semantics.

Response records preserve request order. Dataset identifiers
are maintained by the Python evaluator and are not transmitted
as part of the native numerical record.

## Resource Policy

| Resource | Limit |
|----------|-------|
| Rows per request | 10,000 |
| Features per numerical row | 22 |
| Original tokens per fragment | 65,536 |
| Encoded tokens per fragment | 1,024 |
| Windows per encoded fragment | 1,022 |
| Vocabulary JSON | 1 MiB |
| Maximum numerical request | 1,760,016 bytes |
| Maximum CNN request | 41,000,016 bytes |
| Maximum response | 170,016 bytes |

Model artifacts are additionally constrained by the canonical
inference library's artifact resource policy.

Request records are consumed sequentially. The complete
request is not retained in application memory.

Prediction responses are buffered until all rows have been
executed successfully.

The application does not implement a wall-clock watchdog.
The Python process supervisor is responsible for execution
timeouts and process termination.

## Error Handling

Standard output contains successful binary responses only.

Standard error contains diagnostic messages.

| Exit status | Meaning |
|-------------|---------|
| 0 | Successful execution |
| 1 | Runtime, artifact or protocol failure |
| 2 | Invalid command-line arguments |

The application preserves row-level failure positions and
upstream inference diagnostic information.

Representative diagnostic codes:

```text
PARITY_USAGE
PARITY_IO
PARITY_ALLOCATION
PARITY_INVALID_DIGEST
PARITY_INVALID_EXPERIMENT
PARITY_INVALID_HEADER
PARITY_INVALID_ROW_COUNT
PARITY_TRUNCATED
PARITY_TRAILING_DATA
PARITY_EXPERIMENT_MISMATCH
PARITY_MISSING_VOCABULARY
PARITY_UNEXPECTED_VOCABULARY
PARITY_VOCABULARY_TOO_LARGE
PARITY_VOCABULARY_MISMATCH
PARITY_INVALID_TOKEN_COUNT
PARITY_MASK_MISMATCH
PARITY_INVALID_PREDICTION
PARITY_INFERENCE
PARITY_ROW_FAILED
```

A failed request must not be interpreted as a collection of
negative predictions.

Validation failures produce no response frame. If a final
output operation fails after writing some bytes, the caller
must discard the incomplete response.

## Scientific Parity Requirements

The Python evaluator independently compares the native
predictions against the trained reference models.

| Model family | Absolute tolerance |
|--------------|--------------------|
| Logistic regression | 1e-8 |
| Gradient boosting | 1e-8 |
| MLP | 1e-5 |
| Siamese CNN | 1e-5 |

The tolerances apply to logits and scores.

Classification agreement must be exactly 100% over the
frozen validation population.

The primary validation cohort contains 9,579 rows per
experiment, producing 95,790 model predictions across
the ten representatives.

These are acceptance requirements, not automatically
established results.

Thresholds must not be adjusted against the sealed test
partition.

A successful parity application execution does not by
itself establish numerical parity. The independent Python
reference comparison must also pass.

## Testing

Run application tests:

```bash
cargo test -p aivora-parity
```

Check compilation:

```bash
cargo check -p aivora-parity --all-targets
```

Run linting:

```bash
cargo clippy -p aivora-parity \
    --all-targets -- -D warnings
```

The regression suite includes:

- Independent binary wire fixtures.
- Header validation and protocol version enforcement.
- Numerical transport and prediction validation.
- Representation and experiment mismatch rejection.
- CNN padding and truncation-mask verification.
- Artifact integrity verification.
- Vocabulary identity verification.
- In-process native execution.
- Executable integration through standard streams.
- Malformed request rejection.
- Deterministic response encoding.

### Canonical Deployment Smoke Test

The real deployment test is ignored by default because it
requires external trained model artifacts.

Set the following environment variable to an absolute path:

```text
AIVORA_CANONICAL_DEPLOYMENT
```

The directory must contain:

```text
E01.bin
E02.bin
E03.bin
E04.bin
E05.bin
E06.bin
E07.bin
E08.bin
E09.bin
E10.bin
vocabulary.json
artifacts.sha256
```

Execute:

```bash
cargo test --release -p aivora-parity \
    --test integration \
    canonical_deployment_loads_and_executes_all_ten_models \
    -- --ignored --nocapture
```

The test verifies that every artifact can be loaded using
its expected digest and executed through the native
application interface.

The deployment smoke test uses synthetic input records.
It does not access the frozen test partition.

It is not a substitute for complete validation-set parity.

## Reproducibility and Provenance

Record the following when running scientific verification:

- Workspace revision.
- Cargo.lock identity.
- Rust compiler version.
- Executable SHA-256.
- Model artifact SHA-256.
- Canonical vocabulary identity.
- Frozen validation dataset identity.
- Reference prediction identity.
- Protocol version.
- Numerical tolerances.
- Complete prediction and disagreement counts.

The parity executable must remain a verification adapter,
not a second implementation of the underlying mathematics.

## Ownership

Rust application and native transport:

- Lou Parra Camargo.

Python reference generation and scientific evaluation:

- Luis Adrian Diaz Santana.

Changes to the cross-language protocol require coordinated
review.

---

**Aivora AI**

Your intelligence. Your infrastructure. Your rules.
