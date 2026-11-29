# Aivora Lexer

**Aivora AI — Sovereign Engine / Research Division**

Canonical lexical analysis for resource-constrained source-code intelligence.

![Language](https://img.shields.io/badge/language-Rust-FE0A62)
![Edition](https://img.shields.io/badge/edition-2024-FE0A62)
![Tests](https://img.shields.io/badge/verified_tests-301-FE0A62)
![Dependencies](https://img.shields.io/badge/direct_dependencies-1-FE0A62)
![Inference](https://img.shields.io/badge/execution-native-FE0A62)

---

## Overview

Aivora Lexer is the canonical lexical processing library of the Aivora Sovereign Engine.

It transforms UTF-8 Python source-code fragments into deterministic lexical representations designed for handcrafted feature extraction, structural and lexical representation fusion, and learned token-sequence architectures.

The library provides a lightweight, native implementation that does not require a Python interpreter, external machine learning runtime, remote computational service, or network connectivity during lexical processing.

Its architecture prioritizes reproducibility, computational efficiency, memory safety, and explicit representation contracts.

## Research context

Aivora Lexer supports the experimental investigation:

*Resource-Constrained Code Clone Detection: An Empirical Study of Lexical, Structural and Learned Representations for Sovereign Machine Learning.*

The library establishes a common lexical representation for seven experimental configurations:

| Experiments | Representation |
|---|---|
| E01–E03 | Handcrafted lexical features |
| E07–E09 | Hybrid lexical and structural features |
| E10 | Learned token sequences through a Siamese CNN |

All lexical-dependent experiments consume the same canonical tokenization rules.

The lexer does not perform classification or determine semantic equivalence between programs. Its responsibility is to transform source-code fragments into reproducible lexical information consumed by downstream components.

## Design principles

- Native Rust execution.
- Deterministic lexical recognition.
- Unicode-aware identifier boundaries.
- Borrowed source-code storage.
- Shared raw and normalized token projections.
- Contiguous token and line descriptors.
- Fallible memory reservation.
- Explicit operational error handling.
- Versioned experimental conventions.
- Minimal, auditable dependencies.
- No unsafe code within the library.
- No source-code execution.

## Architecture

```text
                     UTF-8 Source
                          |
                   Input Validation
                          |
                   Canonical Scanner
                          |
            +-------------+-------------+
            |                           |
     Lexical Grammar             Token Classification
            |                           |
            +-------------+-------------+
                          |
                Lexical Representation
                          |
       +------------------+------------------+
       |                  |                  |
   Raw Tokens      Normalized Tokens     Metadata
       |                  |                  |
       +------------------+------------------+
                          |
                 Downstream Consumers
```

### Module organization

```text
aivora-lexer/
├── Cargo.toml
├── README.md
└── src/
    ├── lib.rs
    ├── error.rs
    ├── grammar.rs
    ├── representation.rs
    ├── scanner.rs
    └── token.rs
```

| Module | Responsibility |
|---|---|
| `lib.rs` | Public interface and crate-level policies |
| `error.rs` | Input validation and typed operational errors |
| `grammar.rs` | Canonical lexical recognition rules |
| `representation.rs` | Contiguous lexical storage and metadata |
| `scanner.rs` | Native UTF-8-aware source traversal |
| `token.rs` | Token classification and lexical projections |

## Installation

Aivora Lexer is an internal library of the Aivora Sovereign Engine Cargo workspace.

To consume it from another workspace crate, declare the corresponding workspace dependency.

```toml
[dependencies]
aivora-lexer.workspace = true
```

The library uses Rust edition 2024 and requires a compatible Rust toolchain.

## Quick start

```rust, ignore
use aivora_lexer::tokenize;

let source = "def square(x):\n    return x * x";

let representation = tokenize(source).unwrap();

assert_eq!(representation.token_count(), 10);
assert_eq!(representation.line_count(), 2);

let indentation: Vec<u32> =
    representation.indentation_levels().collect();

assert_eq!(indentation, vec![0, 4]);
```

## Public interface

The primary lexical processing functions are:

```rust,ignore
pub fn tokenize(
    source: &str,
) -> LexerResult<LexicalRepresentation<'_>>;

pub fn tokenize_bytes(
    source: &[u8],
) -> LexerResult<LexicalRepresentation<'_>>;
```

The string-based interface accepts an already validated UTF-8 string.

The byte-oriented interface additionally validates the source encoding before lexical processing.

Both interfaces use the same canonical scanner and produce equivalent representations for identical valid input.

### Specification metadata

The library exposes its lexical specification identifier and Unicode character-table version.

```rust
use aivora_lexer::{LEXICAL_SPEC_ID, UNICODE_VERSION};

println!("Specification: {LEXICAL_SPEC_ID}");
println!("Unicode version: {UNICODE_VERSION:?}");
```

These values should be recorded in experimental manifests, feature artifacts, vocabulary metadata, and reproducible deployment records.

## Lexical specification

The canonical lexical specification is identified as:

```text
aivora-lexical-2026-11-29
```

The representation implements a documented subset of Python 3.12 lexical recognition.

It is designed for source-code representation rather than complete language compilation or grammatical validation.

### Token categories

| Category | Description |
|---|---|
| Keyword | Reserved Python keyword |
| Identifier | Recognized identifier |
| Number | Recognized numerical fragment |
| String | Recognized string fragment |
| Operator | Arithmetic, logical, comparison or assignment symbol |
| Punctuation | Delimiter or separator |
| Other | Unrecognized Unicode scalar or fallback symbol |

### Reserved keywords

The grammar recognizes 35 reserved keywords.

Context-sensitive keywords such as `match`, `case`, and `type` remain identifiers because the lexical representation does not perform parser-dependent classification.

### Identifiers

Identifiers are recognized using Unicode XID character properties, with explicit support for underscores and an ASCII recognition path.

Raw identifier projections retain their original UTF-8 spelling.

Unicode compatibility normalization, including NFKC transformation, is not applied.

### Numerical fragments

The grammar recognizes:

- Decimal integers.
- Decimal floating-point fragments.
- Binary integers.
- Octal integers.
- Hexadecimal integers.
- Signed decimal exponents.
- Supported numerical underscore separators.
- Imaginary suffixes.

Numerical values are not evaluated or converted into machine numerical types.

Recognized numerical fragments are projected as `NUMBER`.

Unary arithmetic signs remain independent operator tokens.

### Strings

The scanner recognizes single-quoted, double-quoted, and triple-quoted string fragments.

Supported case-insensitive prefixes include:

```text
r  u  b  f  br  rb  fr  rf
```

Recognized string fragments are projected as `STRING`.

Formatted strings are treated as opaque lexical fragments. Their interpolation expressions are not recursively tokenized.

String recognition preserves documented escape and termination behavior without evaluating literal contents.

### Operators and punctuation

Multi-byte lexical elements are recognized through longest-first prefix dispatch.

Single-byte operators and punctuation retain their original byte sequences.

Unknown symbols are consumed as complete UTF-8 scalar values, preserving scanner progress and valid character boundaries.

### Comments and whitespace

Comments are excluded from the emitted token stream.

Recognized inline whitespace is discarded after its contribution to leading indentation has been recorded.

Indentation follows a fixed experimental convention:

| Character | Indentation contribution |
|---|---:|
| Space | 1 |
| Horizontal tab | 4 |
| Form feed | 1 |

This convention is intentionally independent of Python's official indentation expansion rules.

### Lexical lines

Lexical lines are nonempty groups of emitted tokens.

Empty, whitespace-only, and comment-only source lines do not produce lexical line descriptors.

CRLF is treated as one line ending.

Line-ending bytes consumed inside string fragments do not terminate the current lexical line.

Bracket nesting and explicit continuations outside strings do not suppress lexical line boundaries.

Consequently, lexical line counts may differ from physical source-line counts and Python logical-line counts.

## Raw and normalized representations

The same token descriptors expose two lexical projections.

### Raw projection

Preserves original identifier spelling, reserved keywords, operators, punctuation, and fallback symbols.

Numerical and string values are replaced with canonical categories.

### Normalized projection

Additionally replaces identifiers with the canonical `IDENT` category.

| Source fragment | Raw projection | Normalized projection |
|---|---|---|
| `return` | `return` | `return` |
| `calculate` | `calculate` | `IDENT` |
| `café` | `café` | `IDENT` |
| `1e-3` | `NUMBER` | `NUMBER` |
| `.5` | `NUMBER` | `NUMBER` |
| `r"hello"` | `STRING` | `STRING` |
| `**=` | `**=` | `**=` |

### Example

Source:

```python
def square(x):
    return x * x
```

Raw token stream:

```text
def square ( x ) : return x * x
```

Normalized token stream:

```text
def IDENT ( IDENT ) : return IDENT * IDENT
```

The normalized representation makes identifier-renamed source fragments more directly comparable while retaining lexical organization and operator information.

## Memory architecture

The scanner uses borrowed source-code slices rather than independently allocated lexeme buffers.

The representation contains two contiguous vectors:

- Token descriptors.
- Nonempty lexical line descriptors.

Each token retains a reference to its original lexical bytes.

Canonical projections are produced through shared byte sequences without constructing a second independently allocated token stream.

The raw and normalized projection iterators do not themselves allocate additional collections.

The caller retains ownership of the original source buffer, whose lifetime must exceed that of the borrowed lexical representation.

Descriptor vectors use fallible reservation when additional capacity is required.

The implementation is zero-copy with respect to individual lexeme contents, but it is not allocation-free: descriptor storage requires memory.

## Computational complexity

Let:

- `n` denote the original source length in bytes.
- `t` denote the number of emitted tokens.
- `l` denote the number of nonempty lexical lines.

| Operation | Complexity |
|---|---|
| UTF-8 validation | O(n) |
| Lexical scanning | O(n), amortized |
| Token descriptor storage | O(t) |
| Line descriptor storage | O(l) |
| Auxiliary scanner state | O(1) |
| Complete token projection | O(t) |
| Indexed token access | O(1) |
| Indexed line access | O(1) |

These are algorithmic characteristics rather than measured performance results.

Actual latency, throughput, binary size, and resident memory consumption are evaluated separately through the experimental benchmark harness.

## Input contract

The library accepts UTF-8 source-code fragments containing at most 65,536 original bytes.

The limit includes comments, whitespace, and literal contents, regardless of whether those elements appear in the resulting projections.

Empty lexical representations are valid library outputs.

Eligibility for inclusion in the experimental cohort is determined independently through the dataset-validation pipeline.

## Error handling

Fallible operations return the typed `LexerResult<T>` contract.

| Error | Stable identifier |
|---|---|
| SourceTooLarge | `source_too_large` |
| InvalidUtf8 | `invalid_utf8` |
| AllocationFailed | `allocation_failed` |
| InvalidRepresentation | `invalid_representation` |

Operational failures are not silently converted into empty representations or synthetic feature vectors.

Invalid Python syntax is not automatically considered a lexical processing failure.

Syntax validation belongs to the structural parsing layer.

Fallible allocation handling does not guarantee recovery from every possible process-level memory failure.

## Privacy and operational sovereignty

Aivora Lexer processes source-code fragments locally.

The lexical processing algorithm does not require:

- Network connectivity.
- Remote inference services.
- Python interpreter execution.
- External machine learning runtimes.
- Source-code execution.

The library permits compiled, auditable dependencies when they provide justified engineering value.

Original source bytes remain accessible through borrowed lexemes. Consequently, callers must avoid logging sensitive token contents or raw identifier projections without appropriate authorization.

Normalization is a representation transformation, not an anonymization guarantee.

## Dependencies

| Dependency | Version | Responsibility |
|---|---|---|
| `unicode-ident` | 1.0.27 | Unicode XID character classification |

The dependency is compiled into the native Rust application.

Its version is pinned to support reproducibility of lexical boundaries.

The workspace lockfile should be committed and preserved alongside the experimental manifest.

Unsafe Rust is forbidden within Aivora Lexer itself. This policy does not automatically extend to third-party dependency implementations.

## Validation

The library has passed its local debug, release, and locked offline test suites.

| Module | Unit tests | Doctests | Total |
|---|---:|---:|---:|
| Token | 34 | 7 | 41 |
| Representation | 48 | 7 | 55 |
| Grammar | 99 | 19 | 118 |
| Error | 45 | 6 | 51 |
| Scanner | 34 | 2 | 36 |
| **Total** | **260** | **41** | **301** |

Validation includes:

- Canonical keyword recognition.
- Unicode identifier boundaries.
- Numerical fragment recognition.
- String prefixes and escape sequences.
- Operator precedence and recognition.
- Raw and normalized projection consistency.
- Lexical line and indentation metadata.
- Borrowed source-memory preservation.
- Representation partition integrity.
- Typed error propagation.
- Maximum-size input handling.
- Deterministic repeated scanning.
- Exhaustive single-scalar Unicode coverage.
- Exhaustive two-byte ASCII input coverage.

Exhaustive bounded-input tests cover large input domains but do not establish correctness for every possible source program.

### Verification commands

```bash
cargo fmt --all -- --check
cargo check -p aivora-lexer
cargo test -p aivora-lexer
cargo clippy -p aivora-lexer --all-targets -- -D warnings
cargo test --release -p aivora-lexer
cargo test --locked --offline -p aivora-lexer
```

### Documentation

Generate the library documentation with:

```bash
RUSTDOCFLAGS="-D warnings" \
    cargo doc -p aivora-lexer --no-deps
```

For internal architectural documentation:

```bash
cargo doc -p aivora-lexer \
    --no-deps \
    --document-private-items \
    --open
```

## Known limitations

Aivora Lexer is not a fully conformant Python tokenizer.

Its deliberate representation limitations include:

- Opaque formatted-string interpolation.
- Approximate termination of complex formatted strings.
- No parser-dependent contextual keyword recognition.
- No Unicode normalization of original identifier spellings.
- Fixed experimental indentation conventions.
- Scanner-defined lexical line boundaries.
- No numerical or string literal evaluation.
- No grammatical or semantic validation.

These conventions should remain stable throughout an experimental campaign.

Changes to representation semantics require explicit versioning and regeneration of dependent experimental artifacts.

Computational optimizations that preserve the canonical representation may be evaluated independently through correctness and resource benchmarks.

## Experimental reproducibility

Before model training, record:

- Lexical specification identifier.
- Unicode character-table version.
- Rust compiler version and compilation profile.
- Dependency versions and lockfile hash.
- Source-code revision.
- Canonical validation fixtures.
- Dataset tokenization and coverage reports.

The same lexical implementation must be used for handcrafted feature extraction, CNN vocabulary construction, training-data preparation, and native inference.

No vocabulary fitting or representation selection may use the sealed test partition.

---

**Aivora AI**

Sovereign Engine / Research Division

*Your intelligence. Your infrastructure. Your rules.*