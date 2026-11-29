# Aivora Math

**Aivora AI — Sovereign Engine / Research Division**

*Dependency-free mathematical primitives for resource-constrained, sovereign machine learning.*

![Language](https://img.shields.io/badge/language-Rust-FE0A62?style=flat-square)
![Edition](https://img.shields.io/badge/edition-2024-FE0A62?style=flat-square)
![Version](https://img.shields.io/badge/version-0.1.0-FE0A62?style=flat-square)
![Tests](https://img.shields.io/badge/tests-63-FE0A62?style=flat-square)
![Unit Tests](https://img.shields.io/badge/unit_tests-51-FE0A62?style=flat-square)
![Doctests](https://img.shields.io/badge/doctests-12-FE0A62?style=flat-square)
![Precision](https://img.shields.io/badge/precision-FP64-FE0A62?style=flat-square)
![Dependencies](https://img.shields.io/badge/dependencies-0-FE0A62?style=flat-square)
![Execution](https://img.shields.io/badge/execution-native-FE0A62?style=flat-square)
![Unsafe Code](https://img.shields.io/badge/unsafe_code-forbidden-FE0A62?style=flat-square)

---

## Overview

`aivora-math` is the foundational mathematical library of Aivora Sovereign Engine. It provides lightweight, deterministic similarity and distance operations for lexical and structural source-code representations.

The library establishes a unified mathematical contract across experimental configurations and native production inference, ensuring that representation-level comparisons follow consistent numerical conventions throughout the machine learning pipeline.

Implemented entirely in Rust using the Standard Library, `aivora-math` is designed for environments where computational efficiency, numerical correctness, reproducibility, and operational independence are fundamental requirements.

### Technical Overview

| Property | Specification |
|---|---|
| Language | Rust |
| Edition | 2024 |
| Library version | 0.1.0 |
| Mathematical primitives | 3 |
| Public functions | 4 |
| Numerical precision | FP64 (`f64`) |
| Third-party dependencies | 0 |
| Unit tests | 51 |
| Documentation tests | 12 |
| Total implemented tests | 63 |
| Unsafe Rust | Forbidden |
| Additional comparison allocations | None |
| External runtime | Not required |
| Network connectivity | Not required |

## Design Philosophy

The architecture of `aivora-math` follows eight fundamental engineering principles.

- **Computational minimalism.** Perform only the operations necessary to obtain mathematically meaningful results.
- **Dependency independence.** Eliminate reliance on external mathematical frameworks and runtime environments.
- **Numerical correctness.** Explicitly define supported input domains, boundary conditions, and floating-point conventions.
- **Deterministic traversal.** Use ordered collections to maintain consistent accumulation order.
- **Memory efficiency.** Operate on borrowed collections without allocating intermediate representations.
- **Compile-time integration.** Incorporate mathematical primitives directly into specialized native executables.
- **Separation of concerns.** Keep mathematical operations independent of tokenization, parsing, and predictive modeling.
- **Scientific reproducibility.** Provide documented algorithms, analytical reference cases, and executable validation suites.

The library contains no knowledge of Python syntax, datasets, model architectures, training procedures, or application interfaces.

Its responsibility is strictly mathematical.

## Mathematical Primitives

The library implements three complementary mathematical operations supporting the 22-dimensional handcrafted representation defined in the Aivora experimental protocol.

### Cosine Similarity

Cosine similarity measures the directional correspondence between two nonnegative frequency distributions, independently of their absolute magnitudes.

**Mathematical definition**

`cos(A, B) = dot(A, B) / (norm(A) × norm(B))`

The vectors are implicitly indexed by the union of all observed feature identifiers. Missing identifiers contribute a frequency of zero.

**Implementation**

The algorithm operates directly on ordered sparse frequency maps represented by `BTreeMap<K, u64>`.

Both distributions are traversed simultaneously using an ordered merge strategy, accumulating the scalar product and squared Euclidean norms without constructing intermediate dense vectors.

**Numerical conventions**

- If either distribution has zero magnitude, the result is `0.0`.
- Two empty distributions produce `0.0`.
- Missing keys contribute zero to the scalar product.
- Integer frequencies are converted to `f64` before multiplication.
- Floating-point results are clamped to the interval `[0, 1]`.

**Experimental applications**

| Feature | Description |
|---|---|
| F01 | Normalized token frequency similarity |
| F02 | Normalized bigram similarity |
| F03 | Normalized trigram similarity |
| F06 | Raw bigram similarity |
| F07 | Tokenized line similarity |
| F08 | Indentation distribution similarity |
| F12 | AST node frequency similarity |
| F14 | AST edge frequency similarity |
| F16 | Structural path similarity |
| F17 | AST depth distribution similarity |
| F20 | Branch structure similarity |
| F21 | Loop structure similarity |
| F22 | Operator frequency similarity |

**Public interface:** `cosine_similarity`

### Jaccard Similarity

Jaccard similarity measures the correspondence between two sets of unique elements relative to their combined vocabulary.

Unlike cosine similarity, Jaccard similarity does not consider element frequency.

**Mathematical definition**

`J(A, B) = cardinality(A ∩ B) / cardinality(A ∪ B)`

**Implementation**

The library provides two complementary interfaces:

- Direct comparison of ordered sets represented by `BTreeSet<K>`.
- Direct comparison of sparse frequency maps represented by `BTreeMap<K, u64>`.

Both interfaces delegate to a shared internal ordered merge algorithm.

This architecture allows feature extractors to reuse existing frequency maps without allocating additional sets.

**Numerical conventions**

- Two empty sets produce `1.0`.
- An empty and a nonempty set produce `0.0`.
- Identical sets produce `1.0`.
- Disjoint nonempty sets produce `0.0`.
- Positive-frequency keys indicate set membership.
- Explicit zero-frequency entries are treated as absent.
- Frequency magnitude does not affect the result.

The empty-set convention represents equality between empty representations and must not be interpreted independently as evidence of source-code cloning.

**Experimental applications**

| Feature | Description |
|---|---|
| F04 | Normalized token vocabulary similarity |
| F05 | Normalized bigram vocabulary similarity |
| F13 | AST node vocabulary similarity |
| F15 | Structural subtree signature similarity |

**Public interfaces:** `jaccard_similarity` and `jaccard_similarity_from_counts`

### Normalized Difference

Normalized difference measures the relative discrepancy between two nonnegative numerical observations.

**Mathematical definition**

`D(a, b) = abs(a - b) / max(1, a, b)`

The denominator is bounded below by one, ensuring that the operation remains defined when both observations are zero.

Unlike cosine and Jaccard similarity, normalized difference represents a numerical distance. Smaller values indicate greater agreement.

**Implementation**

The operation uses overflow-safe unsigned integer subtraction through Rust's `abs_diff` method.

The absolute difference is calculated before conversion to floating-point representation, preserving small integer differences between large observations.

This avoids precision loss that could occur when adjacent large integers are converted to `f64` before subtraction.

**Numerical conventions**

- Identical observations produce `0.0`.
- Two zero-valued observations produce `0.0`.
- One zero and one positive observation produce `1.0`.
- Negative observations are excluded by the unsigned input type.
- Results remain within the interval `[0, 1]`.

**Experimental applications**

| Feature | Description |
|---|---|
| F09 | Source-code byte count difference |
| F10 | Normalized token count difference |
| F11 | Tokenized line count difference |
| F18 | AST node count difference |
| F19 | Maximum AST depth difference |

**Public interface:** `normalized_difference`

## Computational Complexity

The mathematical primitives are designed to operate directly on existing representations without constructing temporary collections.

| Operation | Time complexity | Auxiliary space | Additional heap allocations |
|---|---|---|---|
| Cosine similarity | O(n + m) | O(1) | None |
| Jaccard similarity | O(n + m) | O(1) | None |
| Jaccard from counts | O(n + m) | O(1) | None |
| Normalized difference | O(1) | O(1) | None |

For collection-based operations, `n` and `m` represent the numbers of entries in the input collections.

These complexity bounds describe the mathematical comparison stage over preconstructed representations. They exclude collection construction, tokenization, parsing, and the variable cost of comparing individual keys.

Constant-time arithmetic complexity does not imply cryptographic timing guarantees.

## Software Architecture

The library is organized into three independent mathematical modules and a unified public interface.

| Component | Responsibility |
|---|---|
| `src/lib.rs` | Crate configuration, documentation, and public API |
| `src/cosine.rs` | Sparse frequency-based similarity |
| `src/jaccard.rs` | Set-based similarity and frequency-map integration |
| `src/difference.rs` | Relative numerical distance |
| `Cargo.toml` | Package configuration |
| `README.md` | Library specification and technical documentation |

### Architectural Boundaries

The library exposes mathematical operations through documented public interfaces while encapsulating shared internal implementation details.

Generic ordered keys allow the mathematical primitives to support multiple representation types, including:

- String-based tokens.
- Numeric token identifiers.
- Ordered token tuples.
- N-gram signatures.
- AST node identifiers.
- Structural edge signatures.
- Canonical subtree fingerprints.

Rust's generic specialization through monomorphization enables concrete implementations to be generated at compile time.

Potential executable-size effects resulting from multiple concrete key types must be evaluated through empirical benchmarking.

### Memory Management

All collection-based mathematical operations borrow their input representations.

The comparison algorithms do not clone, modify, or consume the original collections.

Ordered traversal eliminates the need to construct intermediate dense vectors, explicit intersections, or combined vocabularies.

Memory allocated during representation construction belongs to the corresponding feature extraction component and is outside the responsibility of this library.

## Public API

The library exposes four mathematical functions:

| Function | Input representation | Output |
|---|---|---|
| `cosine_similarity` | Two ordered frequency maps | `f64` |
| `jaccard_similarity` | Two ordered sets | `f64` |
| `jaccard_similarity_from_counts` | Two ordered frequency maps | `f64` |
| `normalized_difference` | Two unsigned 64-bit integers | `f64` |

Each function can be imported directly from the crate root or accessed through its corresponding public module.

Detailed signatures, examples, implementation contracts, and complexity specifications are available in the automatically generated Rustdoc reference.

## Numerical Contract

All public mathematical operations return double-precision floating-point values.

For valid inputs, the implementation is designed to satisfy the following properties:

- Symmetry with respect to the input arguments.
- Finite numerical output.
- Output bounded within `[0, 1]`.
- Explicit handling of empty and zero-valued inputs.
- Consistent interpretation of missing feature identifiers.
- Absence of undefined numerical results.

### Boundary Conditions

| Input condition | Cosine | Jaccard | Normalized difference |
|---|---|---|---|
| Identical nonempty representations | 1.0 | 1.0 | 0.0 for equal counts |
| Disjoint nonempty representations | 0.0 | 0.0 | Count-dependent |
| Both inputs empty or zero | 0.0 | 1.0 | 0.0 |
| One input empty or zero | 0.0 | 0.0 | 1.0 for unequal counts |

Cosine values of `1.0` assume nonzero frequency distributions and remain subject to floating-point rounding.

### Floating-Point Precision

The library uses `f64` arithmetic to preserve compatibility with the experimental feature representation.

Ordered traversal provides a consistent accumulation order for sparse mathematical operations.

However, floating-point arithmetic remains approximate. Bitwise-identical results across every hardware architecture, compiler version, and optimization configuration are not guaranteed.

Numerical parity must therefore be evaluated using explicitly defined tolerances.

### Integer Precision

Frequency counts and numerical observations are represented using `u64`.

Cosine similarity converts counts to floating point before multiplication to avoid integer overflow.

Normalized difference performs integer subtraction before conversion to floating point, preserving small differences even when the original observations exceed the exact integer precision of `f64`.

## Safety and Dependency Policy

The library is implemented exclusively using the Rust Standard Library.

It requires no external mathematical frameworks, machine learning runtimes, serialization frameworks, interpreters, network services, or dynamically downloaded resources.

Unsafe Rust is explicitly forbidden at the crate level.

The public mathematical interfaces contain no intentional panic paths for supported inputs. Generic ordered key types are expected to provide valid, non-panicking ordering implementations.

Public documentation is enforced at compilation time through the crate-level `missing_docs` lint.

## Verification and Testing

The validation strategy combines analytical reference cases, boundary-condition testing, exhaustive small-domain comparisons, and executable documentation examples.

### Validation Inventory

| Mathematical module | Unit tests | Documentation tests |
|---|---:|---:|
| Cosine similarity | 15 | 3 |
| Jaccard similarity | 20 | 5 |
| Normalized difference | 16 | 4 |
| **Total** | **51** | **12** |

The implemented validation suite contains **63 distinct tests**: 51 unit tests and 12 executable documentation tests. These counts describe the documented test inventory, not a new verification run.

Exhaustive input combinations are not counted as separate test functions.

### Tested Properties

The validation suite covers:

- Identical and proportional frequency distributions.
- Disjoint and partially overlapping representations.
- Empty collections.
- Explicit zero-frequency entries.
- Duplicate set elements.
- Symmetry and output bounds.
- Analytical reference results.
- Multiple generic feature identifier types.
- Maximum unsigned integer values.
- Floating-point integer precision boundaries.
- Equivalence between set-based and frequency-map interfaces.

### Exhaustive Validation

The Jaccard validation suite enumerates all 256 ordered pairs of subsets from a four-element universe and compares the custom implementation against standard set operations.

The normalized difference validation suite enumerates all 65,536 ordered pairs of unsigned observations within `[0, 255]`, comparing the implementation against a direct mathematical reference.

These exhaustive tests strengthen validation over bounded input domains but do not constitute a formal proof of correctness for every possible input.

### Numerical Parity

The Aivora experimental protocol establishes an absolute feature parity tolerance of `1e-12`.

The mathematical validation suite uses this tolerance where appropriate. Tests involving extremely small positive differences additionally verify that those differences are not incorrectly rounded to zero.

Full lexical feature parity must be established against independent analytical fixtures defined by the canonical experimental specification after integration with the lexical representation.

## Integration

`aivora-math` serves as a shared dependency for the lexical and structural representation components of Aivora Sovereign Engine.

| Consumer | Integration responsibility |
|---|---|
| `aivora-lexical` | Extraction of 11 lexical features |
| `aivora-ast` | Extraction of 11 structural features |
| `aivora-representation` | Indirect integration through lexical and structural extractors |

The hybrid representation combines both feature families into a unified 22-dimensional vector without requiring an independent mathematical implementation.

The Siamese CNN consumes token sequences directly and does not require these handcrafted similarity and distance operations.

This separation allows each experimental executable to include only the mathematical and representational components required by its selected architecture.

The library is integrated into native executables during compilation and does not require a separately installed mathematical runtime.

## Build and Verification

Execute the following commands from the Aivora Sovereign Engine workspace root.

### Format

```bash
cargo fmt --all -- --check
```

### Compilation

```bash
cargo check -p aivora-math
```

### Unit and Documentation Tests

```bash
cargo test -p aivora-math
```

### Optimized Validation

```bash
cargo test --release -p aivora-math
```

### Static Analysis

```bash
cargo clippy -p aivora-math --all-targets -- -D warnings
```

### Locked Offline Validation

```bash
cargo test --locked --offline -p aivora-math
```

This command assumes workspace dependencies are already available locally.

### Dependency Inspection

```bash
cargo tree -p aivora-math
```

### Release Compilation

```bash
cargo build --release -p aivora-math
```

## Documentation

The technical documentation is generated directly from the source code using Rustdoc.

This README is incorporated into the crate-level documentation through the `include_str!` macro, establishing a single source of truth for repository documentation and the generated API reference.

### Generate Public Documentation

```bash
RUSTDOCFLAGS="-D warnings" \
    cargo doc -p aivora-math --no-deps --open
```

### Generate Complete Engineering Documentation

```bash
RUSTDOCFLAGS="-D warnings" \
    cargo doc -p aivora-math --no-deps --document-private-items --open
```

### Generate Workspace Documentation

```bash
cargo docs
```

The complete documentation includes mathematical definitions, algorithmic specifications, public interfaces, private implementation details, numerical conventions, complexity analysis, and executable examples.

Documentation comments do not introduce a documentation runtime into the production inference executable. The visual badges are remote images for documentation rendering only; they are not required for compilation or inference.

## Performance Evaluation

The mathematical primitives are designed to minimize computational and memory overhead during feature comparison.

Their theoretical complexity characteristics must be distinguished from empirically measured execution performance.

The broader Aivora experimental campaign evaluates:

- Native inference latency.
- Executable footprint.
- Peak resident memory.
- Representation extraction overhead.
- Predictive performance.
- Multiobjective resource-efficiency trade-offs.

No measured performance claims are established by theoretical complexity alone.

Benchmark results must be produced using the controlled experimental methodology defined by the research protocol.

## Research Context

This library supports the experimental investigation:

**Resource-Constrained Code Clone Detection: An Empirical Study of Lexical, Structural and Learned Representations for Sovereign Machine Learning.**

The investigation evaluates the relationship between representational complexity, predictive quality, computational requirements, and native deployment efficiency.

By establishing a shared mathematical foundation, `aivora-math` reduces implementation-level inconsistencies between lexical, structural, and hybrid representations.

Its contribution is not the introduction of new mathematical similarity metrics, but their consistent, dependency-conscious implementation within a reproducible sovereign machine learning architecture.

---

**Aivora AI**

Sovereign Engine / Research Division

*Your intelligence. Your infrastructure. Your rules.*