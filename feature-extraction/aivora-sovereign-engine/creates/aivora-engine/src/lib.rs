//! Aivora Engine — sovereign native code similarity execution.
//!
//! This crate provides the unified source-to-prediction interface
//! of the Aivora Sovereign Engine.
//!
//! It coordinates verified artifact initialization, canonical
//! representation extraction, native mathematical inference,
//! and optional execution instrumentation.
//!
//! # Architecture
//!
//! ```text
//! Application
//!     |
//!     v
//! EngineConfig
//!     |
//!     v
//! Engine::load
//!     |
//!     +-- Verified model artifact
//!     +-- Verified vocabulary, when required
//!     |
//!     v
//! SourcePair
//!     |
//!     v
//! Canonical input validation
//!     |
//!     v
//! Canonical representation
//!     |
//!     v
//! Native inference
//!     |
//!     v
//! EngineOutput
//! ```
//!
//! # Execution Properties
//!
//! - Native Rust execution without an external ML runtime.
//! - Offline prediction without network requests.
//! - Verified model artifact initialization.
//! - Borrowed source-code input.
//! - Immutable model ownership.
//! - Canonical representation and inference dispatch.
//! - Typed operational errors.
//! - Optional monotonic execution instrumentation.
//! - No implicit representation caching.
//!
//! # Experimental Configurations
//!
//! | Experiment | Representation | Model |
//! |------------|----------------|-------|
//! | E01 | Lexical | Logistic regression |
//! | E02 | Lexical | Gradient boosting |
//! | E03 | Lexical | Multilayer perceptron |
//! | E04 | Structural | Logistic regression |
//! | E05 | Structural | Gradient boosting |
//! | E06 | Structural | Multilayer perceptron |
//! | E07 | Hybrid | Logistic regression |
//! | E08 | Hybrid | Gradient boosting |
//! | E09 | Hybrid | Multilayer perceptron |
//! | E10 | Sequence | Siamese convolutional network |
//!
//! # Feature Configuration
//!
//! Individual experiments can be enabled through their respective
//! Cargo features, from `e01` through `e10`.
//!
//! Applications should enable only the experimental configurations
//! required by their deployment or research workload.
//!
//! Builds without mathematical model families retain configuration,
//! source validation, and error handling interfaces.
//!
//! # Source Validation
//!
//! Source fragments are accepted as borrowed byte buffers or UTF-8
//! string slices.
//!
//! ```
//! use aivora_engine::SourcePair;
//!
//! let pair = SourcePair::from_text(
//!     "def square(x): return x * x",
//!     "def square(n): return n * n",
//! );
//!
//! let validated = pair.validate().unwrap();
//!
//! assert_eq!(validated.first(), "def square(x): return x * x");
//! assert_eq!(validated.second(), "def square(n): return n * n");
//! ```
//!
//! Source validation establishes encoding and size invariants.
//! Representation-specific requirements are evaluated separately.
//!
//! # Verified Artifact Identity
//!
//! Model artifacts must be associated with an independently
//! trusted SHA-256 digest.
//!
//! ```
//! use aivora_engine::{format_sha256, parse_sha256};
//!
//! let original = [0xAB; 32];
//! let encoded = format_sha256(&original);
//! let decoded = parse_sha256(&encoded).unwrap();
//!
//! assert_eq!(decoded, original);
//! ```
//!
//! An integrity digest does not independently establish publisher
//! authenticity. The caller must obtain the expected digest from
//! a trusted release or experimental manifest.
//!
//! # Failure Semantics
//!
//! Operational failures are represented by typed errors.
//!
//! A failed representation or prediction is never converted into
//! a successful negative classification.
//!
//! # Scientific Measurement
//!
//! Ordinary execution performs no instrumentation clock reads.
//!
//! Instrumented execution follows the same mathematical pipeline
//! and additionally records stage-level and total durations.
//!
//! Timing values describe observed execution durations and are
//! not guarantees of clock resolution or future performance.
//!
//! # Security and Privacy
//!
//! Submitted source fragments are treated strictly as data.
//! The engine does not execute them, upload them, or retain them
//! after predictive execution.
//!
//! Diagnostic formatting avoids displaying original source
//! contents. Applications must apply their own disclosure policies
//! when inspecting upstream errors.
//!
//! # Interpretation
//!
//! Similarity predictions support code analysis and research.
//! They do not independently establish plagiarism, authorship,
//! intent, or academic misconduct.

#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

// ================================================================
// Public Modules
// ================================================================

pub mod config;
pub mod error;
pub mod input;

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
))]
pub mod engine;

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
))]
pub mod instrumentation;

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
))]
pub mod output;

// ================================================================
// Canonical Configuration
// ================================================================

pub use config::{
    ArtifactIdentity, ConfigError, EngineConfig, format_sha256, parse_sha256,
};

// ================================================================
// Operational Errors
// ================================================================

pub use error::{EngineError, EngineErrorCategory, EngineResult, SourceSide};

// ================================================================
// Source Input
// ================================================================

pub use input::{MAX_SOURCE_BYTES, SourcePair, ValidatedSourcePair};

// ================================================================
// Canonical Experimental Metadata
// ================================================================

pub use aivora_inference::{
    ArtifactDigest, ArtifactLimits, ExperimentId, ExperimentSchema,
    ModelFamily, RepresentationKind,
};

// ================================================================
// Native Execution
// ================================================================

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
))]
pub use engine::Engine;

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
))]
pub use output::EngineOutput;

// ================================================================
// Native Numerical Metadata
// ================================================================

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
))]
pub use aivora_inference::{
    BinaryClass, DecisionThreshold, ModelOutput, NativeLogit, NumericPrecision,
    Prediction, PredictionScore,
};

// ================================================================
// Performance Instrumentation
// ================================================================

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
))]
pub use instrumentation::{
    EXECUTION_STAGE_COUNT, ExecutionStage, MeasuredPrediction,
    TOTAL_STAGE_NAME, TimingReport,
};
