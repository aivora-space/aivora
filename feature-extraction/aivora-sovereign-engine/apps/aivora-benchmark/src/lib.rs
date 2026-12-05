//! Aivora Benchmark — native scientific execution infrastructure.
//!
//! This crate provides the testable application components of
//! the Aivora native scientific benchmark executable.
//!
//! The benchmark connects an external scientific orchestration
//! framework to the canonical Aivora Engine through a bounded,
//! persistent NDJSON transport.
//!
//! # Architecture
//!
//! ```text
//! External scientific orchestrator
//!             |
//!             v
//!     NDJSON standard streams
//!             |
//!             v
//!     Bounded transport
//!             |
//!             v
//!     Scientific wire protocol
//!             |
//!             v
//!     Verified native worker
//!             |
//!             v
//!     Aivora Engine
//!             |
//!             v
//!     Native prediction and timing
//! ```
//!
//! # Responsibilities
//!
//! The benchmark provides:
//!
//! - Strict command-line configuration.
//! - Explicit experimental candidate availability.
//! - Verified model and vocabulary initialization.
//! - Persistent sequential source-pair execution.
//! - Canonical native prediction and timing.
//! - Bounded NDJSON frame acquisition.
//! - Correlated success and failure responses.
//! - Optional verified readiness handshake.
//! - Initialization-only resource probing.
//! - Stable application diagnostic identifiers.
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
//! Each experiment can be explicitly enabled through its
//! corresponding Cargo candidate feature.
//!
//! Independent experimental builds should disable default
//! features and enable only their designated candidate.
//!
//! At least one experimental candidate must be enabled.
//!
//! Benchmark-level candidate availability is intentionally
//! narrower than the additive feature capabilities of the
//! underlying engine.
//!
//! # Scientific Isolation
//!
//! The benchmark accepts primary training requests only for
//! warmup run r00.
//!
//! Primary validation requests are accepted for measured runs
//! r01, r02, and r03.
//!
//! Test and sensitivity partitions are rejected by the current
//! scientific transport contract.
//!
//! Declared partition identity does not independently establish
//! dataset provenance. Membership and integrity verification
//! remain the responsibility of the scientific orchestrator.
//!
//! # Native Timing
//!
//! The benchmark preserves independently observed native
//! validation, representation, inference, and total durations.
//!
//! Artifact initialization, transport decoding, response
//! construction, serialization, and standard-stream operations
//! are excluded from successful predictive timing.
//!
//! Timing values are never increased, rounded, or reconstructed
//! to satisfy numerical acceptance requirements.
//!
//! # Failure Accounting
//!
//! Recoverable request failures preserve their original
//! correlation identity.
//!
//! Fatal protocol, initialization, execution, or transport
//! failures terminate the worker.
//!
//! Operational failures are never represented as successful
//! negative classifications.
//!
//! # External Orchestration
//!
//! The benchmark deliberately does not implement:
//!
//! - Dataset acquisition or partition scheduling.
//! - Warmup scheduling.
//! - Process watchdogs and timeout recovery.
//! - Training or hyperparameter optimization.
//! - Statistical aggregation or confidence intervals.
//! - Predictive metric calculation.
//! - Multiobjective candidate selection.
//! - Official experimental policy approval.
//!
//! These responsibilities belong to the external scientific
//! orchestration framework.
//!
//! # Security and Privacy
//!
//! Source fragments are treated strictly as data.
//!
//! The benchmark does not execute submitted code or perform
//! network requests.
//!
//! Diagnostic formatting does not reproduce submitted source
//! contents by default.
//!
//! The application does not establish an operating-system
//! sandbox or replace external resource enforcement.
//!
//! # Example: Argument Parsing
//!
//! ```
//! use std::ffi::OsString;
//!
//! use aivora_benchmark::{Command, parse_args};
//!
//! let command = parse_args([OsString::from("--help")])
//!     .unwrap();
//!
//! assert!(matches!(command, Command::Help));
//! ```
//!
//! # Example: Canonical Correlation Identity
//!
//! ```
//! use aivora_benchmark::{
//!     valid_pair_hash, valid_run_id,
//! };
//!
//! let pair_hash = "ab".repeat(32);
//!
//! assert!(valid_pair_hash(&pair_hash));
//! assert!(valid_run_id("r01"));
//! assert!(!valid_run_id("invalid"));
//! ```
//!
//! # Example: Timing Preservation
//!
//! ```
//! use aivora_benchmark::Timings;
//!
//! let timings = Timings::try_new(
//!     Some(100),
//!     Some(200),
//!     Some(300),
//!     650,
//! ).unwrap();
//!
//! assert!(timings.is_complete());
//! assert_eq!(timings.total_ns(), 650);
//! ```
//!
//! The timing values above are synthetic documentation fixtures,
//! not observed scientific performance measurements.
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![warn(rustdoc::broken_intra_doc_links)]

// ================================================================
// Experimental Build Requirements
// ================================================================

#[cfg(not(any(
    feature = "e01",
    feature = "e02",
    feature = "e03",
    feature = "e04",
    feature = "e05",
    feature = "e06",
    feature = "e07",
    feature = "e08",
    feature = "e09",
    feature = "e10",
)))]
compile_error!("aivora-benchmark requires at least one experimental feature");

// ================================================================
// Public Application Modules
// ================================================================

pub mod args;
pub mod error;
pub mod protocol;
pub mod transport;
pub mod worker;

// ================================================================
// Command-Line Configuration
// ================================================================

pub use args::{
    Command, ExecutionMode, RunOptions, enabled_experiments,
    experiment_enabled, parse_args,
};

// ================================================================
// Application Error Contract
// ================================================================

pub use error::{BenchmarkError, BenchmarkResult, RequestError};

// ================================================================
// Scientific Wire Protocol
// ================================================================

pub use protocol::{
    MAX_RECORD_BYTES, PAIR_HASH_LENGTH, RUN_ID_LENGTH, Ready, Request,
    Response, SCHEMA_VERSION, Timings, VALIDATION_RUN_IDS, VALIDATION_SPLIT,
    WARMUP_RUN_ID, WARMUP_SPLIT, experiment_name, valid_pair_hash,
    valid_run_id,
};

// ================================================================
// Native Worker
// ================================================================

pub use worker::Worker;

// ================================================================
// Persistent Transport
// ================================================================

pub use transport::{serve, write_probe, write_ready};
