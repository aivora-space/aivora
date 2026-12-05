//! Native cross-language parity verification for Aivora.
//!
//! This application connects independently trained reference
//! models to the canonical native inference library.
//!
//! # Responsibilities
//!
//! - Load trusted, versioned model artifacts.
//! - Validate experimental and vocabulary identities.
//! - Decode bounded binary requests.
//! - Execute canonical mathematical inference.
//! - Return native logits, scores and binary classifications.
//!
//! # Architectural boundaries
//!
//! This crate does not train models, optimize thresholds, calculate
//! statistical metrics or implement mathematical inference.
//!
//! The Python research pipeline remains responsible for reference
//! predictions and cross-language comparison.
//!
//! # Transport
//!
//! Requests are read from standard input. Successful responses are
//! written to standard output. Diagnostics belong to standard error.
//!
//! A failed request produces no successful response frame.
//!
//! All multibyte numerical fields use little-endian encoding.
//! Neural logits and scores are widened from their native precision
//! without additional numerical computation.
#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

pub mod error;
pub mod execution;
pub mod protocol;

pub use error::{ParityError, ParityResult};

pub use execution::{ParitySession, parse_sha256};

pub use protocol::{
    HEADER_BYTES, Header, MAX_ROWS, PredictionRecord, REQUEST_MAGIC,
    RESPONSE_MAGIC, RESPONSE_RECORD_BYTES,
};
