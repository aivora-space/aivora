//! Aivora Token Extractor — native lexical token extraction.
//!
//! Part of the Aivora Sovereign Engine V2 research ecosystem.
//!
//! # Overview
//!
//! This executable provides a command-line transport boundary
//! for extracting source-code tokens using the native Aivora
//! lexical analysis implementation.
//!
//! It supports research workflows that require consistent
//! token extraction across dataset preparation, vocabulary
//! construction, and canonical representation development.
//!
//! # Responsibilities
//!
//! - Accept source-code extraction requests.
//! - Delegate lexical processing to native Aivora components.
//! - Preserve the applicable token representation contracts.
//! - Return structured extraction results.
//! - Report processing and transport failures.
//!
//! # Architectural Boundary
//!
//! This executable is an application adapter. Lexical analysis
//! and token representation logic belong to the underlying
//! Sovereign Engine libraries.
//!
//! It does not train machine-learning models or perform
//! source-code similarity classification.
//!
//! # Scientific Reproducibility
//!
//! Token extraction must remain consistent with the
//! representation and vocabulary contracts associated with
//! the corresponding experimental checkpoint.
//!
//! # Security
//!
//! Submitted source code is treated as analytical input.
//! The extractor is not an operating-system sandbox.


#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[doc = "Canonical dataset extraction protocol identifier."]
pub const PROTOCOL_ID: &str = "EXTRACTOR-01";

#[doc = "Supported canonical dataset extraction protocol version."]
pub const PROTOCOL_VERSION: u32 = 1;

#[doc = "Typed canonical extraction requests, responses and errors."]
pub mod protocol;

pub use protocol::{
    AuditRequest, AuditResponse, ErrorCategory, ErrorCode,
    MAX_ERROR_DETAIL_BYTES, MAX_REQUEST_BYTES, MAX_REQUEST_ID_BYTES,
    MAX_RESPONSE_BYTES, bounded_detail, decode_request, valid_request_id,
};

#[doc = "Canonical source auditing and fingerprint measurements."]
pub mod audit;

pub use audit::{
    LexicalAudit, LexicalAuditError, audit_lexical, exact_fingerprint,
    lexer_error_code, normalized_fingerprint,
};

pub use audit::{
    StructuralAudit, ast_error_code, audit_source, audit_structural,
};

#[doc = "Bounded JSON Lines transport implementation."]
pub mod stream;

pub use stream::serve;
