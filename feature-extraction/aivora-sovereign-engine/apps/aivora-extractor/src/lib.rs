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
