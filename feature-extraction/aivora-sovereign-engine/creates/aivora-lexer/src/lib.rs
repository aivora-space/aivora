#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

// ================================================================
// AIVORA AI
// Sovereign Engine / Research Division
//
// Canonical Lexical Representation
// ================================================================

pub mod error;
pub mod grammar;
pub mod representation;
pub mod scanner;
pub mod token;

// ================================================================
// Public API
// ================================================================

pub use error::{
    LexerError, LexerResult, MAX_SOURCE_BYTES, validate_source,
    validate_source_bytes, validate_source_size,
};

pub use grammar::{LEXICAL_SPEC_ID, UNICODE_VERSION};

pub use representation::{
    LexicalLine, LexicalRepresentation, RepresentationError,
};

pub use scanner::{tokenize, tokenize_bytes};

pub use token::{
    IDENTIFIER_TOKEN, NUMBER_TOKEN, STRING_TOKEN, Token, TokenKind, TokenView,
};
