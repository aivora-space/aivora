//! Typed error contract for canonical lexical processing.
//!
//! Aivora AI - Sovereign Engine / Research Division
//!
//! This module defines the operational errors associated with
//! lexical source-code processing.
//!
//! Errors are represented using explicit, inspectable Rust types
//! rather than unstructured strings or application-specific exit
//! codes.
//!
//! # Research Context
//!
//! The Aivora V2 experimental protocol requires consistent input
//! validation, explicit failure reporting, and reproducible
//! accounting of rejected source-code fragments.
//!
//! Lexical processing failures must never be silently converted
//! into empty representations, synthetic feature vectors, or
//! negative classification results.
//!
//! # Architectural Boundaries
//!
//! This module is responsible for:
//!
//! - Source-size validation.
//! - UTF-8 encoding validation.
//! - Typed allocation failure reporting.
//! - Representation error propagation.
//! - Stable machine-readable error codes.
//! - Human-readable diagnostic formatting.
//!
//! It does not perform lexical scanning, grammatical validation,
//! dataset filtering, or machine learning inference.
//!
//! # Error Philosophy
//!
//! The canonical lexer is an approximate lexical scanner rather
//! than a complete Python grammar validator.
//!
//! Consequently, unsupported lexical constructs, unknown symbols,
//! and syntactically invalid Python are not automatically treated
//! as operational failures.
//!
//! Empty token sequences are also valid lexical representations.
//! Their eligibility for experimental inclusion is determined by
//! the downstream cohort-validation policy.
//!
//! # Privacy
//!
//! Error messages contain numerical metadata and structural
//! diagnostics rather than original source-code contents.
//!
//! This reduces the possibility of exposing confidential source
//! fragments through ordinary error reporting.
//!
//! # Implementation Guarantees
//!
//! - No third-party dependencies.
//! - No unsafe code.
//! - Explicit error variants.
//! - Standard Rust error interoperability.
//! - Stable machine-readable error identifiers.
//! - No source-code contents embedded in error values.

use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;
use std::str::{self, Utf8Error};

use crate::representation::RepresentationError;

// ================================================================
// Input Contract
// ================================================================

/// Maximum supported source-fragment length in UTF-8 bytes.
///
/// The Aivora V2 experimental input contract proposes a maximum
/// source size of 65,536 bytes per fragment.
///
/// The limit applies to the original encoded source, including
/// whitespace, comments, and literal contents discarded during
/// lexical normalization.
///
/// # Boundary Conditions
///
/// - Inputs containing exactly 65,536 bytes are accepted.
/// - Inputs containing more than 65,536 bytes are rejected.
/// - Empty inputs remain valid at the lexical processing layer.
///
/// The limit must remain consistent across training, validation,
/// testing, and native inference once the protocol is frozen.
///
/// Changing this value may affect experimental coverage and
/// resource consumption and therefore requires explicit versioning.
pub const MAX_SOURCE_BYTES: usize = 65_536;

/// Stable machine-readable identifier for an oversized source.
pub const SOURCE_TOO_LARGE_CODE: &str = "source_too_large";

/// Stable machine-readable identifier for invalid UTF-8 input.
pub const INVALID_UTF8_CODE: &str = "invalid_utf8";

/// Stable machine-readable identifier for allocation failure.
pub const ALLOCATION_FAILED_CODE: &str = "allocation_failed";

/// Stable machine-readable identifier for representation failure.
pub const INVALID_REPRESENTATION_CODE: &str = "invalid_representation";

// ================================================================
// Lexical Error Type
// ================================================================

/// Operational failure encountered during lexical processing.
///
/// This enumeration provides a structured error contract shared
/// by the scanner and its downstream consumers.
///
/// # Error Categories
///
/// | Variant | Classification |
/// |---|---|
/// | `SourceTooLarge` | Input validation failure |
/// | `InvalidUtf8` | Input encoding failure |
/// | `AllocationFailed` | Resource failure |
/// | `InvalidRepresentation` | Structural invariant failure |
///
/// # Research Considerations
///
/// Error variants can be converted into stable machine-readable
/// identifiers through [`LexerError::code`].
///
/// These identifiers are suitable for rejection logs, coverage
/// measurements, benchmark records, and experimental reports.
///
/// Human-readable messages are intended for diagnostics rather
/// than persistent programmatic classification.
///
/// # Privacy Considerations
///
/// Error values do not retain original source-code strings or
/// lexical byte sequences.
///
/// # Examples
///
/// ```
/// use aivora_lexer::{LexerError, MAX_SOURCE_BYTES};
///
/// let error = LexerError::SourceTooLarge {
///     actual_bytes: MAX_SOURCE_BYTES + 1,
///     max_bytes: MAX_SOURCE_BYTES,
/// };
///
/// assert_eq!(error.code(), "source_too_large");
/// assert!(error.is_input_error());
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum LexerError {
    /// The original source exceeds the supported byte limit.
    SourceTooLarge {
        /// Actual source length in bytes.
        actual_bytes: usize,

        /// Maximum permitted source length in bytes.
        max_bytes: usize,
    },

    /// The supplied source buffer does not contain valid UTF-8.
    ///
    /// The underlying error preserves the position and length
    /// information provided by Rust's UTF-8 validator.
    ///
    /// Original source bytes are not retained.
    InvalidUtf8(Utf8Error),

    /// A fallible memory reservation operation failed.
    ///
    /// This variant represents errors returned by collection
    /// methods such as `Vec::try_reserve`.
    ///
    /// It does not guarantee recovery from every possible
    /// process-level allocation failure.
    AllocationFailed(TryReserveError),

    /// The scanner produced an invalid lexical representation.
    ///
    /// The underlying error identifies the violated structural
    /// invariant.
    ///
    /// When produced by the canonical scanner, this condition
    /// generally indicates an implementation defect rather than
    /// invalid Python syntax.
    InvalidRepresentation(RepresentationError),
}

impl LexerError {
    /// Returns a stable machine-readable error identifier.
    ///
    /// The identifier is independent of human-readable diagnostic
    /// formatting and contains no source-code information.
    ///
    /// # Returns
    ///
    /// One of the documented lexical error identifiers:
    ///
    /// - `source_too_large`
    /// - `invalid_utf8`
    /// - `allocation_failed`
    /// - `invalid_representation`
    ///
    /// # Complexity
    ///
    /// Constant time and auxiliary space, with no heap allocations.
    ///
    /// # Examples
    ///
    /// ```
    /// use aivora_lexer::LexerError;
    ///
    /// let error = LexerError::SourceTooLarge {
    ///     actual_bytes: 100_000,
    ///     max_bytes: 65_536,
    /// };
    ///
    /// assert_eq!(error.code(), "source_too_large");
    /// ```
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::SourceTooLarge { .. } => SOURCE_TOO_LARGE_CODE,
            Self::InvalidUtf8(_) => INVALID_UTF8_CODE,
            Self::AllocationFailed(_) => ALLOCATION_FAILED_CODE,
            Self::InvalidRepresentation(_) => INVALID_REPRESENTATION_CODE,
        }
    }

    /// Reports whether the error originates from invalid input.
    ///
    /// Input errors include source-size and UTF-8 encoding
    /// violations.
    ///
    /// Allocation and representation failures are classified
    /// separately because they do not necessarily indicate
    /// invalid source input.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub const fn is_input_error(&self) -> bool {
        matches!(self, Self::SourceTooLarge { .. } | Self::InvalidUtf8(_))
    }

    /// Reports whether the error represents a resource failure.
    ///
    /// A resource failure is currently defined as an unsuccessful
    /// fallible memory reservation operation.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub const fn is_resource_error(&self) -> bool {
        matches!(self, Self::AllocationFailed(_))
    }

    /// Reports whether a representation invariant was violated.
    ///
    /// When produced by the canonical scanner, this condition
    /// should be investigated as a possible implementation defect.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub const fn is_representation_error(&self) -> bool {
        matches!(self, Self::InvalidRepresentation(_))
    }
}

// ================================================================
// Human-Readable Diagnostics
// ================================================================

impl fmt::Display for LexerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceTooLarge {
                actual_bytes,
                max_bytes,
            } => write!(
                f,
                "source contains {actual_bytes} bytes, \
                 exceeding the maximum of {max_bytes} bytes"
            ),

            Self::InvalidUtf8(error) => match error.error_len() {
                Some(length) => write!(
                    f,
                    "invalid UTF-8 at byte {}, \
                         invalid sequence length: {length}",
                    error.valid_up_to()
                ),

                None => write!(
                    f,
                    "incomplete UTF-8 sequence at byte {}",
                    error.valid_up_to()
                ),
            },

            Self::AllocationFailed(error) => {
                write!(f, "lexical allocation failed: {error}")
            }

            Self::InvalidRepresentation(error) => {
                write!(f, "invalid lexical representation: {error}")
            }
        }
    }
}

// ================================================================
// Standard Error Interoperability
// ================================================================

impl Error for LexerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::SourceTooLarge { .. } => None,

            Self::InvalidUtf8(error) => Some(error),

            Self::AllocationFailed(error) => Some(error),

            Self::InvalidRepresentation(error) => Some(error),
        }
    }
}

impl From<Utf8Error> for LexerError {
    fn from(error: Utf8Error) -> Self {
        Self::InvalidUtf8(error)
    }
}

impl From<TryReserveError> for LexerError {
    fn from(error: TryReserveError) -> Self {
        Self::AllocationFailed(error)
    }
}

impl From<RepresentationError> for LexerError {
    fn from(error: RepresentationError) -> Self {
        Self::InvalidRepresentation(error)
    }
}

// ================================================================
// Result Contract
// ================================================================

/// Result type returned by fallible lexical operations.
///
/// This alias establishes a consistent error contract throughout
/// the lexical processing pipeline.
///
/// # Examples
///
/// ```
/// use aivora_lexer::{LexerResult, validate_source_size};
///
/// fn validate() -> LexerResult<()> {
///     validate_source_size(1024)?;
///
///     Ok(())
/// }
///
/// assert!(validate().is_ok());
/// ```
pub type LexerResult<T> = Result<T, LexerError>;

// ================================================================
// Input Validation
// ================================================================

/// Validates an original source-fragment length.
///
/// The supplied length must describe the original encoded source
/// rather than a normalized token sequence.
///
/// # Arguments
///
/// - `source_byte_len`: Original source length in bytes.
///
/// # Returns
///
/// Returns `Ok(())` when the input length does not exceed
/// [`MAX_SOURCE_BYTES`].
///
/// Empty source fragments are accepted.
///
/// # Errors
///
/// Returns [`LexerError::SourceTooLarge`] when the supplied length
/// exceeds the supported maximum.
///
/// # Complexity
///
/// - Time: `O(1)`.
/// - Auxiliary space: `O(1)`.
/// - Heap allocations: none.
///
/// # Examples
///
/// ```
/// use aivora_lexer::{
///     validate_source_size, LexerError, MAX_SOURCE_BYTES,
/// };
///
/// assert!(validate_source_size(0).is_ok());
/// assert!(validate_source_size(MAX_SOURCE_BYTES).is_ok());
///
/// assert!(matches!(
///     validate_source_size(MAX_SOURCE_BYTES + 1),
///     Err(LexerError::SourceTooLarge { .. })
/// ));
/// ```
pub const fn validate_source_size(source_byte_len: usize) -> LexerResult<()> {
    if source_byte_len > MAX_SOURCE_BYTES {
        return Err(LexerError::SourceTooLarge {
            actual_bytes: source_byte_len,
            max_bytes: MAX_SOURCE_BYTES,
        });
    }

    Ok(())
}

/// Validates a source fragment already represented as a Rust string.
///
/// Rust string slices are guaranteed to contain valid UTF-8.
///
/// Consequently, this function only needs to validate the encoded
/// source length.
///
/// # Arguments
///
/// - `source`: Borrowed UTF-8 source string.
///
/// # Errors
///
/// Returns [`LexerError::SourceTooLarge`] if the original encoded
/// source exceeds the supported byte limit.
///
/// # Complexity
///
/// Constant time and auxiliary space, with no heap allocations.
///
/// # Examples
///
/// ```
/// use aivora_lexer::validate_source;
///
/// assert!(validate_source("").is_ok());
/// assert!(validate_source("return value").is_ok());
/// assert!(validate_source("café").is_ok());
/// ```
pub fn validate_source(source: &str) -> LexerResult<()> {
    validate_source_size(source.len())
}

/// Validates a source buffer and borrows it as a UTF-8 string.
///
/// The operation first validates the original byte length and
/// then checks UTF-8 encoding.
///
/// No source bytes are copied or modified.
///
/// # Validation Order
///
/// 1. Validate the original source length.
/// 2. Validate UTF-8 encoding.
/// 3. Return a borrowed string slice.
///
/// When an input violates both requirements, the size error takes
/// precedence over the encoding error.
///
/// # Errors
///
/// Returns [`LexerError::SourceTooLarge`] for oversized input.
///
/// Returns [`LexerError::InvalidUtf8`] for malformed or incomplete
/// UTF-8 encoding.
///
/// # Complexity
///
/// Let `n` denote the source length in bytes.
///
/// - Time: `O(n)` in the worst case.
/// - Auxiliary space: `O(1)`.
/// - Heap allocations: none.
///
/// Oversized inputs are rejected before encoding validation.
///
/// # Examples
///
/// ```
/// use aivora_lexer::validate_source_bytes;
///
/// let source = b"return value";
///
/// let validated = validate_source_bytes(source).unwrap();
///
/// assert_eq!(validated, "return value");
/// assert_eq!(validated.as_ptr(), source.as_ptr());
/// ```
pub fn validate_source_bytes(source: &[u8]) -> LexerResult<&str> {
    validate_source_size(source.len())?;

    Ok(str::from_utf8(source)?)
}

// ================================================================
// Validation Suite
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ------------------------------------------------------------
    // Source Size Validation
    // ------------------------------------------------------------

    #[test]
    fn canonical_source_size_limit() {
        assert_eq!(MAX_SOURCE_BYTES, 65_536);
    }

    #[test]
    fn empty_source_size_is_valid() {
        assert!(validate_source_size(0).is_ok());
    }

    #[test]
    fn ordinary_source_size_is_valid() {
        assert!(validate_source_size(1024).is_ok());
    }

    #[test]
    fn source_below_limit_is_valid() {
        assert!(validate_source_size(MAX_SOURCE_BYTES - 1).is_ok());
    }

    #[test]
    fn exact_source_size_limit_is_valid() {
        assert!(validate_source_size(MAX_SOURCE_BYTES).is_ok());
    }

    #[test]
    fn source_above_limit_is_rejected() {
        let error = validate_source_size(MAX_SOURCE_BYTES + 1).unwrap_err();

        assert!(matches!(
            error,
            LexerError::SourceTooLarge {
                actual_bytes: 65_537,
                max_bytes: 65_536,
            }
        ));
    }

    #[test]
    fn maximum_usize_source_size_is_rejected() {
        let error = validate_source_size(usize::MAX).unwrap_err();

        match error {
            LexerError::SourceTooLarge {
                actual_bytes,
                max_bytes,
            } => {
                assert_eq!(actual_bytes, usize::MAX);
                assert_eq!(max_bytes, MAX_SOURCE_BYTES);
            }

            other => panic!("unexpected error: {other}"),
        }
    }

    // ------------------------------------------------------------
    // String Input Validation
    // ------------------------------------------------------------

    #[test]
    fn empty_string_is_valid() {
        assert!(validate_source("").is_ok());
    }

    #[test]
    fn ordinary_python_source_is_valid() {
        assert!(validate_source("def f(x): return x").is_ok());
    }

    #[test]
    fn comment_only_source_is_valid() {
        assert!(validate_source("# comment").is_ok());
    }

    #[test]
    fn whitespace_only_source_is_valid() {
        assert!(validate_source(" \t\n").is_ok());
    }

    #[test]
    fn syntax_validation_is_not_performed() {
        assert!(validate_source("def (").is_ok());
    }

    #[test]
    fn exact_length_string_is_valid() {
        let source = "a".repeat(MAX_SOURCE_BYTES);

        assert!(validate_source(&source).is_ok());
    }

    #[test]
    fn oversized_string_is_rejected() {
        let source = "a".repeat(MAX_SOURCE_BYTES + 1);

        assert!(matches!(
            validate_source(&source),
            Err(LexerError::SourceTooLarge { .. })
        ));
    }

    #[test]
    fn unicode_size_is_measured_in_bytes() {
        let source = "é".repeat(MAX_SOURCE_BYTES / 2);

        assert_eq!(source.len(), MAX_SOURCE_BYTES);
        assert!(validate_source(&source).is_ok());
    }

    #[test]
    fn oversized_unicode_source_is_rejected() {
        let source = "é".repeat(MAX_SOURCE_BYTES / 2 + 1);

        assert_eq!(source.len(), MAX_SOURCE_BYTES + 2);

        assert!(matches!(
            validate_source(&source),
            Err(LexerError::SourceTooLarge { .. })
        ));
    }

    // ------------------------------------------------------------
    // UTF-8 Validation
    // ------------------------------------------------------------

    #[test]
    fn empty_byte_buffer_is_valid() {
        assert_eq!(validate_source_bytes(b"").unwrap(), "");
    }

    #[test]
    fn ascii_byte_buffer_is_valid() {
        let source = b"return value";

        assert_eq!(validate_source_bytes(source).unwrap(), "return value",);
    }

    #[test]
    fn unicode_byte_buffer_is_valid() {
        let source = "café".as_bytes();

        assert_eq!(validate_source_bytes(source).unwrap(), "café");
    }

    #[test]
    fn validated_source_borrows_original_buffer() {
        let source = b"return value";

        let validated = validate_source_bytes(source).unwrap();

        assert_eq!(validated.as_ptr(), source.as_ptr());
        assert_eq!(validated.len(), source.len());
    }

    #[test]
    fn invalid_utf8_is_rejected() {
        let source = [0x61, 0xFF];

        let error = validate_source_bytes(&source).unwrap_err();

        match error {
            LexerError::InvalidUtf8(error) => {
                assert_eq!(error.valid_up_to(), 1);
                assert_eq!(error.error_len(), Some(1));
            }

            other => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn incomplete_utf8_is_rejected() {
        let source = [0x61, 0xC3];

        let error = validate_source_bytes(&source).unwrap_err();

        match error {
            LexerError::InvalidUtf8(error) => {
                assert_eq!(error.valid_up_to(), 1);
                assert_eq!(error.error_len(), None);
            }

            other => panic!("unexpected error: {other}"),
        }
    }

    #[test]
    fn source_size_validation_precedes_utf8_validation() {
        let source = vec![0xFF; MAX_SOURCE_BYTES + 1];

        assert!(matches!(
            validate_source_bytes(&source),
            Err(LexerError::SourceTooLarge { .. })
        ));
    }

    // ------------------------------------------------------------
    // Error Conversion
    // ------------------------------------------------------------

    #[test]
    fn utf8_error_conversion() {
        let source = [std::hint::black_box(0xFF_u8)];

        let original = str::from_utf8(&source).unwrap_err();

        let converted = LexerError::from(original);

        assert!(matches!(converted, LexerError::InvalidUtf8(_)));
    }

    #[test]
    fn allocation_error_conversion() {
        // A reservation exceeding the supported allocation
        // capacity fails without allocating an enormous buffer.
        let mut storage = Vec::<u8>::new();

        let original = storage.try_reserve(usize::MAX).unwrap_err();

        let converted = LexerError::from(original);

        assert!(matches!(converted, LexerError::AllocationFailed(_)));
    }

    #[test]
    fn representation_error_conversion() {
        let original = RepresentationError::IncompleteCoverage {
            covered_tokens: 0,
            token_count: 3,
        };

        let converted = LexerError::from(original);

        match converted {
            LexerError::InvalidRepresentation(error) => {
                assert_eq!(error, original);
            }

            other => panic!("unexpected error: {other}"),
        }
    }

    // ------------------------------------------------------------
    // Machine-Readable Error Contract
    // ------------------------------------------------------------

    #[test]
    fn source_size_error_code() {
        let error = validate_source_size(MAX_SOURCE_BYTES + 1).unwrap_err();

        assert_eq!(error.code(), "source_too_large");
    }

    #[test]
    fn invalid_utf8_error_code() {
        let error = validate_source_bytes(&[0xFF]).unwrap_err();

        assert_eq!(error.code(), "invalid_utf8");
    }

    #[test]
    fn allocation_error_code() {
        let mut storage = Vec::<u8>::new();

        let error =
            LexerError::from(storage.try_reserve(usize::MAX).unwrap_err());

        assert_eq!(error.code(), "allocation_failed");
    }

    #[test]
    fn representation_error_code() {
        let error = LexerError::from(RepresentationError::IncompleteCoverage {
            covered_tokens: 0,
            token_count: 3,
        });

        assert_eq!(error.code(), "invalid_representation");
    }

    #[test]
    fn input_error_classification() {
        let size_error =
            validate_source_size(MAX_SOURCE_BYTES + 1).unwrap_err();

        let encoding_error = validate_source_bytes(&[0xFF]).unwrap_err();

        assert!(size_error.is_input_error());
        assert!(encoding_error.is_input_error());

        assert!(!size_error.is_resource_error());
        assert!(!encoding_error.is_representation_error());
    }

    #[test]
    fn resource_error_classification() {
        let mut storage = Vec::<u8>::new();

        let error =
            LexerError::from(storage.try_reserve(usize::MAX).unwrap_err());

        assert!(error.is_resource_error());
        assert!(!error.is_input_error());
        assert!(!error.is_representation_error());
    }

    #[test]
    fn representation_error_classification() {
        let error = LexerError::from(RepresentationError::IncompleteCoverage {
            covered_tokens: 0,
            token_count: 3,
        });

        assert!(error.is_representation_error());
        assert!(!error.is_input_error());
        assert!(!error.is_resource_error());
    }

    // ------------------------------------------------------------
    // Human-Readable Diagnostics
    // ------------------------------------------------------------

    #[test]
    fn oversized_source_display() {
        let error = validate_source_size(MAX_SOURCE_BYTES + 1).unwrap_err();

        assert_eq!(
            error.to_string(),
            "source contains 65537 bytes, \
             exceeding the maximum of 65536 bytes",
        );
    }

    #[test]
    fn invalid_utf8_display() {
        let error = validate_source_bytes(&[0x61, 0xFF]).unwrap_err();

        assert_eq!(
            error.to_string(),
            "invalid UTF-8 at byte 1, invalid sequence length: 1",
        );
    }

    #[test]
    fn incomplete_utf8_display() {
        let error = validate_source_bytes(&[0x61, 0xC3]).unwrap_err();

        assert_eq!(error.to_string(), "incomplete UTF-8 sequence at byte 1",);
    }

    #[test]
    fn allocation_error_display() {
        let mut storage = Vec::<u8>::new();

        let error =
            LexerError::from(storage.try_reserve(usize::MAX).unwrap_err());

        assert!(error.to_string().starts_with("lexical allocation failed:"));
    }

    #[test]
    fn representation_error_display() {
        let error = LexerError::from(RepresentationError::IncompleteCoverage {
            covered_tokens: 1,
            token_count: 3,
        });

        assert_eq!(
            error.to_string(),
            "invalid lexical representation: \
             line descriptors cover 1 of 3 tokens",
        );
    }

    #[test]
    fn diagnostics_do_not_expose_source_contents() {
        let mut source = b"confidential_source_value".to_vec();

        source.push(0xFF);

        let error = validate_source_bytes(&source).unwrap_err();

        assert!(!error.to_string().contains("confidential_source_value"));

        assert!(!format!("{error:?}").contains("confidential_source_value"));
    }

    // ------------------------------------------------------------
    // Standard Error Integration
    // ------------------------------------------------------------

    #[test]
    fn source_size_error_has_no_underlying_error() {
        let error = validate_source_size(MAX_SOURCE_BYTES + 1).unwrap_err();

        assert!(error.source().is_none());
    }

    #[test]
    fn utf8_error_preserves_underlying_error() {
        let error = validate_source_bytes(&[0xFF]).unwrap_err();

        let underlying = error.source().unwrap();

        assert!(underlying.is::<Utf8Error>());
    }

    #[test]
    fn allocation_error_preserves_underlying_error() {
        let mut storage = Vec::<u8>::new();

        let error =
            LexerError::from(storage.try_reserve(usize::MAX).unwrap_err());

        let underlying = error.source().unwrap();

        assert!(underlying.is::<TryReserveError>());
    }

    #[test]
    fn representation_error_preserves_underlying_error() {
        let error = LexerError::from(RepresentationError::IncompleteCoverage {
            covered_tokens: 0,
            token_count: 3,
        });

        let underlying = error.source().unwrap();

        assert!(underlying.is::<RepresentationError>());
    }

    #[test]
    fn error_is_send_and_sync() {
        fn assert_thread_safe<T: Send + Sync>() {}

        assert_thread_safe::<LexerError>();
    }

    #[test]
    fn result_alias_supports_error_propagation() {
        fn operation(length: usize) -> LexerResult<()> {
            validate_source_size(length)?;

            Ok(())
        }

        assert!(operation(1024).is_ok());

        assert!(matches!(
            operation(MAX_SOURCE_BYTES + 1),
            Err(LexerError::SourceTooLarge { .. })
        ));
    }
}
