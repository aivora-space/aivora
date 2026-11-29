//! Typed errors for canonical lexical feature extraction.
//!
//! This module establishes the operational error contract of the
//! handcrafted lexical representation pipeline.
//!
//! Errors originating in upstream lexical analysis are preserved
//! through composition rather than translated into independent
//! lexical error definitions.
//!
//! # Architectural Responsibilities
//!
//! This module defines:
//!
//! - Recoverable feature extraction failures.
//! - Stable machine-readable error identifiers.
//! - Error classification predicates.
//! - Numerical feature validation.
//! - Feature dimensionality validation.
//! - N-gram width validation.
//! - Upstream error conversion.
//! - Standard error-chain integration.
//!
//! # Error Propagation
//!
//! Failures originating in `aivora-lexer` retain their original
//! error representation and underlying diagnostic information.
//!
//! Recoverable allocation failures exposed by standard collection
//! reservation interfaces are preserved through
//! [`std::collections::TryReserveError`].
//!
//! The library does not guarantee recovery from every possible
//! process-level allocation failure.
//!
//! # Numerical Contract
//!
//! Canonical lexical features must be finite double-precision
//! floating-point values within the closed interval `[0, 1]`.
//!
//! Invalid numerical values must not be silently clamped, replaced,
//! or converted into synthetic feature representations.
//!
//! The numerical parity tolerance is a comparison tolerance.
//! It does not extend the valid numerical feature domain.
//!
//! # Valid Empty Representations
//!
//! Empty lexical representations are valid mathematical inputs.
//!
//! Empty token streams, empty frequency distributions, and source
//! fragments containing insufficient tokens for a positive-width
//! n-gram do not constitute feature extraction failures.
//!
//! Experimental cohort eligibility is handled independently by
//! the dataset-validation pipeline.
//!
//! # Privacy
//!
//! Error diagnostics do not intentionally retain or reproduce
//! original source-code fragments, token contents, or identifier
//! spellings.
//!
//! # Dependencies
//!
//! This module uses the Rust Standard Library, the canonical
//! lexical schema, and the upstream Aivora lexer error interface.

use core::fmt;
use std::collections::TryReserveError;
use std::error::Error;

use aivora_lexer::LexerError;

use crate::schema::{
    FEATURE_COUNT, FEATURE_MAX_VALUE, FEATURE_MIN_VALUE, LexicalFeature,
};

// -----------------------------------------------------------------------------
// Stable error identifiers
// -----------------------------------------------------------------------------

/// Stable identifier for an upstream lexical processing failure.
pub const LEXER_ERROR_CODE: &str = "lexer_error";

/// Stable identifier for a recoverable memory allocation failure.
pub const ALLOCATION_FAILED_CODE: &str = "allocation_failed";

/// Stable identifier for an invalid n-gram width.
pub const INVALID_NGRAM_WIDTH_CODE: &str = "invalid_ngram_width";

/// Stable identifier for an invalid numerical feature value.
pub const INVALID_FEATURE_VALUE_CODE: &str = "invalid_feature_value";

/// Stable identifier for an invalid numerical feature count.
pub const INVALID_FEATURE_COUNT_CODE: &str = "invalid_feature_count";

/// Stable identifier for a lexical frequency counter overflow.
pub const HISTOGRAM_COUNT_OVERFLOW_CODE: &str = "histogram_count_overflow";

// -----------------------------------------------------------------------------
// Canonical result type
// -----------------------------------------------------------------------------

/// Result type used throughout canonical lexical feature extraction.
///
/// Successful operations return their requested representation.
/// Recoverable failures return a typed [`LexicalError`].
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::error::{
///     LexicalResult,
///     validate_feature_count,
/// };
///
/// fn validate_dimensions(count: usize) -> LexicalResult<()> {
///     validate_feature_count(count)?;
///     Ok(())
/// }
///
/// assert!(validate_dimensions(11).is_ok());
/// assert!(validate_dimensions(10).is_err());
/// ```
pub type LexicalResult<T> = Result<T, LexicalError>;

// -----------------------------------------------------------------------------
// Error representation
// -----------------------------------------------------------------------------

/// Recoverable failure originating in lexical feature extraction.
///
/// This enumeration provides a unified error representation for
/// upstream lexical processing, resource reservation, n-gram
/// construction, and numerical feature validation.
///
/// # Stability
///
/// Machine-readable error identifiers are exposed through
/// [`LexicalError::code`].
///
/// Human-readable diagnostic messages are intended for debugging
/// and operational reporting. Their exact wording is not a
/// serialization or compatibility contract.
///
/// The enumeration is non-exhaustive to permit the introduction
/// of additional recoverable failure categories.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::error::LexicalError;
///
/// let error = LexicalError::InvalidFeatureCount {
///     actual: 10,
/// };
///
/// assert_eq!(error.code(), "invalid_feature_count");
/// assert!(error.is_validation_error());
/// assert!(!error.is_resource_error());
/// ```
#[derive(Debug)]
#[non_exhaustive]
pub enum LexicalError {
    /// Failure originating in canonical lexical analysis.
    ///
    /// Preserves the original upstream error representation.
    Lexer(LexerError),

    /// Recoverable failure during collection memory reservation.
    ///
    /// Does not represent every possible allocator failure.
    AllocationFailed(TryReserveError),

    /// Attempted construction of a zero-width n-gram.
    ///
    /// Positive widths exceeding the available token count
    /// produce empty sequences rather than errors.
    InvalidNgramWidth,

    /// Numerical feature value outside the canonical domain.
    ///
    /// Rejects non-finite values and values outside `[0, 1]`.
    InvalidFeatureValue {
        /// Canonical identity of the rejected feature.
        feature: LexicalFeature,

        /// Rejected double-precision numerical value.
        value: f64,
    },

    /// Numerical representation with incorrect dimensionality.
    InvalidFeatureCount {
        /// Number of supplied numerical feature values.
        actual: usize,
    },

    /// A lexical frequency counter exceeded its representable range.
    ///
    /// Canonical source-derived histograms cannot reach this limit
    /// under the supported source-size contract.
    ///
    /// Generic histogram construction rejects overflow rather
    /// than wrapping or saturating frequency counts.
    HistogramCountOverflow,
}

// -----------------------------------------------------------------------------
// Error metadata and classification
// -----------------------------------------------------------------------------

impl LexicalError {
    /// Returns the stable machine-readable error identifier.
    ///
    /// Upstream lexer failures use the lexical extraction wrapper
    /// identifier. The original lexer identifier remains accessible
    /// through [`LexicalError::lexer_error`].
    ///
    /// This operation requires no heap allocation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexical::error::LexicalError;
    ///
    /// let error = LexicalError::InvalidNgramWidth;
    ///
    /// assert_eq!(error.code(), "invalid_ngram_width");
    /// ```
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Lexer(_) => LEXER_ERROR_CODE,

            Self::AllocationFailed(_) => ALLOCATION_FAILED_CODE,

            Self::InvalidNgramWidth => INVALID_NGRAM_WIDTH_CODE,

            Self::InvalidFeatureValue { .. } => INVALID_FEATURE_VALUE_CODE,

            Self::InvalidFeatureCount { .. } => INVALID_FEATURE_COUNT_CODE,

            Self::HistogramCountOverflow => HISTOGRAM_COUNT_OVERFLOW_CODE,
        }
    }
    /// Returns whether the failure originated in the upstream
    /// lexical analysis library.
    ///
    /// This classification describes error provenance rather than
    /// the underlying operational cause.
    #[must_use]
    pub const fn is_lexer_error(&self) -> bool {
        matches!(self, Self::Lexer(_))
    }

    /// Returns whether the failure represents invalid source input.
    ///
    /// Source size and UTF-8 validation errors are classified
    /// through the original upstream lexer error.
    ///
    /// Invalid numerical feature values and feature dimensions
    /// are classified separately.
    #[must_use]
    pub const fn is_input_error(&self) -> bool {
        match self {
            Self::Lexer(error) => error.is_input_error(),

            _ => false,
        }
    }

    /// Returns whether the failure represents a recoverable
    /// resource reservation error.
    ///
    /// Upstream lexical allocation errors retain their resource
    /// classification after conversion.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexical::error::LexicalError;
    ///
    /// let error = LexicalError::InvalidNgramWidth;
    ///
    /// assert!(!error.is_resource_error());
    /// ```
    #[must_use]
    pub const fn is_resource_error(&self) -> bool {
        match self {
            Self::Lexer(error) => error.is_resource_error(),

            Self::AllocationFailed(_) => true,

            _ => false,
        }
    }

    /// Returns whether the failure concerns an invalid lexical
    /// representation or an unrepresentable histogram count.
    ///
    /// Upstream representation errors retain their original
    /// classification.
    #[must_use]
    pub const fn is_representation_error(&self) -> bool {
        match self {
            Self::Lexer(error) => error.is_representation_error(),

            Self::HistogramCountOverflow => true,

            _ => false,
        }
    }

    /// Returns whether the failure represents a local feature
    /// extraction validation error.
    ///
    /// Local validation errors include invalid n-gram widths,
    /// invalid numerical feature values, and incorrect numerical
    /// representation dimensionality.
    ///
    /// Upstream lexical errors retain their original
    /// classification and are not included in this category.
    #[must_use]
    pub const fn is_validation_error(&self) -> bool {
        matches!(
            self,
            Self::InvalidNgramWidth
                | Self::InvalidFeatureValue { .. }
                | Self::InvalidFeatureCount { .. }
        )
    }

    /// Returns whether the failure concerns n-gram configuration.
    #[must_use]
    pub const fn is_ngram_error(&self) -> bool {
        matches!(self, Self::InvalidNgramWidth)
    }

    /// Returns whether the failure concerns numerical feature
    /// representation validation.
    ///
    /// This category includes invalid numerical values and
    /// incorrect feature dimensionality.
    #[must_use]
    pub const fn is_feature_error(&self) -> bool {
        matches!(
            self,
            Self::InvalidFeatureValue { .. } | Self::InvalidFeatureCount { .. }
        )
    }

    /// Returns the original upstream lexer error, if present.
    ///
    /// The returned reference provides access to upstream error
    /// metadata without transferring ownership or constructing
    /// an additional error representation.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexer::{
    ///     LexerError,
    ///     MAX_SOURCE_BYTES,
    /// };
    /// use aivora_lexical::error::LexicalError;
    ///
    /// let upstream = LexerError::SourceTooLarge {
    ///     actual_bytes: MAX_SOURCE_BYTES + 1,
    ///     max_bytes: MAX_SOURCE_BYTES,
    /// };
    ///
    /// let error = LexicalError::from(upstream);
    ///
    /// assert!(error.is_lexer_error());
    /// assert_eq!(
    ///     error.lexer_error().map(LexerError::code),
    ///     Some("source_too_large")
    /// );
    /// ```
    #[must_use]
    pub const fn lexer_error(&self) -> Option<&LexerError> {
        match self {
            Self::Lexer(error) => Some(error),

            _ => None,
        }
    }

    /// Returns the original directly wrapped allocation error.
    ///
    /// Allocation failures originating in the upstream lexer
    /// remain accessible through the corresponding lexer error
    /// and its standard error chain.
    #[must_use]
    pub const fn allocation_error(&self) -> Option<&TryReserveError> {
        match self {
            Self::AllocationFailed(error) => Some(error),

            _ => None,
        }
    }

    /// Returns the identity of the rejected numerical feature.
    ///
    /// Returns `None` for failures unrelated to a specific
    /// numerical feature value.
    #[must_use]
    pub const fn feature(&self) -> Option<LexicalFeature> {
        match self {
            Self::InvalidFeatureValue { feature, .. } => Some(*feature),

            _ => None,
        }
    }

    /// Returns the rejected numerical feature value.
    ///
    /// The original value is preserved, including NaN and
    /// positive or negative infinity.
    #[must_use]
    pub const fn feature_value(&self) -> Option<f64> {
        match self {
            Self::InvalidFeatureValue { value, .. } => Some(*value),

            _ => None,
        }
    }

    /// Returns the actual numerical feature count for a
    /// dimensionality validation failure.
    #[must_use]
    pub const fn actual_feature_count(&self) -> Option<usize> {
        match self {
            Self::InvalidFeatureCount { actual } => Some(*actual),

            _ => None,
        }
    }

    /// Returns the expected canonical feature count for a
    /// dimensionality validation failure.
    #[must_use]
    pub const fn expected_feature_count(&self) -> Option<usize> {
        match self {
            Self::InvalidFeatureCount { .. } => Some(FEATURE_COUNT),

            _ => None,
        }
    }
}

// -----------------------------------------------------------------------------
// Human-readable diagnostics
// -----------------------------------------------------------------------------

impl fmt::Display for LexicalError {
    /// Formats the failure as a human-readable diagnostic.
    ///
    /// Diagnostics preserve relevant error metadata without
    /// intentionally including source-code contents.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Lexer(error) => {
                write!(formatter, "lexical analysis failed: {error}")
            }

            Self::AllocationFailed(error) => {
                write!(
                    formatter,
                    "feature extraction allocation failed: {error}"
                )
            }

            Self::InvalidNgramWidth => {
                formatter.write_str("n-gram width must be greater than zero")
            }

            Self::InvalidFeatureValue { feature, value } => {
                write!(
                    formatter,
                    "invalid feature {} ({}): value {value} \
                     must be finite and within [{}, {}]",
                    feature.id(),
                    feature.name(),
                    FEATURE_MIN_VALUE,
                    FEATURE_MAX_VALUE
                )
            }

            Self::InvalidFeatureCount { actual } => {
                write!(
                    formatter,
                    "invalid lexical feature count: \
                     expected {FEATURE_COUNT}, received {actual}"
                )
            }

            Self::HistogramCountOverflow => formatter
                .write_str("lexical histogram frequency counter overflow"),
        }
    }
}
// -----------------------------------------------------------------------------
// Standard error-chain integration
// -----------------------------------------------------------------------------

impl Error for LexicalError {
    /// Returns the underlying error when one is available.
    ///
    /// Wrapped lexical and allocation failures preserve their
    /// original standard error chains.
    ///
    /// Local validation errors have no underlying error.
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Lexer(error) => Some(error),

            Self::AllocationFailed(error) => Some(error),

            _ => None,
        }
    }
}

// -----------------------------------------------------------------------------
// Upstream error conversion
// -----------------------------------------------------------------------------

impl From<LexerError> for LexicalError {
    /// Converts an upstream lexical processing error without
    /// discarding its original representation.
    ///
    /// This conversion enables propagation through Rust's
    /// question-mark operator.
    fn from(error: LexerError) -> Self {
        Self::Lexer(error)
    }
}

impl From<TryReserveError> for LexicalError {
    /// Converts a recoverable standard collection reservation
    /// failure without discarding its original representation.
    fn from(error: TryReserveError) -> Self {
        Self::AllocationFailed(error)
    }
}

// -----------------------------------------------------------------------------
// Canonical validation functions
// -----------------------------------------------------------------------------

/// Validates a requested n-gram width.
///
/// Every positive width is valid at the configuration level.
///
/// This function does not compare the requested width with the
/// available token count. Insufficient tokens produce an empty
/// n-gram sequence rather than an error.
///
/// # Errors
///
/// Returns [`LexicalError::InvalidNgramWidth`] when `width`
/// equals zero.
///
/// # Complexity
///
/// Time complexity: `O(1)`.
///
/// Auxiliary space complexity: `O(1)`.
///
/// No heap allocation is performed.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::error::{
///     LexicalError,
///     validate_ngram_width,
/// };
///
/// assert!(validate_ngram_width(1).is_ok());
/// assert!(validate_ngram_width(2).is_ok());
/// assert!(validate_ngram_width(3).is_ok());
///
/// assert!(matches!(
///     validate_ngram_width(0),
///     Err(LexicalError::InvalidNgramWidth)
/// ));
/// ```
pub const fn validate_ngram_width(width: usize) -> LexicalResult<()> {
    if width == 0 {
        return Err(LexicalError::InvalidNgramWidth);
    }

    Ok(())
}

/// Validates the dimensionality of a lexical feature representation.
///
/// The canonical representation contains exactly
/// [`FEATURE_COUNT`] double-precision numerical values.
///
/// This function validates dimensionality only. It does not
/// validate the numerical contents of a representation.
///
/// # Errors
///
/// Returns [`LexicalError::InvalidFeatureCount`] when the
/// supplied count differs from [`FEATURE_COUNT`].
///
/// # Complexity
///
/// Time complexity: `O(1)`.
///
/// Auxiliary space complexity: `O(1)`.
///
/// No heap allocation is performed.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::error::{
///     LexicalError,
///     validate_feature_count,
/// };
///
/// assert!(validate_feature_count(11).is_ok());
///
/// assert!(matches!(
///     validate_feature_count(12),
///     Err(LexicalError::InvalidFeatureCount {
///         actual: 12,
///     })
/// ));
/// ```
pub const fn validate_feature_count(actual: usize) -> LexicalResult<()> {
    if actual != FEATURE_COUNT {
        return Err(LexicalError::InvalidFeatureCount { actual });
    }

    Ok(())
}

/// Validates an individual canonical numerical feature value.
///
/// A valid value must be finite and belong to the closed
/// interval `[0, 1]`.
///
/// Negative zero is numerically equal to positive zero and is
/// accepted by this validation contract.
///
/// This function does not transform, normalize, clamp, round,
/// or otherwise modify the supplied numerical value.
///
/// # Errors
///
/// Returns [`LexicalError::InvalidFeatureValue`] when `value`
/// is non-finite or outside the canonical feature interval.
///
/// # Complexity
///
/// Time complexity: `O(1)`.
///
/// Auxiliary space complexity: `O(1)`.
///
/// No heap allocation is performed.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::LexicalFeature;
/// use aivora_lexical::error::validate_feature_value;
///
/// let feature = LexicalFeature::TokenCosine;
///
/// assert!(validate_feature_value(feature, 0.0).is_ok());
/// assert!(validate_feature_value(feature, 0.5).is_ok());
/// assert!(validate_feature_value(feature, 1.0).is_ok());
///
/// assert!(validate_feature_value(feature, f64::NAN).is_err());
/// assert!(validate_feature_value(feature, 1.5).is_err());
/// ```
pub fn validate_feature_value(
    feature: LexicalFeature,
    value: f64,
) -> LexicalResult<()> {
    if !value.is_finite()
        || !(FEATURE_MIN_VALUE..=FEATURE_MAX_VALUE).contains(&value)
    {
        return Err(LexicalError::InvalidFeatureValue { feature, value });
    }

    Ok(())
}

/// Validates a complete numerical lexical feature representation.
///
/// Dimensionality is validated before numerical values.
///
/// Each supplied value is then validated against its canonical
/// feature identity in experimental order.
///
/// Validation terminates at the first detected failure.
///
/// The original representation is borrowed and remains
/// unmodified.
///
/// # Errors
///
/// Returns [`LexicalError::InvalidFeatureCount`] when the input
/// does not contain exactly [`FEATURE_COUNT`] values.
///
/// Returns [`LexicalError::InvalidFeatureValue`] for the first
/// non-finite or out-of-range numerical feature.
///
/// # Complexity
///
/// Time complexity: `O(F)`, where `F` is the canonical feature
/// count.
///
/// Auxiliary space complexity: `O(1)`.
///
/// Since the canonical feature count is fixed, validation work
/// is bounded independently of the source-code fragment size.
///
/// No heap allocation is performed.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::{
///     FEATURE_COUNT,
///     LexicalFeature,
/// };
/// use aivora_lexical::error::{
///     LexicalError,
///     validate_feature_values,
/// };
///
/// let mut values = [0.0; FEATURE_COUNT];
///
/// assert!(validate_feature_values(&values).is_ok());
///
/// values[LexicalFeature::RawBigramCosine.index()] =
///     f64::INFINITY;
///
/// assert!(matches!(
///     validate_feature_values(&values),
///     Err(LexicalError::InvalidFeatureValue {
///         feature: LexicalFeature::RawBigramCosine,
///         ..
///     })
/// ));
/// ```
pub fn validate_feature_values(values: &[f64]) -> LexicalResult<()> {
    validate_feature_count(values.len())?;

    for (feature, &value) in LexicalFeature::iter().zip(values.iter()) {
        validate_feature_value(feature, value)?;
    }

    Ok(())
}

// -----------------------------------------------------------------------------
// Unit tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use aivora_lexer::{
        MAX_SOURCE_BYTES, RepresentationError, validate_source_bytes,
        validate_source_size,
    };

    // -------------------------------------------------------------------------
    // Independent test fixtures
    // -------------------------------------------------------------------------

    fn source_size_error() -> LexerError {
        validate_source_size(MAX_SOURCE_BYTES + 1)
            .expect_err("oversized source must be rejected")
    }

    fn invalid_utf8_error() -> LexerError {
        validate_source_bytes(&[0xFF])
            .expect_err("invalid UTF-8 must be rejected")
    }

    fn reservation_error() -> TryReserveError {
        let mut buffer = Vec::<u8>::new();

        buffer
            .try_reserve(usize::MAX)
            .expect_err("impossible capacity must be rejected")
    }

    fn invalid_representation_error() -> LexerError {
        LexerError::from(RepresentationError::IncompleteCoverage {
            covered_tokens: 1,
            token_count: 2,
        })
    }

    fn invalid_feature_error() -> LexicalError {
        LexicalError::InvalidFeatureValue {
            feature: LexicalFeature::RawBigramCosine,
            value: 1.5,
        }
    }

    // -------------------------------------------------------------------------
    // Stable error identifiers
    // -------------------------------------------------------------------------

    #[test]
    fn canonical_lexer_error_code() {
        assert_eq!(LEXER_ERROR_CODE, "lexer_error");

        let error = LexicalError::from(source_size_error());

        assert_eq!(error.code(), LEXER_ERROR_CODE);
    }

    #[test]
    fn canonical_allocation_error_code() {
        assert_eq!(ALLOCATION_FAILED_CODE, "allocation_failed");

        let error = LexicalError::from(reservation_error());

        assert_eq!(error.code(), ALLOCATION_FAILED_CODE);
    }

    #[test]
    fn canonical_ngram_error_code() {
        assert_eq!(INVALID_NGRAM_WIDTH_CODE, "invalid_ngram_width");

        assert_eq!(
            LexicalError::InvalidNgramWidth.code(),
            INVALID_NGRAM_WIDTH_CODE
        );
    }

    #[test]
    fn canonical_feature_value_error_code() {
        assert_eq!(INVALID_FEATURE_VALUE_CODE, "invalid_feature_value");

        assert_eq!(invalid_feature_error().code(), INVALID_FEATURE_VALUE_CODE);
    }

    #[test]
    fn canonical_feature_count_error_code() {
        assert_eq!(INVALID_FEATURE_COUNT_CODE, "invalid_feature_count");

        let error = LexicalError::InvalidFeatureCount { actual: 10 };

        assert_eq!(error.code(), INVALID_FEATURE_COUNT_CODE);
    }

    #[test]
    fn error_identifiers_are_unique() {
        let codes = [
            LEXER_ERROR_CODE,
            ALLOCATION_FAILED_CODE,
            INVALID_NGRAM_WIDTH_CODE,
            INVALID_FEATURE_VALUE_CODE,
            INVALID_FEATURE_COUNT_CODE,
        ];

        for (index, code) in codes.iter().enumerate() {
            assert!(!codes[..index].contains(code));
        }
    }

    #[test]
    fn error_identifiers_use_canonical_format() {
        let codes = [
            LEXER_ERROR_CODE,
            ALLOCATION_FAILED_CODE,
            INVALID_NGRAM_WIDTH_CODE,
            INVALID_FEATURE_VALUE_CODE,
            INVALID_FEATURE_COUNT_CODE,
        ];

        for code in codes {
            assert!(!code.is_empty());

            assert!(!code.starts_with('_'));
            assert!(!code.ends_with('_'));

            assert!(
                code.bytes()
                    .all(|byte| { byte.is_ascii_lowercase() || byte == b'_' })
            );
        }
    }

    // -------------------------------------------------------------------------
    // Upstream lexical error conversion
    // -------------------------------------------------------------------------

    #[test]
    fn source_size_error_conversion() {
        let error = LexicalError::from(source_size_error());

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::SourceTooLarge { .. })
        ));
    }

    #[test]
    fn source_size_metadata_is_preserved() {
        let error = LexicalError::from(source_size_error());

        match error.lexer_error() {
            Some(LexerError::SourceTooLarge {
                actual_bytes,
                max_bytes,
            }) => {
                assert_eq!(*actual_bytes, MAX_SOURCE_BYTES + 1);

                assert_eq!(*max_bytes, MAX_SOURCE_BYTES);
            }

            other => {
                panic!("unexpected upstream error: {other:?}");
            }
        }
    }

    #[test]
    fn invalid_utf8_error_conversion() {
        let error = LexicalError::from(invalid_utf8_error());

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::InvalidUtf8(_))
        ));
    }

    #[test]
    fn upstream_error_code_is_preserved() {
        let upstream = invalid_utf8_error();

        let expected = upstream.code();

        let error = LexicalError::from(upstream);

        assert_eq!(error.lexer_error().map(LexerError::code), Some(expected));
    }

    #[test]
    fn upstream_representation_error_is_preserved() {
        let upstream = invalid_representation_error();

        let error = LexicalError::from(upstream);

        assert!(matches!(
            error.lexer_error(),
            Some(LexerError::InvalidRepresentation(_))
        ));
    }

    #[test]
    fn upstream_allocation_error_is_preserved() {
        let upstream = LexerError::from(reservation_error());

        let error = LexicalError::from(upstream);

        assert!(matches!(
            error.lexer_error(),
            Some(LexerError::AllocationFailed(_))
        ));
    }

    #[test]
    fn upstream_error_access_is_borrowed() {
        let error = LexicalError::from(source_size_error());

        let first = error.lexer_error().expect("upstream error must exist");

        let second = error.lexer_error().expect("upstream error must exist");

        assert!(core::ptr::eq(first, second));
    }

    #[test]
    fn local_errors_do_not_expose_lexer_errors() {
        let errors = [
            LexicalError::InvalidNgramWidth,
            invalid_feature_error(),
            LexicalError::InvalidFeatureCount { actual: 0 },
            LexicalError::from(reservation_error()),
        ];

        for error in errors {
            assert!(error.lexer_error().is_none());
        }
    }

    // -------------------------------------------------------------------------
    // Allocation error conversion
    // -------------------------------------------------------------------------

    #[test]
    fn direct_allocation_error_conversion() {
        let error = LexicalError::from(reservation_error());

        assert!(matches!(error, LexicalError::AllocationFailed(_)));
    }

    #[test]
    fn direct_allocation_error_is_accessible() {
        let error = LexicalError::from(reservation_error());

        assert!(error.allocation_error().is_some());
    }

    #[test]
    fn allocation_error_access_is_borrowed() {
        let error = LexicalError::from(reservation_error());

        let first = error
            .allocation_error()
            .expect("allocation error must exist");

        let second = error
            .allocation_error()
            .expect("allocation error must exist");

        assert!(core::ptr::eq(first, second));
    }

    #[test]
    fn nonallocation_errors_have_no_direct_allocation() {
        let errors = [
            LexicalError::InvalidNgramWidth,
            invalid_feature_error(),
            LexicalError::InvalidFeatureCount { actual: 0 },
            LexicalError::from(source_size_error()),
        ];

        for error in errors {
            assert!(error.allocation_error().is_none());
        }
    }

    #[test]
    fn upstream_allocation_has_no_direct_allocation() {
        let upstream = LexerError::from(reservation_error());

        let error = LexicalError::from(upstream);

        assert!(error.is_resource_error());
        assert!(error.allocation_error().is_none());
    }

    // -------------------------------------------------------------------------
    // Error classification
    // -------------------------------------------------------------------------

    #[test]
    fn source_size_failure_is_an_input_error() {
        let error = LexicalError::from(source_size_error());

        assert!(error.is_lexer_error());
        assert!(error.is_input_error());

        assert!(!error.is_resource_error());
        assert!(!error.is_validation_error());
        assert!(!error.is_representation_error());
    }

    #[test]
    fn invalid_utf8_failure_is_an_input_error() {
        let error = LexicalError::from(invalid_utf8_error());

        assert!(error.is_lexer_error());
        assert!(error.is_input_error());

        assert!(!error.is_resource_error());
        assert!(!error.is_validation_error());
        assert!(!error.is_representation_error());
    }

    #[test]
    fn upstream_allocation_is_a_resource_error() {
        let upstream = LexerError::from(reservation_error());

        let error = LexicalError::from(upstream);

        assert!(error.is_lexer_error());
        assert!(error.is_resource_error());

        assert!(!error.is_input_error());
        assert!(!error.is_validation_error());
        assert!(!error.is_representation_error());
    }

    #[test]
    fn direct_allocation_is_a_resource_error() {
        let error = LexicalError::from(reservation_error());

        assert!(error.is_resource_error());

        assert!(!error.is_lexer_error());
        assert!(!error.is_input_error());
        assert!(!error.is_validation_error());
        assert!(!error.is_representation_error());
    }

    #[test]
    fn upstream_representation_error_classification() {
        let upstream = invalid_representation_error();

        let error = LexicalError::from(upstream);

        assert!(error.is_lexer_error());
        assert!(error.is_representation_error());

        assert!(!error.is_input_error());
        assert!(!error.is_resource_error());
        assert!(!error.is_validation_error());
    }

    #[test]
    fn invalid_ngram_error_classification() {
        let error = LexicalError::InvalidNgramWidth;

        assert!(error.is_validation_error());
        assert!(error.is_ngram_error());

        assert!(!error.is_lexer_error());
        assert!(!error.is_input_error());
        assert!(!error.is_resource_error());
        assert!(!error.is_feature_error());
        assert!(!error.is_representation_error());
    }

    #[test]
    fn invalid_feature_value_classification() {
        let error = invalid_feature_error();

        assert!(error.is_validation_error());
        assert!(error.is_feature_error());

        assert!(!error.is_lexer_error());
        assert!(!error.is_input_error());
        assert!(!error.is_resource_error());
        assert!(!error.is_ngram_error());
        assert!(!error.is_representation_error());
    }

    #[test]
    fn invalid_feature_count_classification() {
        let error = LexicalError::InvalidFeatureCount { actual: 0 };

        assert!(error.is_validation_error());
        assert!(error.is_feature_error());

        assert!(!error.is_lexer_error());
        assert!(!error.is_input_error());
        assert!(!error.is_resource_error());
        assert!(!error.is_ngram_error());
        assert!(!error.is_representation_error());
    }

    #[test]
    fn operational_error_categories_are_exclusive() {
        let errors = [
            LexicalError::from(source_size_error()),
            LexicalError::from(invalid_utf8_error()),
            LexicalError::from(invalid_representation_error()),
            LexicalError::from(LexerError::from(reservation_error())),
            LexicalError::from(reservation_error()),
            LexicalError::InvalidNgramWidth,
            invalid_feature_error(),
            LexicalError::InvalidFeatureCount { actual: 0 },
        ];

        for error in errors {
            let classifications = [
                error.is_input_error(),
                error.is_resource_error(),
                error.is_representation_error(),
                error.is_validation_error(),
            ];

            let count = classifications
                .into_iter()
                .filter(|&classified| classified)
                .count();

            assert_eq!(count, 1, "unexpected classification: {error:?}");
        }
    }

    // -------------------------------------------------------------------------
    // Numerical feature error metadata
    // -------------------------------------------------------------------------

    #[test]
    fn rejected_feature_identity_is_preserved() {
        let error = invalid_feature_error();

        assert_eq!(error.feature(), Some(LexicalFeature::RawBigramCosine));
    }

    #[test]
    fn rejected_feature_value_is_preserved() {
        let error = invalid_feature_error();

        assert_eq!(error.feature_value(), Some(1.5));
    }

    #[test]
    fn rejected_nan_value_is_preserved() {
        let error = LexicalError::InvalidFeatureValue {
            feature: LexicalFeature::TokenCosine,
            value: f64::NAN,
        };

        let value = error
            .feature_value()
            .expect("rejected feature value must exist");

        assert!(value.is_nan());
    }

    #[test]
    fn rejected_infinity_value_is_preserved() {
        let error = LexicalError::InvalidFeatureValue {
            feature: LexicalFeature::TokenCosine,
            value: f64::INFINITY,
        };

        assert_eq!(error.feature_value(), Some(f64::INFINITY));
    }

    #[test]
    fn dimensionality_error_preserves_actual_count() {
        let error = LexicalError::InvalidFeatureCount { actual: 12 };

        assert_eq!(error.actual_feature_count(), Some(12));
    }

    #[test]
    fn dimensionality_error_exposes_expected_count() {
        let error = LexicalError::InvalidFeatureCount { actual: 12 };

        assert_eq!(error.expected_feature_count(), Some(FEATURE_COUNT));
    }

    #[test]
    fn unrelated_errors_have_no_feature_value_metadata() {
        let errors = [
            LexicalError::InvalidNgramWidth,
            LexicalError::InvalidFeatureCount { actual: 0 },
            LexicalError::from(source_size_error()),
            LexicalError::from(reservation_error()),
        ];

        for error in errors {
            assert!(error.feature().is_none());
            assert!(error.feature_value().is_none());
        }
    }

    #[test]
    fn unrelated_errors_have_no_dimension_metadata() {
        let errors = [
            LexicalError::InvalidNgramWidth,
            invalid_feature_error(),
            LexicalError::from(source_size_error()),
            LexicalError::from(reservation_error()),
        ];

        for error in errors {
            assert!(error.actual_feature_count().is_none());

            assert!(error.expected_feature_count().is_none());
        }
    }

    // -------------------------------------------------------------------------
    // N-gram width validation
    // -------------------------------------------------------------------------

    #[test]
    fn zero_ngram_width_is_rejected() {
        assert!(matches!(
            validate_ngram_width(0),
            Err(LexicalError::InvalidNgramWidth)
        ));
    }

    #[test]
    fn unigram_width_is_valid() {
        assert!(validate_ngram_width(1).is_ok());
    }

    #[test]
    fn bigram_width_is_valid() {
        assert!(validate_ngram_width(2).is_ok());
    }

    #[test]
    fn trigram_width_is_valid() {
        assert!(validate_ngram_width(3).is_ok());
    }

    #[test]
    fn maximum_ngram_width_is_valid() {
        assert!(validate_ngram_width(usize::MAX).is_ok());
    }

    #[test]
    fn exhaustive_small_ngram_width_domain() {
        for width in 0..=usize::from(u8::MAX) {
            assert_eq!(validate_ngram_width(width).is_ok(), width != 0);
        }
    }

    #[test]
    fn ngram_width_validation_supports_const_access() {
        const VALID: LexicalResult<()> = validate_ngram_width(3);

        const INVALID: LexicalResult<()> = validate_ngram_width(0);

        assert!(VALID.is_ok());

        assert!(matches!(INVALID, Err(LexicalError::InvalidNgramWidth)));
    }

    // -------------------------------------------------------------------------
    // Feature dimensionality validation
    // -------------------------------------------------------------------------

    #[test]
    fn canonical_feature_count_is_valid() {
        assert!(validate_feature_count(FEATURE_COUNT).is_ok());
    }

    #[test]
    fn zero_feature_count_is_rejected() {
        assert!(matches!(
            validate_feature_count(0),
            Err(LexicalError::InvalidFeatureCount { actual: 0 })
        ));
    }

    #[test]
    fn insufficient_feature_count_is_rejected() {
        assert!(matches!(
            validate_feature_count(10),
            Err(LexicalError::InvalidFeatureCount { actual: 10 })
        ));
    }

    #[test]
    fn excessive_feature_count_is_rejected() {
        assert!(matches!(
            validate_feature_count(12),
            Err(LexicalError::InvalidFeatureCount { actual: 12 })
        ));
    }

    #[test]
    fn maximum_feature_count_is_rejected() {
        let error = validate_feature_count(usize::MAX)
            .expect_err("incorrect count must be rejected");

        assert_eq!(error.actual_feature_count(), Some(usize::MAX));
    }

    #[test]
    fn exhaustive_small_feature_count_domain() {
        for count in 0..=usize::from(u8::MAX) {
            assert_eq!(
                validate_feature_count(count).is_ok(),
                count == FEATURE_COUNT
            );
        }
    }

    #[test]
    fn feature_count_validation_supports_const_access() {
        const VALID: LexicalResult<()> = validate_feature_count(FEATURE_COUNT);

        const INVALID: LexicalResult<()> = validate_feature_count(0);

        assert!(VALID.is_ok());

        assert!(matches!(
            INVALID,
            Err(LexicalError::InvalidFeatureCount { actual: 0 })
        ));
    }

    // -------------------------------------------------------------------------
    // Individual numerical feature validation
    // -------------------------------------------------------------------------

    #[test]
    fn lower_feature_boundary_is_valid() {
        for feature in LexicalFeature::iter() {
            assert!(validate_feature_value(feature, 0.0).is_ok());
        }
    }

    #[test]
    fn upper_feature_boundary_is_valid() {
        for feature in LexicalFeature::iter() {
            assert!(validate_feature_value(feature, 1.0).is_ok());
        }
    }

    #[test]
    fn midpoint_feature_value_is_valid() {
        for feature in LexicalFeature::iter() {
            assert!(validate_feature_value(feature, 0.5).is_ok());
        }
    }

    #[test]
    fn negative_zero_is_valid() {
        for feature in LexicalFeature::iter() {
            assert!(validate_feature_value(feature, -0.0).is_ok());
        }
    }

    #[test]
    fn positive_subnormal_feature_value_is_valid() {
        let value = f64::from_bits(1);

        assert!(value.is_subnormal());

        assert!(
            validate_feature_value(LexicalFeature::TokenCosine, value,).is_ok()
        );
    }

    #[test]
    fn negative_subnormal_feature_value_is_rejected() {
        let value = -f64::from_bits(1);

        assert!(value.is_subnormal());

        assert!(
            validate_feature_value(LexicalFeature::TokenCosine, value,)
                .is_err()
        );
    }

    #[test]
    fn negative_feature_value_is_rejected() {
        let error = validate_feature_value(LexicalFeature::TokenCosine, -0.5)
            .expect_err("negative feature must be rejected");

        assert_eq!(error.feature(), Some(LexicalFeature::TokenCosine));

        assert_eq!(error.feature_value(), Some(-0.5));
    }

    #[test]
    fn feature_value_above_one_is_rejected() {
        let error = validate_feature_value(LexicalFeature::ByteDifference, 1.5)
            .expect_err("out-of-range feature must be rejected");

        assert_eq!(error.feature(), Some(LexicalFeature::ByteDifference));

        assert_eq!(error.feature_value(), Some(1.5));
    }

    #[test]
    fn value_immediately_above_one_is_rejected() {
        let value = 1.0 + f64::EPSILON;

        assert!(
            validate_feature_value(LexicalFeature::TokenCosine, value,)
                .is_err()
        );
    }

    #[test]
    fn value_immediately_below_one_is_valid() {
        let value = f64::from_bits(1.0_f64.to_bits() - 1);

        assert!(value < 1.0);

        assert!(
            validate_feature_value(LexicalFeature::TokenCosine, value,).is_ok()
        );
    }

    #[test]
    fn nan_feature_value_is_rejected() {
        let error =
            validate_feature_value(LexicalFeature::TokenCosine, f64::NAN)
                .expect_err("NaN must be rejected");

        assert!(
            error
                .feature_value()
                .expect("rejected value must exist")
                .is_nan()
        );
    }

    #[test]
    fn positive_infinity_is_rejected() {
        let error =
            validate_feature_value(LexicalFeature::TokenCosine, f64::INFINITY)
                .expect_err("positive infinity must be rejected");

        assert_eq!(error.feature_value(), Some(f64::INFINITY));
    }

    #[test]
    fn negative_infinity_is_rejected() {
        let error = validate_feature_value(
            LexicalFeature::TokenCosine,
            f64::NEG_INFINITY,
        )
        .expect_err("negative infinity must be rejected");

        assert_eq!(error.feature_value(), Some(f64::NEG_INFINITY));
    }

    #[test]
    fn maximum_finite_value_is_rejected() {
        assert!(
            validate_feature_value(LexicalFeature::TokenCosine, f64::MAX,)
                .is_err()
        );
    }

    #[test]
    fn minimum_finite_value_is_rejected() {
        assert!(
            validate_feature_value(LexicalFeature::TokenCosine, f64::MIN,)
                .is_err()
        );
    }

    #[test]
    fn parity_tolerance_does_not_extend_feature_domain() {
        use crate::schema::FEATURE_PARITY_TOLERANCE;

        let feature = LexicalFeature::TokenCosine;

        assert!(
            validate_feature_value(feature, -FEATURE_PARITY_TOLERANCE,)
                .is_err()
        );

        assert!(
            validate_feature_value(feature, 1.0 + FEATURE_PARITY_TOLERANCE,)
                .is_err()
        );
    }

    #[test]
    fn numerical_orientation_does_not_change_valid_domain() {
        for feature in LexicalFeature::iter() {
            for value in [0.0, 0.25, 0.5, 0.75, 1.0] {
                assert!(validate_feature_value(feature, value,).is_ok());
            }
        }
    }

    #[test]
    fn exhaustive_fractional_feature_domain() {
        for feature in LexicalFeature::iter() {
            for numerator in 0..=255 {
                let value = f64::from(numerator) / 255.0;

                assert!(validate_feature_value(feature, value,).is_ok());
            }
        }
    }

    // -------------------------------------------------------------------------
    // Complete numerical representation validation
    // -------------------------------------------------------------------------

    #[test]
    fn all_zero_feature_vector_is_valid() {
        let values = [0.0; FEATURE_COUNT];

        assert!(validate_feature_values(&values).is_ok());
    }

    #[test]
    fn all_one_feature_vector_is_valid() {
        let values = [1.0; FEATURE_COUNT];

        assert!(validate_feature_values(&values).is_ok());
    }

    #[test]
    fn mixed_feature_vector_is_valid() {
        let values = [1.0, 0.75, 0.5, 0.25, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6];

        assert!(validate_feature_values(&values).is_ok());
    }

    #[test]
    fn analytical_reference_vector_is_valid() {
        let values = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];

        assert!(validate_feature_values(&values).is_ok());
    }

    #[test]
    fn empty_numeric_vector_is_rejected() {
        assert!(matches!(
            validate_feature_values(&[]),
            Err(LexicalError::InvalidFeatureCount { actual: 0 })
        ));
    }

    #[test]
    fn short_numeric_vector_is_rejected() {
        let values = [0.0; FEATURE_COUNT - 1];

        let error = validate_feature_values(&values)
            .expect_err("short vector must be rejected");

        assert_eq!(error.actual_feature_count(), Some(FEATURE_COUNT - 1));
    }

    #[test]
    fn long_numeric_vector_is_rejected() {
        let values = [0.0; FEATURE_COUNT + 1];

        let error = validate_feature_values(&values)
            .expect_err("long vector must be rejected");

        assert_eq!(error.actual_feature_count(), Some(FEATURE_COUNT + 1));
    }

    #[test]
    fn dimensionality_validation_precedes_value_validation() {
        let values = [f64::NAN; FEATURE_COUNT - 1];

        let error = validate_feature_values(&values)
            .expect_err("incorrect dimension must be rejected");

        assert!(matches!(error, LexicalError::InvalidFeatureCount { .. }));
    }

    #[test]
    fn invalid_value_at_every_feature_position_is_detected() {
        for feature in LexicalFeature::iter() {
            let mut values = [0.0; FEATURE_COUNT];

            values[feature.index()] = 2.0;

            let error = validate_feature_values(&values)
                .expect_err("invalid value must be rejected");

            assert_eq!(error.feature(), Some(feature));

            assert_eq!(error.feature_value(), Some(2.0));
        }
    }

    #[test]
    fn nan_at_every_feature_position_is_detected() {
        for feature in LexicalFeature::iter() {
            let mut values = [0.0; FEATURE_COUNT];

            values[feature.index()] = f64::NAN;

            let error = validate_feature_values(&values)
                .expect_err("NaN must be rejected");

            assert_eq!(error.feature(), Some(feature));

            assert!(
                error
                    .feature_value()
                    .expect("rejected value must exist")
                    .is_nan()
            );
        }
    }

    #[test]
    fn first_invalid_feature_is_reported() {
        let mut values = [0.0; FEATURE_COUNT];

        values[LexicalFeature::BigramCosine.index()] = -1.0;

        values[LexicalFeature::ByteDifference.index()] = f64::NAN;

        let error = validate_feature_values(&values)
            .expect_err("invalid vector must be rejected");

        assert_eq!(error.feature(), Some(LexicalFeature::BigramCosine));

        assert_eq!(error.feature_value(), Some(-1.0));
    }

    #[test]
    fn valid_feature_vector_remains_unmodified() {
        let values = [0.0, -0.0, 1.0, 0.5, 0.25, 0.75, 0.1, 0.2, 0.3, 0.4, 0.5];

        let original_bits = values.map(f64::to_bits);

        assert!(validate_feature_values(&values).is_ok());

        assert_eq!(values.map(f64::to_bits), original_bits);
    }

    #[test]
    fn invalid_feature_vector_remains_unmodified() {
        let mut values = [0.0; FEATURE_COUNT];

        values[0] = -0.0;
        values[1] = f64::NAN;
        values[2] = f64::INFINITY;

        let original_bits = values.map(f64::to_bits);

        assert!(validate_feature_values(&values).is_err());

        assert_eq!(values.map(f64::to_bits), original_bits);
    }

    // -------------------------------------------------------------------------
    // Human-readable diagnostics
    // -------------------------------------------------------------------------

    #[test]
    fn lexer_error_display_preserves_diagnostic() {
        let upstream = source_size_error();

        let expected = upstream.to_string();

        let error = LexicalError::from(upstream);

        let message = error.to_string();

        assert!(message.contains("lexical analysis failed"));
        assert!(message.contains(&expected));
    }

    #[test]
    fn allocation_error_display_preserves_diagnostic() {
        let upstream = reservation_error();

        let expected = upstream.to_string();

        let error = LexicalError::from(upstream);

        let message = error.to_string();

        assert!(message.contains("allocation failed"));

        assert!(message.contains(&expected));
    }

    #[test]
    fn ngram_error_display_is_informative() {
        let message = LexicalError::InvalidNgramWidth.to_string();

        assert!(message.contains("n-gram"));
        assert!(message.contains("greater than zero"));
    }

    #[test]
    fn feature_value_error_display_contains_identity() {
        let message = invalid_feature_error().to_string();

        assert!(message.contains("F06"));
        assert!(message.contains("raw_bigram_cosine"));
    }

    #[test]
    fn feature_value_error_display_contains_value() {
        let message = invalid_feature_error().to_string();

        assert!(message.contains("1.5"));
        assert!(message.contains("finite"));
    }

    #[test]
    fn feature_value_error_display_contains_valid_range() {
        let message = invalid_feature_error().to_string();

        assert!(message.contains("[0, 1]"));
    }

    #[test]
    fn feature_count_error_display_contains_dimensions() {
        let error = LexicalError::InvalidFeatureCount { actual: 12 };

        let message = error.to_string();

        assert!(message.contains("expected 11"));
        assert!(message.contains("received 12"));
    }

    #[test]
    fn invalid_utf8_diagnostic_excludes_source_contents() {
        let mut source = b"private_identifier_example".to_vec();

        source.push(0xFF);

        let upstream = validate_source_bytes(&source)
            .expect_err("invalid UTF-8 must be rejected");

        let error = LexicalError::from(upstream);

        assert!(!error.to_string().contains("private_identifier_example"));

        assert!(!format!("{error:?}").contains("private_identifier_example"));
    }

    // -------------------------------------------------------------------------
    // Standard error-chain integration
    // -------------------------------------------------------------------------

    #[test]
    fn upstream_lexer_error_is_available_as_source() {
        let error = LexicalError::from(source_size_error());

        let source = error.source().expect("upstream error must be preserved");

        assert!(source.downcast_ref::<LexerError>().is_some());
    }

    #[test]
    fn allocation_error_is_available_as_source() {
        let error = LexicalError::from(reservation_error());

        let source =
            error.source().expect("allocation error must be preserved");

        assert!(source.downcast_ref::<TryReserveError>().is_some());
    }

    #[test]
    fn upstream_utf8_error_chain_is_preserved() {
        let error = LexicalError::from(invalid_utf8_error());

        let upstream = error.source().expect("upstream lexer error must exist");

        let underlying = upstream
            .source()
            .expect("underlying UTF-8 error must exist");

        assert!(underlying.downcast_ref::<core::str::Utf8Error>().is_some());
    }

    #[test]
    fn upstream_allocation_error_chain_is_preserved() {
        let upstream = LexerError::from(reservation_error());

        let error = LexicalError::from(upstream);

        let upstream = error.source().expect("upstream lexer error must exist");

        let underlying = upstream
            .source()
            .expect("underlying allocation error must exist");

        assert!(underlying.downcast_ref::<TryReserveError>().is_some());
    }

    #[test]
    fn upstream_representation_error_chain_is_preserved() {
        let error = LexicalError::from(invalid_representation_error());

        let upstream = error.source().expect("upstream lexer error must exist");

        let underlying =
            upstream.source().expect("representation error must exist");

        assert!(underlying.downcast_ref::<RepresentationError>().is_some());
    }

    #[test]
    fn local_validation_errors_have_no_source() {
        let errors = [
            LexicalError::InvalidNgramWidth,
            invalid_feature_error(),
            LexicalError::InvalidFeatureCount { actual: 0 },
        ];

        for error in errors {
            assert!(error.source().is_none());
        }
    }

    // -------------------------------------------------------------------------
    // Result propagation and type properties
    // -------------------------------------------------------------------------

    #[test]
    fn upstream_error_supports_question_mark_propagation() {
        fn validate(source: &[u8]) -> LexicalResult<()> {
            validate_source_bytes(source)?;

            Ok(())
        }

        assert!(validate(b"return 42").is_ok());

        let error =
            validate(&[0xFF]).expect_err("invalid UTF-8 must be rejected");

        assert!(error.is_lexer_error());
        assert!(error.is_input_error());
    }

    #[test]
    fn allocation_error_supports_question_mark_propagation() {
        fn reserve(capacity: usize) -> LexicalResult<()> {
            let mut buffer = Vec::<u8>::new();

            buffer.try_reserve(capacity)?;

            Ok(())
        }

        assert!(reserve(0).is_ok());

        let error = reserve(usize::MAX)
            .expect_err("impossible capacity must be rejected");

        assert!(error.is_resource_error());
    }

    #[test]
    fn validation_error_supports_question_mark_propagation() {
        fn validate(values: &[f64]) -> LexicalResult<usize> {
            validate_feature_values(values)?;

            Ok(values.len())
        }

        assert_eq!(
            validate(&[0.0; FEATURE_COUNT]).expect("valid representation"),
            FEATURE_COUNT
        );

        let error = validate(&[]).expect_err("empty vector must be rejected");

        assert!(error.is_feature_error());
        assert!(error.is_validation_error());
    }

    #[test]
    fn error_implements_standard_error_trait() {
        fn assert_error<T: Error>() {}

        assert_error::<LexicalError>();
    }

    #[test]
    fn error_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<LexicalError>();
    }

    #[test]
    fn error_has_static_type_lifetime() {
        fn assert_static<T: 'static>() {}

        assert_static::<LexicalError>();
    }

    #[test]
    fn classification_metadata_supports_const_access() {
        const CODE: &str = LexicalError::InvalidNgramWidth.code();

        const VALIDATION: bool =
            LexicalError::InvalidNgramWidth.is_validation_error();

        const RESOURCE: bool =
            LexicalError::InvalidNgramWidth.is_resource_error();

        const NGRAM: bool = LexicalError::InvalidNgramWidth.is_ngram_error();

        assert_eq!(CODE, "invalid_ngram_width");

        assert_eq!((VALIDATION, RESOURCE, NGRAM), (true, false, true));
    }
}
