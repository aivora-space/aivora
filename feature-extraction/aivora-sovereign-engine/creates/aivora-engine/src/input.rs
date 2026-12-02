//! Borrowed source-code input and canonical validation.
//!
//! This module defines the source-pair boundary of the native
//! execution engine.
//!
//! Raw source pairs borrow their original byte buffers.
//! Successful validation produces borrowed UTF-8 string slices
//! without copying or modifying the original source contents.
//!
//! Source-size and UTF-8 validation are delegated to the canonical
//! lexer library.
//!
//! # Validation Boundary
//!
//! Successful validation establishes encoding and source-size
//! validity only. It does not establish syntactic validity or
//! representation eligibility.
//!
//! The selected representation pipeline remains responsible for
//! syntax, tokenization, structural limits, and other semantic
//! requirements.
//!
//! # Diagnostic Privacy
//!
//! Debug formatting reports source lengths without exposing
//! the original source contents.

use std::fmt;

use aivora_lexer::validate_source_bytes;

pub use aivora_lexer::MAX_SOURCE_BYTES;

use crate::error::{EngineError, EngineResult, SourceSide};

// ================================================================
// Raw Source Pair
// ================================================================

/// Borrowed pair of source-code byte buffers.
///
/// Construction does not validate the supplied bytes.
///
/// Keeping construction independent from validation allows native
/// benchmarking to include source validation within the measured
/// execution interval.
///
/// The source buffers remain owned by the caller.
///
/// # Examples
///
/// ```
/// use aivora_engine::input::SourcePair;
///
/// let pair = SourcePair::from_text("x = 1", "y = 2");
///
/// assert_eq!(pair.byte_lengths(), [5, 5]);
///
/// let validated = pair.validate().unwrap();
///
/// assert_eq!(validated.first(), "x = 1");
/// assert_eq!(validated.second(), "y = 2");
/// ```
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SourcePair<'a> {
    first: &'a [u8],
    second: &'a [u8],
}

impl<'a> SourcePair<'a> {
    /// Constructs a borrowed pair from raw source bytes.
    ///
    /// No validation, allocation, or source copying is performed.
    #[must_use]
    pub const fn new(first: &'a [u8], second: &'a [u8]) -> Self {
        Self { first, second }
    }

    /// Constructs a borrowed pair from UTF-8 source strings.
    ///
    /// Source-size validation is deferred until [`Self::validate`]
    /// is called.
    #[must_use]
    pub const fn from_text(first: &'a str, second: &'a str) -> Self {
        Self::new(first.as_bytes(), second.as_bytes())
    }

    /// Borrows the first source buffer.
    #[must_use]
    pub const fn first(self) -> &'a [u8] {
        self.first
    }

    /// Borrows the second source buffer.
    #[must_use]
    pub const fn second(self) -> &'a [u8] {
        self.second
    }

    /// Borrows the source buffer associated with a fragment identity.
    #[must_use]
    pub const fn source(self, side: SourceSide) -> &'a [u8] {
        match side {
            SourceSide::First => self.first,
            SourceSide::Second => self.second,
        }
    }

    /// Returns both borrowed source buffers in their original order.
    #[must_use]
    pub const fn as_bytes(self) -> (&'a [u8], &'a [u8]) {
        (self.first, self.second)
    }

    /// Returns the original encoded length of each source fragment.
    #[must_use]
    pub const fn byte_lengths(self) -> [usize; 2] {
        [self.first.len(), self.second.len()]
    }

    /// Returns the pair with its source orientation reversed.
    ///
    /// Source storage is borrowed without modification.
    #[must_use]
    pub const fn reversed(self) -> Self {
        Self::new(self.second, self.first)
    }

    /// Validates both source fragments.
    ///
    /// Validation proceeds in deterministic source order:
    ///
    /// 1. First source byte length and UTF-8 encoding.
    /// 2. Second source byte length and UTF-8 encoding.
    ///
    /// For each fragment, source-size validation precedes UTF-8
    /// validation according to the canonical lexer contract.
    ///
    /// Successful validation borrows the original source buffers
    /// as UTF-8 string slices.
    ///
    /// # Errors
    ///
    /// Returns [`EngineError::SourceValidation`] when either
    /// source fragment violates the canonical validation contract.
    ///
    /// The first failing fragment is preserved in the error.
    ///
    /// # Complexity
    ///
    /// For source lengths `n` and `m`:
    ///
    /// - Time: O(n + m) in the worst case.
    /// - Auxiliary space: O(1).
    /// - Heap allocations: none.
    pub fn validate(self) -> EngineResult<ValidatedSourcePair<'a>> {
        let first = validate_fragment(self.first, SourceSide::First)?;

        let second = validate_fragment(self.second, SourceSide::Second)?;

        Ok(ValidatedSourcePair { first, second })
    }
}

impl fmt::Debug for SourcePair<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SourcePair")
            .field("first_bytes", &self.first.len())
            .field("second_bytes", &self.second.len())
            .finish()
    }
}

// ================================================================
// Validated Source Pair
// ================================================================

/// Borrowed source pair satisfying canonical input validation.
///
/// Both fragments contain valid UTF-8 and remain within the
/// canonical maximum source-size limit.
///
/// Construction is restricted to successful source validation.
///
/// This type does not guarantee that the sources contain valid
/// Python syntax or satisfy a particular representation policy.
///
/// The original buffers remain owned by the caller.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct ValidatedSourcePair<'a> {
    first: &'a str,
    second: &'a str,
}

impl<'a> ValidatedSourcePair<'a> {
    /// Borrows the first validated UTF-8 source fragment.
    #[must_use]
    pub const fn first(self) -> &'a str {
        self.first
    }

    /// Borrows the second validated UTF-8 source fragment.
    #[must_use]
    pub const fn second(self) -> &'a str {
        self.second
    }

    /// Borrows a validated fragment by source identity.
    #[must_use]
    pub const fn source(self, side: SourceSide) -> &'a str {
        match side {
            SourceSide::First => self.first,
            SourceSide::Second => self.second,
        }
    }

    /// Returns both validated UTF-8 sources in their original order.
    #[must_use]
    pub const fn as_sources(self) -> (&'a str, &'a str) {
        (self.first, self.second)
    }

    /// Returns both validated sources as borrowed byte slices.
    #[must_use]
    pub const fn as_bytes(self) -> (&'a [u8], &'a [u8]) {
        (self.first.as_bytes(), self.second.as_bytes())
    }

    /// Returns the encoded byte length of each validated fragment.
    #[must_use]
    pub const fn byte_lengths(self) -> [usize; 2] {
        [self.first.len(), self.second.len()]
    }

    /// Returns the combined encoded source length.
    ///
    /// Both fragments have already satisfied the canonical
    /// source-size limit.
    #[must_use]
    pub const fn total_bytes(self) -> usize {
        self.first.len() + self.second.len()
    }

    /// Returns a validated source pair with reversed orientation.
    ///
    /// Reversal preserves both validated source invariants.
    #[must_use]
    pub const fn reversed(self) -> Self {
        Self {
            first: self.second,
            second: self.first,
        }
    }

    /// Converts the validated source pair to its raw borrowed form.
    ///
    /// No bytes are copied or modified.
    #[must_use]
    pub const fn into_raw(self) -> SourcePair<'a> {
        SourcePair::from_text(self.first, self.second)
    }
}

impl fmt::Debug for ValidatedSourcePair<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ValidatedSourcePair")
            .field("first_bytes", &self.first.len())
            .field("second_bytes", &self.second.len())
            .finish()
    }
}

impl<'a> TryFrom<SourcePair<'a>> for ValidatedSourcePair<'a> {
    type Error = EngineError;

    fn try_from(pair: SourcePair<'a>) -> Result<Self, Self::Error> {
        pair.validate()
    }
}

impl<'a> From<ValidatedSourcePair<'a>> for SourcePair<'a> {
    fn from(pair: ValidatedSourcePair<'a>) -> Self {
        pair.into_raw()
    }
}

impl<'a> From<(&'a str, &'a str)> for SourcePair<'a> {
    fn from(sources: (&'a str, &'a str)) -> Self {
        Self::from_text(sources.0, sources.1)
    }
}

impl<'a> From<(&'a [u8], &'a [u8])> for SourcePair<'a> {
    fn from(sources: (&'a [u8], &'a [u8])) -> Self {
        Self::new(sources.0, sources.1)
    }
}

// ================================================================
// Canonical Fragment Validation
// ================================================================

/// Validates one borrowed fragment while preserving its identity.
fn validate_fragment(source: &[u8], side: SourceSide) -> EngineResult<&str> {
    validate_source_bytes(source)
        .map_err(|source| EngineError::SourceValidation { side, source })
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use aivora_lexer::LexerError;

    #[test]
    fn canonical_source_limit_is_preserved() {
        assert_eq!(MAX_SOURCE_BYTES, 65_536);
        assert_eq!(MAX_SOURCE_BYTES, aivora_lexer::MAX_SOURCE_BYTES);
    }

    #[test]
    fn raw_construction_does_not_validate_encoding() {
        let pair = SourcePair::new(&[0xff], b"x");

        assert_eq!(pair.first(), &[0xff]);
        assert!(pair.validate().is_err());
    }

    #[test]
    fn source_construction_preserves_storage() {
        let first = String::from("def first(): pass");
        let second = String::from("def second(): pass");

        let pair = SourcePair::from_text(&first, &second);

        assert_eq!(pair.first().as_ptr(), first.as_ptr());
        assert_eq!(pair.second().as_ptr(), second.as_ptr());
    }

    #[test]
    fn validation_preserves_original_storage() {
        let first = b"x = 1";
        let second = b"y = 2";

        let validated = SourcePair::new(first, second).validate().unwrap();

        assert_eq!(validated.first().as_ptr(), first.as_ptr());
        assert_eq!(validated.second().as_ptr(), second.as_ptr());
    }

    #[test]
    fn unicode_sources_are_preserved_without_normalization() {
        let pair = SourcePair::from_text("café = 1", "变量 = 2");

        let validated = pair.validate().unwrap();

        assert_eq!(validated.first(), "café = 1");
        assert_eq!(validated.second(), "变量 = 2");
    }

    #[test]
    fn byte_lengths_measure_encoding_not_characters() {
        let validated = SourcePair::from_text("é", "变量").validate().unwrap();

        assert_eq!(validated.byte_lengths(), [2, 6]);
        assert_eq!(validated.total_bytes(), 8);
    }

    #[test]
    fn exact_source_size_boundary_is_accepted() {
        let source = "x".repeat(MAX_SOURCE_BYTES);

        let validated =
            SourcePair::from_text(&source, &source).validate().unwrap();

        assert_eq!(
            validated.byte_lengths(),
            [MAX_SOURCE_BYTES, MAX_SOURCE_BYTES],
        );

        assert_eq!(validated.total_bytes(), 2 * MAX_SOURCE_BYTES,);
    }

    #[test]
    fn exact_unicode_byte_boundary_is_accepted() {
        let source = "é".repeat(MAX_SOURCE_BYTES / 2);

        let validated = SourcePair::from_text(&source, "").validate().unwrap();

        assert_eq!(validated.first().len(), MAX_SOURCE_BYTES);
    }

    #[test]
    fn oversized_first_source_is_rejected() {
        let source = vec![b'x'; MAX_SOURCE_BYTES + 1];

        let error = SourcePair::new(&source, b"y").validate().unwrap_err();

        assert!(matches!(
            error,
            EngineError::SourceValidation {
                side: SourceSide::First,
                source: LexerError::SourceTooLarge { .. },
            },
        ));
    }

    #[test]
    fn oversized_second_source_is_rejected() {
        let source = vec![b'x'; MAX_SOURCE_BYTES + 1];

        let error = SourcePair::new(b"y", &source).validate().unwrap_err();

        assert!(matches!(
            error,
            EngineError::SourceValidation {
                side: SourceSide::Second,
                source: LexerError::SourceTooLarge { .. },
            },
        ));
    }

    #[test]
    fn invalid_first_utf8_source_is_rejected() {
        let error = SourcePair::new(&[0xff], b"x").validate().unwrap_err();

        assert!(matches!(
            error,
            EngineError::SourceValidation {
                side: SourceSide::First,
                source: LexerError::InvalidUtf8(_),
            },
        ));
    }

    #[test]
    fn invalid_second_utf8_source_is_rejected() {
        let error = SourcePair::new(b"x", &[0xc3]).validate().unwrap_err();

        assert!(matches!(
            error,
            EngineError::SourceValidation {
                side: SourceSide::Second,
                source: LexerError::InvalidUtf8(_),
            },
        ));
    }

    #[test]
    fn size_validation_precedes_encoding_validation() {
        let source = vec![0xff; MAX_SOURCE_BYTES + 1];

        let error = SourcePair::new(&source, b"x").validate().unwrap_err();

        assert!(matches!(
            error,
            EngineError::SourceValidation {
                side: SourceSide::First,
                source: LexerError::SourceTooLarge { .. },
            },
        ));
    }

    #[test]
    fn first_fragment_failure_precedes_second_failure() {
        let oversized = vec![b'x'; MAX_SOURCE_BYTES + 1];

        let error =
            SourcePair::new(&[0xff], &oversized).validate().unwrap_err();

        assert_eq!(error.source_side(), Some(SourceSide::First));
    }

    #[test]
    fn empty_sources_satisfy_encoding_and_size_contract() {
        let validated = SourcePair::from_text("", "").validate().unwrap();

        assert_eq!(validated.total_bytes(), 0);
    }

    #[test]
    fn syntax_validation_remains_outside_input_boundary() {
        let pair = SourcePair::from_text("def broken(", "x = ");

        assert!(pair.validate().is_ok());
    }

    #[test]
    fn raw_reversal_preserves_original_buffers() {
        let pair = SourcePair::from_text("first", "second");

        let reversed = pair.reversed();

        assert_eq!(reversed.first(), pair.second());
        assert_eq!(reversed.second(), pair.first());
        assert_eq!(reversed.reversed(), pair);
    }

    #[test]
    fn validated_reversal_preserves_invariants() {
        let pair = SourcePair::from_text("first", "second").validate().unwrap();

        let reversed = pair.reversed();

        assert_eq!(reversed.first(), "second");
        assert_eq!(reversed.second(), "first");
        assert_eq!(reversed.reversed(), pair);
    }

    #[test]
    fn source_side_access_preserves_order() {
        let pair = SourcePair::from_text("first", "second");

        assert_eq!(pair.source(SourceSide::First), b"first");
        assert_eq!(pair.source(SourceSide::Second), b"second");

        let validated = pair.validate().unwrap();

        assert_eq!(validated.source(SourceSide::First), "first");
        assert_eq!(validated.source(SourceSide::Second), "second");
    }

    #[test]
    fn raw_and_validated_conversions_preserve_sources() {
        let raw = SourcePair::from_text("a", "b");

        let validated = ValidatedSourcePair::try_from(raw).unwrap();

        let restored: SourcePair<'_> = validated.into();

        assert_eq!(restored, raw);
    }

    #[test]
    fn tuple_conversions_match_direct_construction() {
        let from_text = SourcePair::from(("a", "b"));

        let bytes: (&[u8], &[u8]) = (b"a", b"b");

        let from_bytes = SourcePair::from(bytes);

        assert_eq!(from_text, from_bytes);
    }

    #[test]
    fn debug_formatting_does_not_expose_source_code() {
        let pair =
            SourcePair::from_text("private_source_a", "private_source_b");

        assert!(!format!("{pair:?}").contains("private_source"));

        let validated = pair.validate().unwrap();

        assert!(!format!("{validated:?}").contains("private_source"));
    }

    #[test]
    fn source_pair_types_support_copy_semantics() {
        fn assert_traits<T: Copy + Send + Sync>() {}

        assert_traits::<SourcePair<'static>>();
        assert_traits::<ValidatedSourcePair<'static>>();
    }
}
