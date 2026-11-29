//! End-to-end canonical lexical feature extraction.
//!
//! This module provides the orchestration interface connecting
//! canonical source analysis, reusable lexical profiles and
//! pairwise numerical feature computation.
//!
//! # Architectural Responsibilities
//!
//! - Extract features from pairs of UTF-8 source fragments.
//! - Extract features from pairs of source byte sequences.
//! - Extract features from existing lexical representations.
//! - Compare reusable lexical profiles.
//! - Propagate recoverable upstream failures.
//!
//! # Execution Model
//!
//! The ordinary source-oriented extraction path constructs both
//! profiles independently for every invocation.
//!
//! No global cache, persistent state, external runtime or network
//! dependency is introduced.
//!
//! Reusable-profile comparison is explicitly exposed as a separate
//! execution path.
//!
//! # Validation
//!
//! Source-oriented operations inherit UTF-8 and source-size
//! validation from the canonical upstream lexer.
//!
//! Representation-oriented operations assume that their supplied
//! lexical representations satisfy upstream invariants.
//!
//! Numerical feature validation is performed before returning the
//! final representation.
//!
//! This module does not enforce experimental cohort eligibility
//! or independently validate Python syntax.
//!
//! # Error Ordering
//!
//! Profile construction proceeds from the first input to the second.
//!
//! Extraction terminates at the first recoverable failure.
//!
//! Errors do not intentionally include original source contents.
//!
//! # Ownership
//!
//! Intermediate lexical profiles borrow their source buffers.
//!
//! The returned numerical representation owns its feature values
//! and does not retain source references.
//!
//! # Allocation
//!
//! Source-oriented extraction requires intermediate lexical
//! descriptor and frequency distribution allocations.
//!
//! Recoverable reservation failures are propagated through the
//! canonical error interface.
//!
//! Ordered-map growth does not expose universally recoverable
//! allocation failures.

use aivora_lexer::LexicalRepresentation;

use crate::error::LexicalResult;

use crate::features::{LexicalFeatures, compute_features};

use crate::profile::{
    LexicalProfile, build_profile, build_profile_bytes,
    build_profile_from_representation,
};

// ----------------------------------------------------------------
// Canonical source-oriented extraction
// ----------------------------------------------------------------

/// Extracts canonical lexical features from two UTF-8 fragments.
///
/// Both source fragments are independently tokenized and converted
/// into lexical profiles.
///
/// Intermediate profiles are released before returning the owned
/// numerical representation.
///
/// No cached representations are consulted.
///
/// # Errors
///
/// Propagates source validation, lexical analysis, recoverable
/// profile construction and numerical validation failures.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::{
///     extract_features,
///     LexicalFeature,
/// };
///
/// let features = extract_features(
///     "return x * x",
///     "return n * n",
/// ).unwrap();
///
/// assert_eq!(features.len(), 11);
///
/// assert_eq!(
///     features[LexicalFeature::RawBigramCosine],
///     0.0,
/// );
/// ```
pub fn extract_features(
    first: &str,
    second: &str,
) -> LexicalResult<LexicalFeatures> {
    let first_profile = build_profile(first)?;

    let second_profile = build_profile(second)?;

    compute_features(&first_profile, &second_profile)
}

// ----------------------------------------------------------------
// Byte-oriented extraction
// ----------------------------------------------------------------

/// Extracts canonical lexical features from two source byte buffers.
///
/// Each source buffer is validated by the upstream lexer before
/// canonical lexical processing.
///
/// Invalid UTF-8 is rejected rather than replaced or repaired.
///
/// # Errors
///
/// Propagates the first encountered source validation, lexical
/// analysis, profile construction or numerical validation failure.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::extract_features_bytes;
///
/// let features = extract_features_bytes(
///     b"return x",
///     b"return y",
/// ).unwrap();
///
/// assert_eq!(features.len(), 11);
///
/// assert!(
///     extract_features_bytes(
///         &[0xFF],
///         b"return x",
///     ).is_err()
/// );
/// ```
pub fn extract_features_bytes(
    first: &[u8],
    second: &[u8],
) -> LexicalResult<LexicalFeatures> {
    let first_profile = build_profile_bytes(first)?;

    let second_profile = build_profile_bytes(second)?;

    compute_features(&first_profile, &second_profile)
}

// ----------------------------------------------------------------
// Representation-oriented extraction
// ----------------------------------------------------------------

/// Extracts features from two existing lexical representations.
///
/// Tokenization is not repeated.
///
/// Frequency distributions are constructed independently for each
/// supplied representation.
///
/// The caller is responsible for supplying representations derived
/// from the intended canonical lexical specification.
///
/// # Errors
///
/// Propagates recoverable profile construction and numerical
/// validation failures.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::tokenize;
/// use aivora_lexical::extract_features_from_representations;
///
/// let first = tokenize("x + y").unwrap();
/// let second = tokenize("a + b").unwrap();
///
/// let features = extract_features_from_representations(
///     &first,
///     &second,
/// ).unwrap();
///
/// assert_eq!(features.len(), 11);
/// ```
pub fn extract_features_from_representations(
    first: &LexicalRepresentation<'_>,
    second: &LexicalRepresentation<'_>,
) -> LexicalResult<LexicalFeatures> {
    let first_profile = build_profile_from_representation(first)?;

    let second_profile = build_profile_from_representation(second)?;

    compute_features(&first_profile, &second_profile)
}

// ----------------------------------------------------------------
// Reusable profile extraction
// ----------------------------------------------------------------

/// Extracts features from two existing lexical profiles.
///
/// No additional lexical analysis or histogram construction is
/// performed by this orchestration function.
///
/// This path supports explicit profile reuse for repeated
/// source-fragment comparisons.
///
/// Cached-profile benchmark results must be distinguished from
/// ordinary uncached source-oriented extraction.
///
/// # Errors
///
/// Propagates numerical feature validation failures.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::{
///     build_profile,
///     extract_features_from_profiles,
/// };
///
/// let reference = build_profile("return x").unwrap();
/// let candidate = build_profile("return y").unwrap();
///
/// let features = extract_features_from_profiles(
///     &reference,
///     &candidate,
/// ).unwrap();
///
/// assert_eq!(features.len(), 11);
/// ```
pub fn extract_features_from_profiles(
    first: &LexicalProfile<'_>,
    second: &LexicalProfile<'_>,
) -> LexicalResult<LexicalFeatures> {
    compute_features(first, second)
}

// ----------------------------------------------------------------
// Unit tests
// ----------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use aivora_lexer::{LexerError, MAX_SOURCE_BYTES, tokenize};

    use crate::error::LexicalError;

    use crate::schema::{
        FEATURE_COUNT, FEATURE_PARITY_TOLERANCE, LexicalFeature,
    };

    fn assert_close(actual: &LexicalFeatures, expected: [f64; FEATURE_COUNT]) {
        for (feature, expected_value) in LexicalFeature::iter().zip(expected) {
            let actual_value = actual[feature];

            assert!(
                (actual_value - expected_value).abs()
                    <= FEATURE_PARITY_TOLERANCE,
                "{}: expected {}, received {}",
                feature.id(),
                expected_value,
                actual_value,
            );
        }
    }

    // ------------------------------------------------------------
    // End-to-end analytical fixtures
    // ------------------------------------------------------------

    #[test]
    fn canonical_identifier_renaming_fixture() {
        let features =
            extract_features("return x * x", "return n * n").unwrap();

        assert_close(
            &features,
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn identical_sources_match() {
        let source = "return x * x";

        let features = extract_features(source, source).unwrap();

        assert_close(
            &features,
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn empty_sources_are_valid() {
        let features = extract_features("", "").unwrap();

        assert_close(
            &features,
            [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn empty_and_nonempty_sources_are_valid() {
        let features = extract_features("", "x").unwrap();

        assert_close(
            &features,
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        );
    }

    #[test]
    fn whitespace_only_sources_preserve_byte_difference() {
        let features = extract_features(" ", "  ").unwrap();

        assert_eq!(features[LexicalFeature::ByteDifference], 0.5,);

        assert_eq!(features[LexicalFeature::TokenDifference], 0.0,);
    }

    #[test]
    fn comment_only_sources_remain_valid() {
        let features = extract_features("# first", "# second").unwrap();

        assert_eq!(features[LexicalFeature::TokenCosine], 0.0,);

        assert_eq!(features[LexicalFeature::TokenJaccard], 1.0,);
    }

    // ------------------------------------------------------------
    // Construction path parity
    // ------------------------------------------------------------

    #[test]
    fn byte_path_matches_text_path() {
        let first = "return café";
        let second = "return π";

        let expected = extract_features(first, second).unwrap();

        let actual =
            extract_features_bytes(first.as_bytes(), second.as_bytes())
                .unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn representation_path_matches_text_path() {
        let first = "return x * x";
        let second = "return y + y";

        let expected = extract_features(first, second).unwrap();

        let first_representation = tokenize(first).unwrap();

        let second_representation = tokenize(second).unwrap();

        let actual = extract_features_from_representations(
            &first_representation,
            &second_representation,
        )
        .unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn profile_path_matches_text_path() {
        let first = "return x * x";
        let second = "return y + y";

        let expected = extract_features(first, second).unwrap();

        let first_profile = build_profile(first).unwrap();

        let second_profile = build_profile(second).unwrap();

        let actual =
            extract_features_from_profiles(&first_profile, &second_profile)
                .unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn all_paths_agree_across_source_fixtures() {
        let sources = [
            "",
            "x",
            "x + y",
            "return x * x",
            "x\n    y",
            "café + π",
            "# ignored",
            "x = '''a\nb'''",
        ];

        for first in sources {
            for second in sources {
                let expected = extract_features(first, second).unwrap();

                let bytes =
                    extract_features_bytes(first.as_bytes(), second.as_bytes())
                        .unwrap();

                let first_representation = tokenize(first).unwrap();

                let second_representation = tokenize(second).unwrap();

                let representations = extract_features_from_representations(
                    &first_representation,
                    &second_representation,
                )
                .unwrap();

                let first_profile = build_profile(first).unwrap();

                let second_profile = build_profile(second).unwrap();

                let profiles = extract_features_from_profiles(
                    &first_profile,
                    &second_profile,
                )
                .unwrap();

                assert_eq!(bytes, expected);
                assert_eq!(representations, expected);
                assert_eq!(profiles, expected);
            }
        }
    }

    // ------------------------------------------------------------
    // Source validation
    // ------------------------------------------------------------

    #[test]
    fn invalid_first_utf8_source_is_rejected() {
        let error = extract_features_bytes(&[0xFF], b"x").unwrap_err();

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::InvalidUtf8(_)),
        ));
    }

    #[test]
    fn invalid_second_utf8_source_is_rejected() {
        let error = extract_features_bytes(b"x", &[0xFF]).unwrap_err();

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::InvalidUtf8(_)),
        ));
    }

    #[test]
    fn oversized_first_source_is_rejected() {
        let source = "x".repeat(MAX_SOURCE_BYTES + 1);

        let error = extract_features(&source, "x").unwrap_err();

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::SourceTooLarge { .. }),
        ));
    }

    #[test]
    fn oversized_second_source_is_rejected() {
        let source = "x".repeat(MAX_SOURCE_BYTES + 1);

        let error = extract_features("x", &source).unwrap_err();

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::SourceTooLarge { .. }),
        ));
    }

    #[test]
    fn first_input_failure_precedes_second_input_failure() {
        let second = vec![b'x'; MAX_SOURCE_BYTES + 1];

        let error = extract_features_bytes(&[0xFF], &second).unwrap_err();

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::InvalidUtf8(_)),
        ));
    }

    #[test]
    fn size_validation_precedes_utf8_validation() {
        let first = vec![0xFF; MAX_SOURCE_BYTES + 1];

        let error = extract_features_bytes(&first, b"x").unwrap_err();

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::SourceTooLarge { .. }),
        ));
    }

    #[test]
    fn source_errors_preserve_upstream_metadata() {
        let error = extract_features_bytes(b"x", &[0xFF]).unwrap_err();

        assert!(error.is_input_error());
        assert!(error.is_lexer_error());

        assert_eq!(
            error.lexer_error().map(LexerError::code),
            Some("invalid_utf8"),
        );
    }

    #[test]
    fn maximum_source_size_is_accepted() {
        let first = "x".repeat(MAX_SOURCE_BYTES);

        let features = extract_features(&first, "x").unwrap();

        assert_eq!(features[LexicalFeature::TokenDifference], 0.0,);

        assert_eq!(features[LexicalFeature::LineDifference], 0.0,);

        let expected = (MAX_SOURCE_BYTES - 1) as f64 / MAX_SOURCE_BYTES as f64;

        assert!(
            (features[LexicalFeature::ByteDifference] - expected).abs()
                <= FEATURE_PARITY_TOLERANCE
        );
    }

    #[test]
    fn maximum_token_count_is_accepted() {
        let source = ";".repeat(MAX_SOURCE_BYTES);

        let features = extract_features(&source, &source).unwrap();

        assert_close(
            &features,
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    // ------------------------------------------------------------
    // Ownership and determinism
    // ------------------------------------------------------------

    #[test]
    fn returned_vector_outlives_source_buffers() {
        let features = {
            let first = String::from("return x");

            let second = String::from("return y");

            extract_features(&first, &second).unwrap()
        };

        assert_eq!(features.len(), FEATURE_COUNT);
    }

    #[test]
    fn independent_calls_produce_bitwise_equal_values() {
        let first = "return x * x";
        let second = "return y + y";

        let expected = extract_features(first, second)
            .unwrap()
            .into_array()
            .map(f64::to_bits);

        for _ in 0..32 {
            let actual = extract_features(first, second)
                .unwrap()
                .into_array()
                .map(f64::to_bits);

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn reused_profile_matches_independent_extraction() {
        let reference_source = "return x * x";

        let reference = build_profile(reference_source).unwrap();

        let candidates = ["return n * n", "return x + x", "return 42", ""];

        for candidate_source in candidates {
            let candidate = build_profile(candidate_source).unwrap();

            let reused =
                extract_features_from_profiles(&reference, &candidate).unwrap();

            let independent =
                extract_features(reference_source, candidate_source).unwrap();

            assert_eq!(reused, independent);
        }
    }

    #[test]
    fn extraction_supports_independent_threads() {
        std::thread::scope(|scope| {
            let first = scope
                .spawn(|| extract_features("return x", "return y").unwrap());

            let second = scope
                .spawn(|| extract_features("return x", "return y").unwrap());

            assert_eq!(first.join().unwrap(), second.join().unwrap(),);
        });
    }
}
