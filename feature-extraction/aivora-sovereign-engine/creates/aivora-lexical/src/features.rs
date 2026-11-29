//! Canonical pairwise lexical feature computation.
//!
//! This module transforms two reusable lexical profiles into the
//! fixed-dimensional handcrafted lexical feature representation.
//!
//! # Architectural Responsibilities
//!
//! - Compute canonical lexical features F01 through F11.
//! - Preserve the experimental feature ordering.
//! - Validate numerical feature values and dimensionality.
//! - Provide immutable, allocation-free numerical representations.
//!
//! Mathematical operations are delegated to `aivora-math`.
//!
//! Lexical analysis, normalization and histogram construction are
//! delegated to the upstream lexical profile pipeline.
//!
//! # Numerical Contract
//!
//! All feature values are finite `f64` values within `[0, 1]`.
//!
//! Similarity features increase with similarity. Distance features
//! increase with numerical difference.
//!
//! The representation preserves both orientations without silently
//! converting distance values into similarities.
//!
//! # Ownership
//!
//! Numerical feature vectors own their values and do not borrow
//! source fragments or intermediate lexical representations.
//!
//! The numerical payload consists of eleven double-precision
//! floating-point values, occupying exactly 88 bytes.
//!
//! This module does not define a persistent binary file format.
//!
//! # Empty Profiles
//!
//! Empty profiles remain valid mathematical inputs.
//!
//! Cosine similarity returns zero when either norm is zero.
//! Jaccard similarity returns one for two empty positive-key sets.
//! Normalized difference returns zero for two equal counts.
//!
//! Experimental cohort eligibility is evaluated independently.

use core::fmt;
use core::ops::Index;

use aivora_math::{
    cosine_similarity, jaccard_similarity_from_counts, normalized_difference,
};

use crate::error::{
    LexicalResult, validate_feature_count, validate_feature_values,
};

use crate::profile::LexicalProfile;

use crate::schema::{FEATURE_COUNT, LexicalFeature};

// ----------------------------------------------------------------
// Canonical numerical representation
// ----------------------------------------------------------------

/// Immutable numerical representation of canonical lexical features.
///
/// Values are stored in canonical F01 through F11 order.
///
/// Construction validates dimensionality and numerical domain.
/// Mutable access to the internal representation is not exposed.
///
/// Validation establishes numerical validity, not whether an
/// arbitrary supplied vector is realizable by two source fragments.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::{
///     FEATURE_COUNT,
///     LexicalFeature,
///     LexicalFeatures,
/// };
///
/// let features = LexicalFeatures::try_new(
///     [0.5; FEATURE_COUNT],
/// ).unwrap();
///
/// assert_eq!(
///     features[LexicalFeature::TokenCosine],
///     0.5,
/// );
///
/// assert_eq!(features.len(), FEATURE_COUNT);
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq)]
pub struct LexicalFeatures {
    values: [f64; FEATURE_COUNT],
}

impl LexicalFeatures {
    /// Constructs a validated fixed-dimensional feature vector.
    ///
    /// # Errors
    ///
    /// Returns the first encountered invalid numerical feature.
    pub fn try_new(values: [f64; FEATURE_COUNT]) -> LexicalResult<Self> {
        validate_feature_values(&values)?;

        Ok(Self { values })
    }

    /// Constructs a validated feature vector from a borrowed slice.
    ///
    /// The dimensionality is checked before numerical contents.
    ///
    /// # Errors
    ///
    /// Returns a dimensionality or numerical validation error.
    pub fn try_from_slice(values: &[f64]) -> LexicalResult<Self> {
        validate_feature_count(values.len())?;

        let mut array = [0.0; FEATURE_COUNT];

        array.copy_from_slice(values);

        Self::try_new(array)
    }

    /// Returns a borrowed reference to the canonical feature array.
    #[must_use]
    pub const fn as_array(&self) -> &[f64; FEATURE_COUNT] {
        &self.values
    }

    /// Returns the canonical numerical values as a slice.
    #[must_use]
    pub const fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Consumes the representation and returns its numerical array.
    #[must_use]
    pub const fn into_array(self) -> [f64; FEATURE_COUNT] {
        self.values
    }

    /// Returns the canonical number of numerical features.
    #[must_use]
    pub const fn len(&self) -> usize {
        FEATURE_COUNT
    }

    /// Returns whether the numerical representation has no values.
    ///
    /// This always returns false because dimensionality is fixed.
    ///
    /// An all-zero numerical vector is not an empty vector.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Returns the value associated with a canonical feature.
    #[must_use]
    pub const fn value(&self, feature: LexicalFeature) -> f64 {
        self.values[feature.index()]
    }

    /// Returns a feature value using a zero-based numerical index.
    ///
    /// Out-of-range indices produce `None`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<f64> {
        self.values.get(index).copied()
    }

    /// Returns an iterator over numerical values in canonical order.
    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = &f64> + DoubleEndedIterator + '_ {
        self.values.iter()
    }

    /// Returns canonical feature identities and their values.
    pub fn entries(
        &self,
    ) -> impl ExactSizeIterator<Item = (LexicalFeature, f64)>
    + DoubleEndedIterator
    + '_ {
        LexicalFeature::iter().zip(self.values.iter().copied())
    }
}

// ----------------------------------------------------------------
// Standard trait integration
// ----------------------------------------------------------------

impl AsRef<[f64]> for LexicalFeatures {
    fn as_ref(&self) -> &[f64] {
        self.as_slice()
    }
}

impl Index<LexicalFeature> for LexicalFeatures {
    type Output = f64;

    fn index(&self, feature: LexicalFeature) -> &Self::Output {
        &self.values[feature.index()]
    }
}

impl TryFrom<[f64; FEATURE_COUNT]> for LexicalFeatures {
    type Error = crate::error::LexicalError;

    fn try_from(values: [f64; FEATURE_COUNT]) -> Result<Self, Self::Error> {
        Self::try_new(values)
    }
}

impl TryFrom<&[f64]> for LexicalFeatures {
    type Error = crate::error::LexicalError;

    fn try_from(values: &[f64]) -> Result<Self, Self::Error> {
        Self::try_from_slice(values)
    }
}

impl From<LexicalFeatures> for [f64; FEATURE_COUNT] {
    fn from(features: LexicalFeatures) -> Self {
        features.into_array()
    }
}

impl IntoIterator for LexicalFeatures {
    type Item = f64;

    type IntoIter = core::array::IntoIter<f64, FEATURE_COUNT>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.into_iter()
    }
}

impl<'a> IntoIterator for &'a LexicalFeatures {
    type Item = &'a f64;

    type IntoIter = core::slice::Iter<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

impl fmt::Debug for LexicalFeatures {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut output = formatter.debug_struct("LexicalFeatures");

        for (feature, value) in self.entries() {
            output.field(feature.name(), &value);
        }

        output.finish()
    }
}

// ----------------------------------------------------------------
// Canonical pairwise feature computation
// ----------------------------------------------------------------

/// Computes all eleven canonical lexical features.
///
/// The supplied profiles may originate from independent source
/// buffers and have independent source lifetimes.
///
/// Feature identities, orientation and dimensionality follow the
/// canonical experimental schema.
///
/// # Errors
///
/// Returns a numerical validation error if a mathematical operation
/// produces a non-finite or out-of-domain value.
///
/// Invalid results are not silently clamped or replaced here.
///
/// # Allocation
///
/// This function constructs a fixed-size numerical array. It does
/// not construct additional lexical profiles or histogram maps.
///
/// Mathematical operation behavior is inherited from `aivora-math`.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::{
///     build_profile,
///     compute_features,
///     LexicalFeature,
/// };
///
/// let first = build_profile("return x * x").unwrap();
/// let second = build_profile("return n * n").unwrap();
///
/// let features = compute_features(
///     &first,
///     &second,
/// ).unwrap();
///
/// assert!(
///     (features[LexicalFeature::TokenCosine] - 1.0)
///         .abs() <= 1e-12
/// );
///
/// assert_eq!(
///     features[LexicalFeature::RawBigramCosine],
///     0.0,
/// );
/// ```
pub fn compute_features(
    first: &LexicalProfile<'_>,
    second: &LexicalProfile<'_>,
) -> LexicalResult<LexicalFeatures> {
    let mut values = [0.0; FEATURE_COUNT];

    // F01: normalized token cosine similarity.

    values[LexicalFeature::TokenCosine.index()] = cosine_similarity(
        first.normalized_tokens(),
        second.normalized_tokens(),
    );

    // F02: normalized bigram cosine similarity.

    values[LexicalFeature::BigramCosine.index()] = cosine_similarity(
        first.normalized_bigrams(),
        second.normalized_bigrams(),
    );

    // F03: normalized trigram cosine similarity.

    values[LexicalFeature::TrigramCosine.index()] = cosine_similarity(
        first.normalized_trigrams(),
        second.normalized_trigrams(),
    );

    // F04: normalized token Jaccard similarity.

    values[LexicalFeature::TokenJaccard.index()] =
        jaccard_similarity_from_counts(
            first.normalized_tokens(),
            second.normalized_tokens(),
        );

    // F05: normalized bigram Jaccard similarity.

    values[LexicalFeature::BigramJaccard.index()] =
        jaccard_similarity_from_counts(
            first.normalized_bigrams(),
            second.normalized_bigrams(),
        );

    // F06: raw bigram cosine similarity.

    values[LexicalFeature::RawBigramCosine.index()] =
        cosine_similarity(first.raw_bigrams(), second.raw_bigrams());

    // F07: normalized lexical line cosine similarity.

    values[LexicalFeature::LineCosine.index()] =
        cosine_similarity(first.normalized_lines(), second.normalized_lines());

    // F08: indentation histogram cosine similarity.

    values[LexicalFeature::IndentCosine.index()] =
        cosine_similarity(first.indentation(), second.indentation());

    // F09: original source byte-count difference.

    values[LexicalFeature::ByteDifference.index()] = normalized_difference(
        first.source_byte_count(),
        second.source_byte_count(),
    );

    // F10: emitted lexical token-count difference.

    values[LexicalFeature::TokenDifference.index()] =
        normalized_difference(first.token_count(), second.token_count());

    // F11: emitted lexical line-count difference.

    values[LexicalFeature::LineDifference.index()] =
        normalized_difference(first.line_count(), second.line_count());

    LexicalFeatures::try_new(values)
}

// ----------------------------------------------------------------
// Unit tests
// ----------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use crate::error::LexicalError;
    use crate::profile::build_profile;

    use crate::schema::{FEATURE_PARITY_TOLERANCE, FEATURE_PAYLOAD_BYTES};

    fn compare(first: &str, second: &str) -> LexicalFeatures {
        let first = build_profile(first).unwrap();
        let second = build_profile(second).unwrap();

        compute_features(&first, &second).unwrap()
    }

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= FEATURE_PARITY_TOLERANCE,
            "expected {expected}, received {actual}",
        );
    }

    fn assert_vector_close(
        actual: &LexicalFeatures,
        expected: [f64; FEATURE_COUNT],
    ) {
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
    // Numerical representation
    // ------------------------------------------------------------

    #[test]
    fn payload_has_expected_size() {
        assert_eq!(
            core::mem::size_of::<LexicalFeatures>(),
            FEATURE_PAYLOAD_BYTES,
        );
    }

    #[test]
    fn payload_has_f64_alignment() {
        assert_eq!(
            core::mem::align_of::<LexicalFeatures>(),
            core::mem::align_of::<f64>(),
        );
    }

    #[test]
    fn zero_vector_is_valid() {
        let features = LexicalFeatures::try_new([0.0; FEATURE_COUNT]).unwrap();

        assert_eq!(features.into_array(), [0.0; FEATURE_COUNT],);
    }

    #[test]
    fn one_vector_is_valid() {
        assert!(LexicalFeatures::try_new([1.0; FEATURE_COUNT]).is_ok());
    }

    #[test]
    fn negative_zero_is_preserved() {
        let mut values = [0.0; FEATURE_COUNT];

        values[0] = -0.0;

        let features = LexicalFeatures::try_new(values).unwrap();

        assert_eq!(features.as_array()[0].to_bits(), (-0.0_f64).to_bits(),);
    }

    #[test]
    fn valid_values_are_not_modified() {
        let values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

        let features = LexicalFeatures::try_new(values).unwrap();

        assert_eq!(
            features.into_array().map(f64::to_bits),
            values.map(f64::to_bits),
        );
    }

    #[test]
    fn invalid_values_are_rejected_at_every_position() {
        for feature in LexicalFeature::iter() {
            for invalid in
                [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
            {
                let mut values = [0.0; FEATURE_COUNT];

                values[feature.index()] = invalid;

                let error = LexicalFeatures::try_new(values).unwrap_err();

                assert_eq!(error.feature(), Some(feature));
            }
        }
    }

    #[test]
    fn empty_slice_is_rejected() {
        assert!(matches!(
            LexicalFeatures::try_from_slice(&[]),
            Err(LexicalError::InvalidFeatureCount { actual: 0 }),
        ));
    }

    #[test]
    fn short_slice_is_rejected() {
        assert!(
            LexicalFeatures::try_from_slice(&[0.0; FEATURE_COUNT - 1],)
                .is_err()
        );
    }

    #[test]
    fn long_slice_is_rejected() {
        assert!(
            LexicalFeatures::try_from_slice(&[0.0; FEATURE_COUNT + 1],)
                .is_err()
        );
    }

    #[test]
    fn dimension_validation_precedes_value_validation() {
        let error = LexicalFeatures::try_from_slice(&[f64::NAN]).unwrap_err();

        assert!(matches!(error, LexicalError::InvalidFeatureCount { .. },));
    }

    #[test]
    fn valid_slice_matches_array_constructor() {
        let values = [0.5; FEATURE_COUNT];

        assert_eq!(
            LexicalFeatures::try_from_slice(&values).unwrap(),
            LexicalFeatures::try_new(values).unwrap(),
        );
    }

    #[test]
    fn representation_is_never_dimensionally_empty() {
        let features = LexicalFeatures::try_new([0.0; FEATURE_COUNT]).unwrap();

        assert_eq!(features.len(), FEATURE_COUNT);
        assert!(!features.is_empty());
    }

    #[test]
    fn feature_identity_access_preserves_order() {
        let values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

        let features = LexicalFeatures::try_new(values).unwrap();

        for (feature, expected) in LexicalFeature::iter().zip(values) {
            assert_eq!(features[feature], expected);
            assert_eq!(features.value(feature), expected);
            assert_eq!(features.get(feature.index()), Some(expected),);
        }
    }

    #[test]
    fn out_of_range_indices_return_none() {
        let features = LexicalFeatures::try_new([0.0; FEATURE_COUNT]).unwrap();

        assert_eq!(features.get(FEATURE_COUNT), None);
        assert_eq!(features.get(usize::MAX), None);
    }

    #[test]
    fn entries_preserve_canonical_feature_order() {
        let features = LexicalFeatures::try_new([0.5; FEATURE_COUNT]).unwrap();

        assert!(
            features
                .entries()
                .eq(LexicalFeature::iter().map(|feature| (feature, 0.5)),)
        );
    }

    #[test]
    fn iterator_preserves_numerical_order() {
        let values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

        let features = LexicalFeatures::try_new(values).unwrap();

        assert!(features.iter().copied().eq(values));
        assert!(features.into_iter().eq(values));
        assert!((&features).into_iter().copied().eq(values));
    }

    #[test]
    fn standard_array_conversion_preserves_values() {
        let values = [0.25; FEATURE_COUNT];

        let features = LexicalFeatures::try_from(values).unwrap();

        let recovered: [f64; FEATURE_COUNT] = features.into();

        assert_eq!(recovered, values);
    }

    #[test]
    fn standard_slice_conversion_preserves_values() {
        let values = [0.75; FEATURE_COUNT];

        let features = LexicalFeatures::try_from(values.as_slice()).unwrap();

        assert_eq!(features.as_ref(), values.as_slice());
    }

    // ------------------------------------------------------------
    // Analytical reference fixtures
    // ------------------------------------------------------------

    #[test]
    fn canonical_identifier_renaming_fixture() {
        let features = compare("return x * x", "return n * n");

        assert_vector_close(
            &features,
            [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn identical_nonempty_profiles_match() {
        let features = compare("return x * x", "return x * x");

        assert_vector_close(
            &features,
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn empty_profiles_preserve_math_conventions() {
        let features = compare("", "");

        assert_vector_close(
            &features,
            [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn single_token_profiles_have_empty_ngram_conventions() {
        let features = compare("x", "y");

        assert_vector_close(
            &features,
            [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn empty_and_single_token_profiles() {
        let features = compare("", "x");

        assert_vector_close(
            &features,
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        );
    }

    #[test]
    fn different_operators_produce_analytical_similarities() {
        let features = compare("x + y", "x - y");

        assert_close(features[LexicalFeature::TokenCosine], 0.8);

        assert_close(features[LexicalFeature::TokenJaccard], 1.0 / 3.0);

        assert_eq!(features[LexicalFeature::BigramJaccard], 0.0,);

        assert_eq!(features[LexicalFeature::TrigramCosine], 0.0,);
    }

    #[test]
    fn repeated_tokens_affect_cosine_not_set_membership() {
        let features = compare("x + x", "x +");

        assert_close(
            features[LexicalFeature::TokenCosine],
            3.0 / 10.0_f64.sqrt(),
        );

        assert_eq!(features[LexicalFeature::TokenJaccard], 1.0,);
    }

    #[test]
    fn numeric_literals_preserve_raw_projection_similarity() {
        let features = compare("return 42", "return 99");

        assert_close(features[LexicalFeature::RawBigramCosine], 1.0);
    }

    #[test]
    fn different_indentation_preserves_line_similarity() {
        let features = compare("x\ny", "x\n    y");

        assert_close(features[LexicalFeature::LineCosine], 1.0);

        assert_close(
            features[LexicalFeature::IndentCosine],
            1.0 / 2.0_f64.sqrt(),
        );
    }

    #[test]
    fn source_byte_difference_uses_original_byte_count() {
        let features = compare("x", "xx");

        assert_close(features[LexicalFeature::ByteDifference], 0.5);

        assert_eq!(features[LexicalFeature::TokenDifference], 0.0,);
    }

    #[test]
    fn unicode_source_difference_uses_bytes_not_characters() {
        let features = compare("x", "π");

        assert_close(features[LexicalFeature::ByteDifference], 0.5);
    }

    #[test]
    fn token_difference_uses_emitted_token_count() {
        let features = compare("x", "x + y");

        assert_close(features[LexicalFeature::TokenDifference], 2.0 / 3.0);
    }

    #[test]
    fn line_difference_uses_emitted_lexical_line_count() {
        let features = compare("x", "x\ny");

        assert_close(features[LexicalFeature::LineDifference], 0.5);
    }

    #[test]
    fn comments_contribute_to_byte_count_only() {
        let features = compare("x", "x # ignored");

        assert_close(features[LexicalFeature::ByteDifference], 10.0 / 11.0);

        assert_eq!(features[LexicalFeature::TokenDifference], 0.0,);

        assert_eq!(features[LexicalFeature::LineDifference], 0.0,);
    }

    // ------------------------------------------------------------
    // Pair symmetry and deterministic computation
    // ------------------------------------------------------------

    #[test]
    fn feature_values_are_symmetric_and_bounded() {
        let sources = [
            "",
            " ",
            "# ignored",
            "x",
            "return x",
            "return x * x",
            "x + y",
            "x - y",
            "π + café",
            "x\n    y",
            "x = '''a\nb'''",
            "def f(x):\n    return x + 42",
        ];

        let profiles: Vec<_> = sources
            .iter()
            .map(|source| build_profile(source).unwrap())
            .collect();

        for first in &profiles {
            for second in &profiles {
                let forward = compute_features(first, second).unwrap();

                let reverse = compute_features(second, first).unwrap();

                for (actual, expected) in forward.iter().zip(reverse.iter()) {
                    assert!(actual.is_finite());
                    assert!((0.0..=1.0).contains(actual));

                    assert_close(*actual, *expected);
                }
            }
        }
    }

    #[test]
    fn repeated_computation_is_bitwise_deterministic() {
        let first = build_profile("return x * x").unwrap();

        let second = build_profile("return y + y").unwrap();

        let expected = compute_features(&first, &second)
            .unwrap()
            .into_array()
            .map(f64::to_bits);

        for _ in 0..32 {
            let actual = compute_features(&first, &second)
                .unwrap()
                .into_array()
                .map(f64::to_bits);

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn vector_outlives_source_buffers() {
        let features = {
            let first_source = String::from("return x * x");

            let second_source = String::from("return n * n");

            compare(&first_source, &second_source)
        };

        assert_eq!(features.len(), FEATURE_COUNT);
    }

    #[test]
    fn debug_reports_canonical_feature_names() {
        let features = compare("x", "y");

        let diagnostic = format!("{features:?}");

        for feature in LexicalFeature::iter() {
            assert!(diagnostic.contains(feature.name()));
        }
    }

    #[test]
    fn numerical_representation_is_send_sync_and_copy() {
        fn assert_traits<T: Send + Sync + Copy>() {}

        assert_traits::<LexicalFeatures>();
    }
}
