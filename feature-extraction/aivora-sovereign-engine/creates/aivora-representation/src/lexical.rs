//! Canonical lexical numerical model inputs.
//!
//! This module adapts the canonical lexical feature extraction
//! library to the model representation boundary.
//!
//! # Architectural Responsibilities
//!
//! - Construct validated lexical numerical inputs.
//! - Adapt existing canonical lexical feature vectors.
//! - Extract model inputs from UTF-8 source pairs.
//! - Extract model inputs from source byte pairs.
//! - Compare reusable lexical profiles.
//! - Preserve canonical feature identities and ordering.
//! - Propagate typed upstream extraction failures.
//!
//! This module does not independently implement tokenization,
//! normalization, histogram construction or feature mathematics.
//!
//! Those responsibilities remain delegated to `aivora-lexer`
//! and `aivora-lexical`.
//!
//! # Experimental Scope
//!
//! Lexical numerical inputs are consumed directly by experiments
//! E01, E02 and E03.
//!
//! They also constitute the lexical prefix of the hybrid
//! representations consumed by experiments E07, E08 and E09.
//!
//! # Numerical Contract
//!
//! Every lexical input contains exactly eleven finite binary64
//! values within the inclusive interval [0, 1].
//!
//! Feature identities follow canonical F01 through F11 ordering.
//!
//! Similarity and distance orientations are preserved without
//! numerical transformation.
//!
//! # Ownership
//!
//! Lexical inputs own their numerical payload.
//!
//! They do not retain source references, token descriptors,
//! lexical profiles or frequency distributions.
//!
//! The returned model input may therefore outlive all source
//! buffers and intermediate extraction representations.
//!
//! # Allocation
//!
//! The model input wrapper introduces no heap allocation.
//!
//! Source-oriented extraction inherits the intermediate
//! allocation requirements of the canonical lexical library.
//!
//! # Conditional Compilation
//!
//! This module is available when the `lexical` Cargo feature
//! is enabled.
//!
//! The `hybrid` Cargo feature transitively enables the lexical
//! representation route.
//!
//! # Scientific Boundaries
//!
//! Numerical validity does not establish semantic equivalence,
//! Python syntax validity or experimental cohort eligibility.
//!
//! A valid lexical model input is not a predictive classification.
//!
//! Predictive execution remains the responsibility of the
//! native inference library.

use core::fmt;

use aivora_lexical::{
    LexicalFeatures, LexicalProfile, extract_features, extract_features_bytes,
    extract_features_from_profiles,
};

use crate::error::{
    RepresentationError, RepresentationResult, validate_feature_count,
    validate_feature_membership, validate_feature_values,
};

use crate::schema::{
    CanonicalFeature, LEXICAL_FEATURE_COUNT, LEXICAL_FEATURES,
    LEXICAL_PAYLOAD_BYTES, LexicalVector, RepresentationKind,
};

// ================================================================
// Canonical lexical model input
// ================================================================

/// Immutable, validated lexical numerical model input.
///
/// The representation contains the canonical lexical features
/// F01 through F11.
///
/// This wrapper preserves the underlying validated feature
/// representation without introducing additional storage.
///
/// # Numerical validity
///
/// Arbitrary numerical arrays are validated during construction.
///
/// Existing canonical lexical feature vectors may be adapted
/// directly because their upstream constructors already enforce
/// numerical validity.
///
/// Numerical validation does not prove that an arbitrary vector
/// was produced by a realizable pair of source fragments.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::{
///     CanonicalFeature,
///     LexicalInput,
/// };
///
/// let input = LexicalInput::try_new([0.5; 11]).unwrap();
///
/// assert_eq!(input.len(), 11);
///
/// assert_eq!(
///     input.feature(CanonicalFeature::TokenCosine),
///     Some(0.5),
/// );
///
/// assert_eq!(
///     input.feature(CanonicalFeature::AstNodeCosine),
///     None,
/// );
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq)]
pub struct LexicalInput {
    features: LexicalFeatures,
}

// ================================================================
// Construction
// ================================================================

impl LexicalInput {
    /// Constructs a validated lexical model input.
    ///
    /// The supplied values must follow canonical F01 through F11
    /// ordering.
    ///
    /// Numerical values are preserved without rescaling or
    /// orientation conversion.
    ///
    /// # Errors
    ///
    /// Returns the first invalid canonical numerical feature.
    ///
    /// Upstream validation failures are propagated if encountered.
    pub fn try_new(values: LexicalVector) -> RepresentationResult<Self> {
        validate_feature_values(RepresentationKind::Lexical, &values)?;

        let features = LexicalFeatures::try_new(values)?;

        Ok(Self { features })
    }

    /// Constructs a lexical input from a borrowed numerical slice.
    ///
    /// Dimensionality is checked before individual values.
    ///
    /// The resulting input owns its numerical payload.
    ///
    /// # Errors
    ///
    /// Returns a dimensionality or numerical validation error.
    pub fn try_from_slice(values: &[f64]) -> RepresentationResult<Self> {
        validate_feature_count(RepresentationKind::Lexical, values.len())?;

        let mut array = [0.0; LEXICAL_FEATURE_COUNT];

        array.copy_from_slice(values);

        Self::try_new(array)
    }

    /// Adapts an existing validated lexical feature vector.
    ///
    /// This constructor does not repeat numerical validation.
    ///
    /// The upstream lexical feature type already enforces the
    /// required numerical domain and dimensionality.
    ///
    /// No heap allocation or feature recomputation is performed.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexical::extract_features;
    /// use aivora_representation::LexicalInput;
    ///
    /// let features = extract_features(
    ///     "return x",
    ///     "return y",
    /// ).unwrap();
    ///
    /// let input = LexicalInput::from_features(features);
    ///
    /// assert_eq!(input.into_features(), features);
    /// ```
    #[must_use]
    pub const fn from_features(features: LexicalFeatures) -> Self {
        Self { features }
    }

    /// Extracts a lexical model input from two UTF-8 fragments.
    ///
    /// Both source fragments are processed independently through
    /// the canonical lexical extraction pipeline.
    ///
    /// No implicit cache is consulted.
    ///
    /// # Errors
    ///
    /// Propagates recoverable lexical extraction failures.
    pub fn from_sources(
        first: &str,
        second: &str,
    ) -> RepresentationResult<Self> {
        let features = extract_features(first, second)?;

        Ok(Self::from_features(features))
    }

    /// Extracts a lexical model input from two source byte buffers.
    ///
    /// Invalid UTF-8 is rejected rather than repaired.
    ///
    /// Source-size and lexical validation follow the canonical
    /// upstream extraction contract.
    ///
    /// # Errors
    ///
    /// Propagates recoverable source and lexical extraction
    /// failures.
    pub fn from_source_bytes(
        first: &[u8],
        second: &[u8],
    ) -> RepresentationResult<Self> {
        let features = extract_features_bytes(first, second)?;

        Ok(Self::from_features(features))
    }

    /// Extracts a lexical model input from reusable profiles.
    ///
    /// Tokenization and histogram construction are not repeated.
    ///
    /// This operation is intended for explicit profile reuse.
    ///
    /// Performance measurements for this path must remain
    /// distinguishable from uncached source-oriented extraction.
    ///
    /// # Errors
    ///
    /// Propagates recoverable numerical computation failures.
    pub fn from_profiles(
        first: &LexicalProfile<'_>,
        second: &LexicalProfile<'_>,
    ) -> RepresentationResult<Self> {
        let features = extract_features_from_profiles(first, second)?;

        Ok(Self::from_features(features))
    }
}

// ================================================================
// Representation metadata
// ================================================================

impl LexicalInput {
    /// Returns the canonical model representation identity.
    #[must_use]
    pub const fn kind(&self) -> RepresentationKind {
        RepresentationKind::Lexical
    }

    /// Returns the canonical numerical dimension.
    #[must_use]
    pub const fn len(&self) -> usize {
        LEXICAL_FEATURE_COUNT
    }

    /// Returns whether the numerical representation is empty.
    ///
    /// This always returns false because the representation
    /// contains exactly eleven numerical values.
    ///
    /// An all-zero vector is not dimensionally empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Returns the numerical payload size in bytes.
    ///
    /// This excludes process memory and deployment metadata.
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        LEXICAL_PAYLOAD_BYTES
    }

    /// Returns canonical lexical feature identities.
    #[must_use]
    pub const fn feature_ids(
        &self,
    ) -> &'static [CanonicalFeature; LEXICAL_FEATURE_COUNT] {
        &LEXICAL_FEATURES
    }
}

// ================================================================
// Immutable numerical access
// ================================================================

impl LexicalInput {
    /// Returns a borrowed reference to the upstream feature vector.
    #[must_use]
    pub const fn as_features(&self) -> &LexicalFeatures {
        &self.features
    }

    /// Consumes the input and returns its upstream feature vector.
    #[must_use]
    pub const fn into_features(self) -> LexicalFeatures {
        self.features
    }

    /// Returns the canonical fixed-dimensional numerical array.
    #[must_use]
    pub const fn as_array(&self) -> &LexicalVector {
        self.features.as_array()
    }

    /// Returns the canonical numerical values as a borrowed slice.
    #[must_use]
    pub const fn as_slice(&self) -> &[f64] {
        self.features.as_slice()
    }

    /// Consumes the input and returns its numerical array.
    #[must_use]
    pub const fn into_array(self) -> LexicalVector {
        self.features.into_array()
    }

    /// Returns a feature value using its lexical-local index.
    ///
    /// Out-of-range indices return `None`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<f64> {
        self.features.get(index)
    }

    /// Returns the value associated with a canonical feature.
    ///
    /// Structural feature identities return `None`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_representation::{
    ///     CanonicalFeature,
    ///     LexicalInput,
    /// };
    ///
    /// let input = LexicalInput::try_new([0.5; 11]).unwrap();
    ///
    /// assert_eq!(
    ///     input.feature(CanonicalFeature::LineDifference),
    ///     Some(0.5),
    /// );
    ///
    /// assert_eq!(
    ///     input.feature(CanonicalFeature::AstNodeCosine),
    ///     None,
    /// );
    /// ```
    #[must_use]
    pub fn feature(&self, feature: CanonicalFeature) -> Option<f64> {
        feature
            .index_in(RepresentationKind::Lexical)
            .and_then(|index| self.get(index))
    }

    /// Returns a canonical lexical feature or a membership error.
    ///
    /// # Errors
    ///
    /// Returns a feature membership error when the requested
    /// identity belongs to the structural feature family.
    pub fn try_feature(
        &self,
        feature: CanonicalFeature,
    ) -> RepresentationResult<f64> {
        let index =
            validate_feature_membership(RepresentationKind::Lexical, feature)?;

        Ok(self.as_array()[index])
    }

    /// Iterates over borrowed values in canonical lexical order.
    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = &f64> + DoubleEndedIterator + '_ {
        self.as_slice().iter()
    }

    /// Iterates over canonical feature identities and values.
    pub fn entries(
        &self,
    ) -> impl ExactSizeIterator<Item = (CanonicalFeature, f64)>
    + DoubleEndedIterator
    + '_ {
        LEXICAL_FEATURES.into_iter().zip(self.iter().copied())
    }
}

// ================================================================
// Standard trait integration
// ================================================================

impl AsRef<[f64]> for LexicalInput {
    fn as_ref(&self) -> &[f64] {
        self.as_slice()
    }
}

impl From<LexicalFeatures> for LexicalInput {
    fn from(features: LexicalFeatures) -> Self {
        Self::from_features(features)
    }
}

impl From<LexicalInput> for LexicalFeatures {
    fn from(input: LexicalInput) -> Self {
        input.into_features()
    }
}

impl TryFrom<LexicalVector> for LexicalInput {
    type Error = RepresentationError;

    fn try_from(values: LexicalVector) -> Result<Self, Self::Error> {
        Self::try_new(values)
    }
}

impl TryFrom<&[f64]> for LexicalInput {
    type Error = RepresentationError;

    fn try_from(values: &[f64]) -> Result<Self, Self::Error> {
        Self::try_from_slice(values)
    }
}

impl From<LexicalInput> for LexicalVector {
    fn from(input: LexicalInput) -> Self {
        input.into_array()
    }
}

impl IntoIterator for LexicalInput {
    type Item = f64;

    type IntoIter = core::array::IntoIter<f64, LEXICAL_FEATURE_COUNT>;

    fn into_iter(self) -> Self::IntoIter {
        self.into_array().into_iter()
    }
}

impl<'a> IntoIterator for &'a LexicalInput {
    type Item = &'a f64;

    type IntoIter = core::slice::Iter<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

// ================================================================
// Diagnostic representation
// ================================================================

impl fmt::Debug for LexicalInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut output = formatter.debug_struct("LexicalInput");

        for (feature, value) in self.entries() {
            output.field(feature.name(), &value);
        }

        output.finish()
    }
}

// ================================================================
// Public extraction interface
// ================================================================

/// Extracts a canonical lexical numerical model input.
///
/// This is the standard uncached source-oriented lexical route.
///
/// # Errors
///
/// Propagates recoverable canonical lexical extraction failures.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::{
///     CanonicalFeature,
///     represent_lexical,
/// };
///
/// let input = represent_lexical(
///     "return x * x",
///     "return n * n",
/// ).unwrap();
///
/// assert_eq!(input.len(), 11);
///
/// assert_eq!(
///     input.feature(CanonicalFeature::RawBigramCosine),
///     Some(0.0),
/// );
/// ```
pub fn represent_lexical(
    first: &str,
    second: &str,
) -> RepresentationResult<LexicalInput> {
    LexicalInput::from_sources(first, second)
}

/// Extracts a canonical lexical input from two source byte buffers.
///
/// # Errors
///
/// Propagates invalid UTF-8, excessive source length and other
/// recoverable canonical lexical extraction failures.
pub fn represent_lexical_bytes(
    first: &[u8],
    second: &[u8],
) -> RepresentationResult<LexicalInput> {
    LexicalInput::from_source_bytes(first, second)
}

/// Extracts a canonical lexical input from existing lexical profiles.
///
/// No additional tokenization or histogram construction is
/// performed by this adapter.
///
/// # Errors
///
/// Propagates recoverable lexical numerical computation failures.
pub fn represent_lexical_from_profiles(
    first: &LexicalProfile<'_>,
    second: &LexicalProfile<'_>,
) -> RepresentationResult<LexicalInput> {
    LexicalInput::from_profiles(first, second)
}

// ================================================================
// Compile-time representation invariants
// ================================================================

const _: () = {
    assert!(aivora_lexical::FEATURE_COUNT == LEXICAL_FEATURE_COUNT);

    assert!(aivora_lexical::FEATURE_PAYLOAD_BYTES == LEXICAL_PAYLOAD_BYTES);

    assert!(core::mem::size_of::<LexicalInput>() == LEXICAL_PAYLOAD_BYTES);

    assert!(
        core::mem::align_of::<LexicalInput>() == core::mem::align_of::<f64>()
    );
};

// ================================================================
// Unit tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use aivora_lexical::{LexicalFeature, build_profile};

    use crate::schema::{FEATURE_PARITY_TOLERANCE, RepresentationKind};

    // ------------------------------------------------------------
    // Shared test fixtures
    // ------------------------------------------------------------

    const REFERENCE_VALUES: LexicalVector =
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

    const IDENTIFIER_RENAMING_VALUES: LexicalVector =
        [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];

    fn assert_vector_close(input: &LexicalInput, expected: LexicalVector) {
        for ((feature, actual), expected_value) in input.entries().zip(expected)
        {
            assert!(
                (actual - expected_value).abs() <= FEATURE_PARITY_TOLERANCE,
                "{}: expected {}, received {}",
                feature.id(),
                expected_value,
                actual,
            );
        }
    }

    // ------------------------------------------------------------
    // Upstream schema integration
    // ------------------------------------------------------------

    #[test]
    fn upstream_feature_dimensions_match_global_schema() {
        assert_eq!(aivora_lexical::FEATURE_COUNT, LEXICAL_FEATURE_COUNT,);
    }

    #[test]
    fn upstream_feature_payload_matches_global_schema() {
        assert_eq!(
            aivora_lexical::FEATURE_PAYLOAD_BYTES,
            LEXICAL_PAYLOAD_BYTES,
        );
    }

    #[test]
    fn upstream_feature_identifiers_match_global_schema() {
        for (upstream, canonical) in
            LexicalFeature::iter().zip(LEXICAL_FEATURES)
        {
            assert_eq!(upstream.id(), canonical.id());
        }
    }

    #[test]
    fn upstream_feature_names_match_global_schema() {
        for (upstream, canonical) in
            LexicalFeature::iter().zip(LEXICAL_FEATURES)
        {
            assert_eq!(upstream.name(), canonical.name());
        }
    }

    #[test]
    fn upstream_feature_indices_match_global_schema() {
        for (upstream, canonical) in
            LexicalFeature::iter().zip(LEXICAL_FEATURES)
        {
            assert_eq!(upstream.index(), canonical.local_index(),);
        }
    }

    #[test]
    fn upstream_feature_operations_match_global_schema() {
        for (upstream, canonical) in
            LexicalFeature::iter().zip(LEXICAL_FEATURES)
        {
            assert_eq!(
                upstream.operation().name(),
                canonical.operation().name(),
            );
        }
    }

    #[test]
    fn upstream_feature_orientations_match_global_schema() {
        for (upstream, canonical) in
            LexicalFeature::iter().zip(LEXICAL_FEATURES)
        {
            assert_eq!(
                upstream.orientation().name(),
                canonical.orientation().name(),
            );

            assert_eq!(upstream.is_similarity(), canonical.is_similarity(),);

            assert_eq!(upstream.is_distance(), canonical.is_distance(),);
        }
    }

    #[test]
    fn upstream_feature_bounds_match_global_schema() {
        assert_eq!(
            aivora_lexical::FEATURE_MIN_VALUE,
            crate::schema::FEATURE_MIN_VALUE,
        );

        assert_eq!(
            aivora_lexical::FEATURE_MAX_VALUE,
            crate::schema::FEATURE_MAX_VALUE,
        );
    }

    #[test]
    fn upstream_parity_tolerance_matches_global_schema() {
        assert_eq!(
            aivora_lexical::FEATURE_PARITY_TOLERANCE,
            FEATURE_PARITY_TOLERANCE,
        );
    }

    // ------------------------------------------------------------
    // Numerical representation construction
    // ------------------------------------------------------------

    #[test]
    fn valid_array_constructs_input() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES);
    }

    #[test]
    fn valid_slice_constructs_input() {
        let input = LexicalInput::try_from_slice(&REFERENCE_VALUES).unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES);
    }

    #[test]
    fn zero_vector_is_valid() {
        let input = LexicalInput::try_new([0.0; 11]).unwrap();

        assert_eq!(input.into_array(), [0.0; 11]);
    }

    #[test]
    fn one_vector_is_valid() {
        let input = LexicalInput::try_new([1.0; 11]).unwrap();

        assert_eq!(input.into_array(), [1.0; 11]);
    }

    #[test]
    fn empty_slice_is_rejected() {
        let error = LexicalInput::try_from_slice(&[]).unwrap_err();

        assert_eq!(error.feature_counts(), Some((11, 0)),);
    }

    #[test]
    fn short_slice_is_rejected() {
        let error = LexicalInput::try_from_slice(&[0.0; 10]).unwrap_err();

        assert_eq!(error.feature_counts(), Some((11, 10)),);
    }

    #[test]
    fn long_slice_is_rejected() {
        let error = LexicalInput::try_from_slice(&[0.0; 12]).unwrap_err();

        assert_eq!(error.feature_counts(), Some((11, 12)),);
    }

    #[test]
    fn dimension_validation_precedes_value_validation() {
        let error = LexicalInput::try_from_slice(&[f64::NAN]).unwrap_err();

        assert!(matches!(
            error,
            RepresentationError::InvalidFeatureCount {
                representation: RepresentationKind::Lexical,
                expected: 11,
                actual: 1,
            },
        ));
    }

    #[test]
    fn every_valid_feature_position_accepts_boundaries() {
        for feature in LEXICAL_FEATURES {
            for boundary in [0.0, 1.0, -0.0] {
                let mut values = [0.5; 11];

                values[feature.local_index()] = boundary;

                assert!(LexicalInput::try_new(values).is_ok());
            }
        }
    }

    #[test]
    fn every_feature_position_rejects_nonfinite_values() {
        for feature in LEXICAL_FEATURES {
            for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut values = [0.5; 11];

                values[feature.local_index()] = invalid;

                let error = LexicalInput::try_new(values).unwrap_err();

                assert_eq!(error.feature(), Some(feature));
                assert!(error.is_numerical_error());
            }
        }
    }

    #[test]
    fn every_feature_position_rejects_out_of_domain_values() {
        for feature in LEXICAL_FEATURES {
            for invalid in [-1.0, -0.1, -1e-13, 1.0 + 1e-13, 1.1, 2.0] {
                let mut values = [0.5; 11];

                values[feature.local_index()] = invalid;

                let error = LexicalInput::try_new(values).unwrap_err();

                assert_eq!(error.feature(), Some(feature));
            }
        }
    }

    #[test]
    fn first_invalid_feature_is_reported() {
        let mut values = [0.5; 11];

        values[3] = f64::NAN;
        values[8] = -1.0;

        let error = LexicalInput::try_new(values).unwrap_err();

        assert_eq!(error.feature(), Some(CanonicalFeature::TokenJaccard),);
    }

    #[test]
    fn negative_zero_is_preserved() {
        let mut values = [0.0; 11];

        values[0] = -0.0;

        let input = LexicalInput::try_new(values).unwrap();

        assert_eq!(input.as_array()[0].to_bits(), (-0.0_f64).to_bits(),);
    }

    #[test]
    fn numerical_values_are_preserved_bitwise() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert_eq!(
            input.into_array().map(f64::to_bits),
            REFERENCE_VALUES.map(f64::to_bits),
        );
    }

    // ------------------------------------------------------------
    // Upstream feature adaptation
    // ------------------------------------------------------------

    #[test]
    fn upstream_feature_conversion_is_lossless() {
        let features = LexicalFeatures::try_new(REFERENCE_VALUES).unwrap();

        let input = LexicalInput::from_features(features);

        assert_eq!(input.into_features(), features);
    }

    #[test]
    fn upstream_feature_conversion_preserves_numeric_bits() {
        let mut values = REFERENCE_VALUES;

        values[0] = -0.0;

        let features = LexicalFeatures::try_new(values).unwrap();

        let input = LexicalInput::from_features(features);

        assert_eq!(
            input.into_array().map(f64::to_bits),
            values.map(f64::to_bits),
        );
    }

    #[test]
    fn upstream_reference_access_preserves_values() {
        let features = LexicalFeatures::try_new(REFERENCE_VALUES).unwrap();

        let input = LexicalInput::from_features(features);

        assert_eq!(input.as_features(), &features);
    }

    #[test]
    fn from_trait_adapts_validated_upstream_features() {
        let features = LexicalFeatures::try_new(REFERENCE_VALUES).unwrap();

        let input: LexicalInput = features.into();

        assert_eq!(input.into_array(), REFERENCE_VALUES);
    }

    #[test]
    fn reverse_conversion_recovers_upstream_features() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        let recovered: LexicalFeatures = input.into();

        assert_eq!(recovered.into_array(), REFERENCE_VALUES,);
    }

    // ------------------------------------------------------------
    // Model representation metadata
    // ------------------------------------------------------------

    #[test]
    fn model_input_kind_is_lexical() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert_eq!(input.kind(), RepresentationKind::Lexical,);
    }

    #[test]
    fn model_input_dimension_is_eleven() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert_eq!(input.len(), 11);
    }

    #[test]
    fn model_input_is_never_dimensionally_empty() {
        let input = LexicalInput::try_new([0.0; 11]).unwrap();

        assert!(!input.is_empty());
    }

    #[test]
    fn model_input_reports_eighty_eight_payload_bytes() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert_eq!(input.payload_bytes(), 88);
    }

    #[test]
    fn model_input_reports_canonical_feature_identities() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert_eq!(input.feature_ids(), &LEXICAL_FEATURES);
    }

    #[test]
    fn model_input_features_cover_f01_through_f11() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert_eq!(input.feature_ids()[0].id(), "F01");
        assert_eq!(input.feature_ids()[10].id(), "F11");
    }

    // ------------------------------------------------------------
    // Numerical access
    // ------------------------------------------------------------

    #[test]
    fn borrowed_array_preserves_canonical_order() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert_eq!(input.as_array(), &REFERENCE_VALUES);
    }

    #[test]
    fn borrowed_slice_preserves_canonical_order() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert_eq!(input.as_slice(), REFERENCE_VALUES.as_slice(),);
    }

    #[test]
    fn numeric_indices_access_expected_values() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        for (index, expected) in REFERENCE_VALUES.into_iter().enumerate() {
            assert_eq!(input.get(index), Some(expected));
        }
    }

    #[test]
    fn out_of_range_numeric_indices_return_none() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert_eq!(input.get(11), None);
        assert_eq!(input.get(12), None);
        assert_eq!(input.get(usize::MAX), None);
    }

    #[test]
    fn every_lexical_feature_resolves_to_its_value() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        for (feature, expected) in
            LEXICAL_FEATURES.into_iter().zip(REFERENCE_VALUES)
        {
            assert_eq!(input.feature(feature), Some(expected));

            assert_eq!(input.try_feature(feature).unwrap(), expected,);
        }
    }

    #[test]
    fn structural_features_return_none() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        for feature in crate::schema::STRUCTURAL_FEATURES {
            assert_eq!(input.feature(feature), None);
        }
    }

    #[test]
    fn structural_feature_requests_return_membership_errors() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        for feature in crate::schema::STRUCTURAL_FEATURES {
            let error = input.try_feature(feature).unwrap_err();

            assert!(matches!(
                error,
                RepresentationError::FeatureNotInRepresentation {
                    representation: RepresentationKind::Lexical,
                    feature: actual,
                } if actual == feature
            ));
        }
    }

    #[test]
    fn feature_lookup_matches_global_membership_contract() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        for feature in CanonicalFeature::iter() {
            assert_eq!(input.feature(feature).is_some(), feature.is_lexical(),);
        }
    }

    // ------------------------------------------------------------
    // Iterator behavior
    // ------------------------------------------------------------

    #[test]
    fn borrowed_iterator_preserves_canonical_order() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert!(input.iter().copied().eq(REFERENCE_VALUES));
    }

    #[test]
    fn borrowed_iterator_reports_exact_cardinality() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        let mut iterator = input.iter();

        assert_eq!(iterator.len(), 11);
        assert_eq!(iterator.next(), Some(&0.0));
        assert_eq!(iterator.len(), 10);
    }

    #[test]
    fn borrowed_iterator_supports_reverse_iteration() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert!(
            input
                .iter()
                .rev()
                .copied()
                .eq(REFERENCE_VALUES.into_iter().rev())
        );
    }

    #[test]
    fn entries_preserve_feature_and_value_associations() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        let expected = LEXICAL_FEATURES.into_iter().zip(REFERENCE_VALUES);

        assert!(input.entries().eq(expected));
    }

    #[test]
    fn entries_support_reverse_iteration() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        let mut entries = input.entries();

        assert_eq!(
            entries.next_back(),
            Some((CanonicalFeature::LineDifference, 1.0)),
        );

        assert_eq!(entries.len(), 10);
    }

    #[test]
    fn owned_into_iterator_preserves_values() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert!(input.into_iter().eq(REFERENCE_VALUES));
    }

    #[test]
    fn borrowed_into_iterator_preserves_values() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert!((&input).into_iter().copied().eq(REFERENCE_VALUES));
    }

    // ------------------------------------------------------------
    // Standard conversion traits
    // ------------------------------------------------------------

    #[test]
    fn try_from_array_preserves_values() {
        let input = LexicalInput::try_from(REFERENCE_VALUES).unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES);
    }

    #[test]
    fn try_from_slice_preserves_values() {
        let input =
            LexicalInput::try_from(REFERENCE_VALUES.as_slice()).unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES);
    }

    #[test]
    fn try_from_rejects_invalid_arrays() {
        let mut values = REFERENCE_VALUES;

        values[0] = f64::NAN;

        assert!(LexicalInput::try_from(values).is_err());
    }

    #[test]
    fn array_conversion_preserves_values() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        let values: LexicalVector = input.into();

        assert_eq!(values, REFERENCE_VALUES);
    }

    #[test]
    fn as_ref_returns_canonical_slice() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        assert_eq!(input.as_ref(), REFERENCE_VALUES.as_slice(),);
    }

    // ------------------------------------------------------------
    // Analytical extraction fixtures
    // ------------------------------------------------------------

    #[test]
    fn identifier_renaming_fixture_matches_expected_vector() {
        let input = represent_lexical("return x * x", "return n * n").unwrap();

        assert_vector_close(&input, IDENTIFIER_RENAMING_VALUES);
    }

    #[test]
    fn identical_nonempty_fragments_preserve_similarity() {
        let input = represent_lexical("return x * x", "return x * x").unwrap();

        assert_vector_close(
            &input,
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn empty_fragments_preserve_mathematical_conventions() {
        let input = represent_lexical("", "").unwrap();

        assert_vector_close(
            &input,
            [0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn single_token_fragments_preserve_empty_ngram_conventions() {
        let input = represent_lexical("x", "y").unwrap();

        assert_vector_close(
            &input,
            [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn empty_and_nonempty_fragments_preserve_distance_values() {
        let input = represent_lexical("", "x").unwrap();

        assert_vector_close(
            &input,
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        );
    }

    #[test]
    fn source_byte_difference_preserves_original_bytes() {
        let input = represent_lexical("x", "π").unwrap();

        assert_eq!(input.feature(CanonicalFeature::ByteDifference), Some(0.5),);
    }

    #[test]
    fn lexical_route_does_not_require_python_syntax_validity() {
        let input = represent_lexical("x +", "y +").unwrap();

        assert_eq!(input.len(), 11);
    }

    #[test]
    fn distance_features_are_not_converted_to_similarity() {
        let input = represent_lexical("x", "x").unwrap();

        for feature in LEXICAL_FEATURES {
            if feature.is_distance() {
                assert_eq!(input.feature(feature), Some(0.0),);
            }
        }
    }

    // ------------------------------------------------------------
    // Upstream numerical parity
    // ------------------------------------------------------------

    #[test]
    fn adapter_matches_direct_upstream_extraction_bitwise() {
        let first = "return x * x";
        let second = "return n + n";

        let expected = extract_features(first, second).unwrap();

        let actual = represent_lexical(first, second).unwrap();

        assert_eq!(
            actual.into_array().map(f64::to_bits),
            expected.into_array().map(f64::to_bits),
        );
    }

    #[test]
    fn source_constructor_matches_public_extractor() {
        let first = "return x";
        let second = "return y";

        let expected = represent_lexical(first, second).unwrap();

        let actual = LexicalInput::from_sources(first, second).unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn byte_route_matches_text_route_bitwise() {
        let first = "return café";
        let second = "return π";

        let expected = represent_lexical(first, second).unwrap();

        let actual =
            represent_lexical_bytes(first.as_bytes(), second.as_bytes())
                .unwrap();

        assert_eq!(
            actual.into_array().map(f64::to_bits),
            expected.into_array().map(f64::to_bits),
        );
    }

    #[test]
    fn byte_constructor_matches_public_extractor() {
        let first = b"return x";
        let second = b"return y";

        let expected = represent_lexical_bytes(first, second).unwrap();

        let actual = LexicalInput::from_source_bytes(first, second).unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn profile_route_matches_uncached_extraction_bitwise() {
        let first = "return x * x";
        let second = "return n + n";

        let first_profile = build_profile(first).unwrap();
        let second_profile = build_profile(second).unwrap();

        let expected = represent_lexical(first, second).unwrap();

        let actual =
            represent_lexical_from_profiles(&first_profile, &second_profile)
                .unwrap();

        assert_eq!(
            actual.into_array().map(f64::to_bits),
            expected.into_array().map(f64::to_bits),
        );
    }

    #[test]
    fn profile_constructor_matches_public_extractor() {
        let first = build_profile("return x").unwrap();
        let second = build_profile("return y").unwrap();

        let expected =
            represent_lexical_from_profiles(&first, &second).unwrap();

        let actual = LexicalInput::from_profiles(&first, &second).unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn all_extraction_paths_agree_across_source_fixtures() {
        let fixtures = [
            "",
            " ",
            "# comment",
            "x",
            "x + y",
            "return x * x",
            "return n * n",
            "café + π",
            "x\n    y",
            "x = '''a\nb'''",
            "def f(x):\n    return x + 42",
        ];

        for first in fixtures {
            for second in fixtures {
                let upstream = extract_features(first, second).unwrap();

                let text = represent_lexical(first, second).unwrap();

                let bytes = represent_lexical_bytes(
                    first.as_bytes(),
                    second.as_bytes(),
                )
                .unwrap();

                let first_profile = build_profile(first).unwrap();

                let second_profile = build_profile(second).unwrap();

                let profiles = represent_lexical_from_profiles(
                    &first_profile,
                    &second_profile,
                )
                .unwrap();

                let expected = upstream.into_array().map(f64::to_bits);

                assert_eq!(text.into_array().map(f64::to_bits), expected,);

                assert_eq!(bytes.into_array().map(f64::to_bits), expected,);

                assert_eq!(profiles.into_array().map(f64::to_bits), expected,);
            }
        }
    }

    // ------------------------------------------------------------
    // Error propagation
    // ------------------------------------------------------------

    #[test]
    fn invalid_first_utf8_source_is_rejected() {
        let error = represent_lexical_bytes(&[0xFF], b"x").unwrap_err();

        assert!(error.is_extraction_error());
        assert!(error.is_input_error());
        assert!(error.lexical_error().is_some());
    }

    #[test]
    fn invalid_second_utf8_source_is_rejected() {
        let error = represent_lexical_bytes(b"x", &[0xFF]).unwrap_err();

        assert!(error.is_extraction_error());
        assert!(error.is_input_error());
    }

    #[test]
    fn oversized_first_source_is_rejected() {
        let source = "x".repeat(65_537);

        let error = represent_lexical(&source, "x").unwrap_err();

        assert!(error.is_input_error());
    }

    #[test]
    fn oversized_second_source_is_rejected() {
        let source = "x".repeat(65_537);

        let error = represent_lexical("x", &source).unwrap_err();

        assert!(error.is_input_error());
    }

    #[test]
    fn source_size_boundary_is_inclusive() {
        let source = "x".repeat(65_536);

        let input = represent_lexical(&source, "x").unwrap();

        assert_eq!(input.len(), 11);

        assert_eq!(input.feature(CanonicalFeature::TokenDifference), Some(0.0),);
    }

    #[test]
    fn maximum_token_count_is_supported() {
        let source = ";".repeat(65_536);

        let input = represent_lexical(&source, &source).unwrap();

        assert_vector_close(
            &input,
            [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        );
    }

    #[test]
    fn upstream_error_identity_is_preserved() {
        let error = represent_lexical_bytes(&[0xFF], b"x").unwrap_err();

        let upstream = error.lexical_error().unwrap();

        assert_eq!(upstream.lexer_error().unwrap().code(), "invalid_utf8",);
    }

    #[test]
    fn first_input_failure_precedes_second_input_failure() {
        let oversized = vec![b'x'; 65_537];

        let error = represent_lexical_bytes(&[0xFF], &oversized).unwrap_err();

        let upstream = error.lexical_error().unwrap();

        assert_eq!(upstream.lexer_error().unwrap().code(), "invalid_utf8",);
    }

    #[test]
    fn source_validation_errors_are_not_zero_vectors() {
        let result = represent_lexical_bytes(&[0xFF], b"x");

        assert!(result.is_err());
    }

    // ------------------------------------------------------------
    // Pair symmetry and determinism
    // ------------------------------------------------------------

    #[test]
    fn source_pair_reversal_preserves_feature_values() {
        let sources = [
            "",
            "x",
            "x + y",
            "return x * x",
            "return n * n",
            "café + π",
            "x\n    y",
        ];

        for first in sources {
            for second in sources {
                let forward = represent_lexical(first, second).unwrap();

                let reverse = represent_lexical(second, first).unwrap();

                assert_vector_close(&forward, reverse.into_array());
            }
        }
    }

    #[test]
    fn repeated_extraction_is_bitwise_deterministic() {
        let first = "return x * x";
        let second = "return n + n";

        let expected = represent_lexical(first, second)
            .unwrap()
            .into_array()
            .map(f64::to_bits);

        for _ in 0..32 {
            let actual = represent_lexical(first, second)
                .unwrap()
                .into_array()
                .map(f64::to_bits);

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn reused_profiles_match_independent_source_extraction() {
        let source = "return x * x";

        let reference = build_profile(source).unwrap();

        for candidate_source in
            ["", "return n * n", "return x + x", "return 42"]
        {
            let candidate = build_profile(candidate_source).unwrap();

            let cached =
                represent_lexical_from_profiles(&reference, &candidate)
                    .unwrap();

            let uncached = represent_lexical(source, candidate_source).unwrap();

            assert_eq!(cached, uncached);
        }
    }

    // ------------------------------------------------------------
    // Ownership
    // ------------------------------------------------------------

    #[test]
    fn numerical_input_outlives_original_source_buffers() {
        let input = {
            let first = String::from("return x");
            let second = String::from("return y");

            represent_lexical(&first, &second).unwrap()
        };

        assert_eq!(input.len(), 11);
    }

    #[test]
    fn numerical_input_outlives_intermediate_profiles() {
        let input = {
            let first = build_profile("return x").unwrap();
            let second = build_profile("return y").unwrap();

            represent_lexical_from_profiles(&first, &second).unwrap()
        };

        assert_eq!(input.len(), 11);
    }

    #[test]
    fn numerical_input_outlives_borrowed_array() {
        let input = {
            let values = vec![0.5; 11];

            LexicalInput::try_from_slice(&values).unwrap()
        };

        assert_eq!(input.into_array(), [0.5; 11]);
    }

    #[test]
    fn copied_inputs_preserve_numerical_values() {
        let original = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        let copied = original;

        assert_eq!(original, copied);
    }

    // ------------------------------------------------------------
    // Memory layout and type properties
    // ------------------------------------------------------------

    #[test]
    fn input_has_exact_numerical_payload_size() {
        assert_eq!(core::mem::size_of::<LexicalInput>(), LEXICAL_PAYLOAD_BYTES,);
    }

    #[test]
    fn wrapper_has_no_additional_storage_overhead() {
        assert_eq!(
            core::mem::size_of::<LexicalInput>(),
            core::mem::size_of::<LexicalFeatures>(),
        );
    }

    #[test]
    fn input_preserves_upstream_alignment() {
        assert_eq!(
            core::mem::align_of::<LexicalInput>(),
            core::mem::align_of::<LexicalFeatures>(),
        );
    }

    #[test]
    fn input_supports_thread_safe_copy_semantics() {
        fn assert_traits<T: Send + Sync + Copy>() {}

        assert_traits::<LexicalInput>();
    }

    #[test]
    fn independent_threads_produce_equal_inputs() {
        std::thread::scope(|scope| {
            let first = scope
                .spawn(|| represent_lexical("return x", "return y").unwrap());

            let second = scope
                .spawn(|| represent_lexical("return x", "return y").unwrap());

            assert_eq!(first.join().unwrap(), second.join().unwrap(),);
        });
    }

    // ------------------------------------------------------------
    // Diagnostic formatting
    // ------------------------------------------------------------

    #[test]
    fn debug_reports_canonical_feature_names() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        let diagnostic = format!("{input:?}");

        assert!(diagnostic.contains("LexicalInput"));

        for feature in LEXICAL_FEATURES {
            assert!(diagnostic.contains(feature.name()));
        }
    }

    #[test]
    fn debug_does_not_retain_original_source_contents() {
        let source = "private_identifier_example";

        let input = represent_lexical(source, "x").unwrap();

        assert!(!format!("{input:?}").contains(source));
    }

    #[test]
    fn debug_does_not_report_structural_feature_names() {
        let input = LexicalInput::try_new(REFERENCE_VALUES).unwrap();

        let diagnostic = format!("{input:?}");

        for feature in crate::schema::STRUCTURAL_FEATURES {
            assert!(!diagnostic.contains(feature.name()));
        }
    }
}
