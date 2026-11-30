//! Canonical structural numerical model inputs.
//!
//! This module adapts the canonical abstract syntax tree feature
//! extraction library to the model representation boundary.
//!
//! # Architectural Responsibilities
//!
//! - Construct validated structural numerical inputs.
//! - Adapt existing canonical AST feature vectors.
//! - Extract structural inputs from UTF-8 source pairs.
//! - Extract structural inputs from source byte pairs.
//! - Preserve canonical structural feature ordering.
//! - Preserve upstream structural extraction failures.
//! - Expose immutable numerical representations.
//!
//! This module does not independently implement Python parsing,
//! AST projection, structural traversal, subtree fingerprinting
//! or structural feature mathematics.
//!
//! These responsibilities remain delegated to `aivora-ast`.
//!
//! # Experimental Scope
//!
//! Structural numerical inputs are consumed directly by experiments
//! E04, E05 and E06.
//!
//! They also constitute the structural suffix of hybrid numerical
//! representations consumed by experiments E07, E08 and E09.
//!
//! # Numerical Contract
//!
//! Every structural input contains exactly eleven finite binary64
//! values within the inclusive interval [0, 1].
//!
//! Structural feature identities correspond to global features
//! F12 through F22.
//!
//! Local numerical indices range from 0 through 10.
//!
//! Global numerical indices range from 11 through 21.
//!
//! Similarity and distance orientations are preserved without
//! rescaling, inversion or other numerical transformations.
//!
//! # Ownership
//!
//! Structural inputs own their numerical payload.
//!
//! They do not retain references to source buffers, parser
//! representations, canonical trees or structural profiles.
//!
//! # Allocation
//!
//! Numerical input construction introduces no heap allocation.
//!
//! Source-oriented extraction inherits the allocation requirements
//! of the canonical AST extraction library.
//!
//! Wrapping an upstream structural error uses the representation
//! library's type-erased error boundary.
//!
//! # Conditional Compilation
//!
//! This module is available when the `structural` Cargo feature
//! is enabled.
//!
//! The `hybrid` Cargo feature transitively enables structural
//! representation support.
//!
//! # Scientific Boundaries
//!
//! Structural numerical features describe canonical syntactic
//! characteristics of source-code pairs.
//!
//! Numerical feature validity does not establish semantic
//! equivalence, classification accuracy or plagiarism.
//!
//! Invalid source input must not be converted into fabricated
//! numerical representations or negative-class predictions.

use core::fmt;

use aivora_ast::{AstFeatures, extract_features, extract_features_bytes};

use crate::error::{
    RepresentationError, RepresentationResult, validate_feature_count,
    validate_feature_membership, validate_feature_values,
};

use crate::schema::{
    CanonicalFeature, RepresentationKind, STRUCTURAL_FEATURE_COUNT,
    STRUCTURAL_FEATURES, STRUCTURAL_PAYLOAD_BYTES, StructuralVector,
};

// ================================================================
// Canonical structural model input
// ================================================================

/// Immutable, validated structural numerical model input.
///
/// The representation contains canonical AST-derived features
/// F12 through F22.
///
/// Values are stored using structural-local indices 0 through 10.
///
/// The internal numerical representation is private and mutable
/// access is not exposed.
///
/// # Numerical Validity
///
/// All public numerical constructors enforce the canonical
/// structural dimensionality and numerical domain.
///
/// Validation does not establish whether an arbitrary supplied
/// feature vector is realizable by two source fragments.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::{
///     CanonicalFeature,
///     StructuralInput,
/// };
///
/// let input = StructuralInput::try_new([0.5; 11]).unwrap();
///
/// assert_eq!(input.len(), 11);
///
/// assert_eq!(
///     input.feature(CanonicalFeature::AstNodeCosine),
///     Some(0.5),
/// );
///
/// assert_eq!(
///     input.feature(CanonicalFeature::TokenCosine),
///     None,
/// );
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq)]
pub struct StructuralInput {
    values: StructuralVector,
}

// ================================================================
// Numerical construction
// ================================================================

impl StructuralInput {
    /// Constructs a validated structural numerical input.
    ///
    /// Values must follow canonical F12 through F22 ordering.
    ///
    /// Numerical contents are preserved without modification.
    ///
    /// # Errors
    ///
    /// Returns the first invalid canonical numerical feature.
    pub fn try_new(values: StructuralVector) -> RepresentationResult<Self> {
        validate_feature_values(RepresentationKind::Structural, &values)?;

        Ok(Self { values })
    }

    /// Constructs a structural input from a borrowed numerical slice.
    ///
    /// Dimensionality is checked before numerical contents.
    ///
    /// The resulting representation owns its numerical payload.
    ///
    /// # Errors
    ///
    /// Returns a dimensionality or numerical validation error.
    pub fn try_from_slice(values: &[f64]) -> RepresentationResult<Self> {
        validate_feature_count(RepresentationKind::Structural, values.len())?;

        let mut array = [0.0; STRUCTURAL_FEATURE_COUNT];

        array.copy_from_slice(values);

        Self::try_new(array)
    }

    /// Adapts an existing canonical AST feature vector.
    ///
    /// The upstream numerical values are validated against the
    /// representation layer's canonical structural contract.
    ///
    /// No structural feature recomputation is performed.
    ///
    /// # Errors
    ///
    /// Returns a dimensionality or numerical validation failure
    /// if the supplied upstream representation is incompatible.
    pub fn from_features(features: &AstFeatures) -> RepresentationResult<Self> {
        Self::try_from_slice(features.as_array())
    }
}

// ================================================================
// Source-oriented construction
// ================================================================

impl StructuralInput {
    /// Extracts a structural model input from two UTF-8 fragments.
    ///
    /// Both source fragments are processed through the canonical
    /// AST extraction pipeline.
    ///
    /// No implicit cache is consulted.
    ///
    /// Source validation, parsing, canonical projection and
    /// structural extraction remain upstream responsibilities.
    ///
    /// # Errors
    ///
    /// Propagates recoverable upstream structural failures and
    /// numerical representation validation failures.
    pub fn from_sources(
        first: &str,
        second: &str,
    ) -> RepresentationResult<Self> {
        let features = extract_features(first, second)
            .map_err(RepresentationError::structural)?;

        Self::from_features(&features)
    }

    /// Extracts a structural model input from two source buffers.
    ///
    /// Invalid UTF-8 is rejected according to the upstream
    /// structural source validation contract.
    ///
    /// Invalid Python syntax is not repaired or replaced with a
    /// fabricated structural representation.
    ///
    /// # Errors
    ///
    /// Propagates recoverable input, parsing, projection,
    /// extraction and numerical validation failures.
    pub fn from_source_bytes(
        first: &[u8],
        second: &[u8],
    ) -> RepresentationResult<Self> {
        let features = extract_features_bytes(first, second)
            .map_err(RepresentationError::structural)?;

        Self::from_features(&features)
    }
}

// ================================================================
// Representation metadata
// ================================================================

impl StructuralInput {
    /// Returns the canonical representation identity.
    #[must_use]
    pub const fn kind(&self) -> RepresentationKind {
        RepresentationKind::Structural
    }

    /// Returns the canonical numerical dimension.
    #[must_use]
    pub const fn len(&self) -> usize {
        STRUCTURAL_FEATURE_COUNT
    }

    /// Returns whether the numerical representation is empty.
    ///
    /// This always returns false because structural numerical
    /// dimensionality is fixed.
    ///
    /// An all-zero vector is not dimensionally empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Returns the numerical payload size in bytes.
    ///
    /// This excludes parser memory, intermediate tree storage,
    /// artifact metadata and executable distribution size.
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        STRUCTURAL_PAYLOAD_BYTES
    }

    /// Returns canonical structural feature identities.
    ///
    /// The returned identities follow F12 through F22 order.
    #[must_use]
    pub const fn feature_ids(
        &self,
    ) -> &'static [CanonicalFeature; STRUCTURAL_FEATURE_COUNT] {
        &STRUCTURAL_FEATURES
    }
}

// ================================================================
// Immutable numerical access
// ================================================================

impl StructuralInput {
    /// Returns a borrowed fixed-dimensional numerical array.
    #[must_use]
    pub const fn as_array(&self) -> &StructuralVector {
        &self.values
    }

    /// Returns canonical structural values as a borrowed slice.
    #[must_use]
    pub const fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Consumes the representation and returns its numerical array.
    #[must_use]
    pub const fn into_array(self) -> StructuralVector {
        self.values
    }

    /// Returns a feature value using a structural-local index.
    ///
    /// Out-of-range indices return `None`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<f64> {
        self.values.get(index).copied()
    }

    /// Returns the value associated with a canonical feature.
    ///
    /// Lexical feature identities return `None`.
    ///
    /// Structural identities are converted from global feature
    /// indices to structural-local indices before access.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_representation::{
    ///     CanonicalFeature,
    ///     StructuralInput,
    /// };
    ///
    /// let input = StructuralInput::try_new([0.5; 11]).unwrap();
    ///
    /// assert_eq!(
    ///     input.feature(CanonicalFeature::AstNodeCosine),
    ///     Some(0.5),
    /// );
    ///
    /// assert_eq!(
    ///     input.feature(CanonicalFeature::LineDifference),
    ///     None,
    /// );
    /// ```
    #[must_use]
    pub fn feature(&self, feature: CanonicalFeature) -> Option<f64> {
        feature
            .index_in(RepresentationKind::Structural)
            .and_then(|index| self.get(index))
    }

    /// Returns a canonical structural feature or a membership error.
    ///
    /// # Errors
    ///
    /// Returns a feature membership error when the requested
    /// identity belongs to the lexical feature family.
    pub fn try_feature(
        &self,
        feature: CanonicalFeature,
    ) -> RepresentationResult<f64> {
        let index = validate_feature_membership(
            RepresentationKind::Structural,
            feature,
        )?;

        Ok(self.values[index])
    }

    /// Iterates over borrowed values in canonical structural order.
    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = &f64> + DoubleEndedIterator + '_ {
        self.values.iter()
    }

    /// Iterates over canonical structural feature identities
    /// and their associated numerical values.
    pub fn entries(
        &self,
    ) -> impl ExactSizeIterator<Item = (CanonicalFeature, f64)>
    + DoubleEndedIterator
    + '_ {
        STRUCTURAL_FEATURES
            .into_iter()
            .zip(self.values.iter().copied())
    }
}

// ================================================================
// Standard trait integration
// ================================================================

impl AsRef<[f64]> for StructuralInput {
    fn as_ref(&self) -> &[f64] {
        self.as_slice()
    }
}

impl TryFrom<StructuralVector> for StructuralInput {
    type Error = RepresentationError;

    fn try_from(values: StructuralVector) -> Result<Self, Self::Error> {
        Self::try_new(values)
    }
}

impl TryFrom<&[f64]> for StructuralInput {
    type Error = RepresentationError;

    fn try_from(values: &[f64]) -> Result<Self, Self::Error> {
        Self::try_from_slice(values)
    }
}

impl TryFrom<&AstFeatures> for StructuralInput {
    type Error = RepresentationError;

    fn try_from(features: &AstFeatures) -> Result<Self, Self::Error> {
        Self::from_features(features)
    }
}

impl TryFrom<AstFeatures> for StructuralInput {
    type Error = RepresentationError;

    fn try_from(features: AstFeatures) -> Result<Self, Self::Error> {
        Self::from_features(&features)
    }
}

impl From<StructuralInput> for StructuralVector {
    fn from(input: StructuralInput) -> Self {
        input.into_array()
    }
}

impl IntoIterator for StructuralInput {
    type Item = f64;

    type IntoIter = core::array::IntoIter<f64, STRUCTURAL_FEATURE_COUNT>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.into_iter()
    }
}

impl<'a> IntoIterator for &'a StructuralInput {
    type Item = &'a f64;

    type IntoIter = core::slice::Iter<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

// ================================================================
// Diagnostic representation
// ================================================================

impl fmt::Debug for StructuralInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut output = formatter.debug_struct("StructuralInput");

        for (feature, value) in self.entries() {
            output.field(feature.name(), &value);
        }

        output.finish()
    }
}

// ================================================================
// Public extraction interface
// ================================================================

/// Extracts a canonical structural numerical model input.
///
/// This is the standard uncached structural extraction route.
///
/// # Errors
///
/// Propagates recoverable upstream structural extraction and
/// numerical validation failures.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::represent_structural;
///
/// let input = represent_structural(
///     "def f(x):\n    return x * x",
///     "def g(n):\n    return n * n",
/// ).unwrap();
///
/// assert_eq!(input.len(), 11);
/// ```
pub fn represent_structural(
    first: &str,
    second: &str,
) -> RepresentationResult<StructuralInput> {
    StructuralInput::from_sources(first, second)
}

/// Extracts a canonical structural input from two byte buffers.
///
/// # Errors
///
/// Propagates source validation, parsing, structural extraction
/// and numerical representation failures.
pub fn represent_structural_bytes(
    first: &[u8],
    second: &[u8],
) -> RepresentationResult<StructuralInput> {
    StructuralInput::from_source_bytes(first, second)
}

/// Adapts existing canonical AST features into a model input.
///
/// This interface supports externally managed structural profiles,
/// canonical AST reuse and precomputed numerical feature vectors.
///
/// It does not perform parsing, tree construction or feature
/// extraction.
///
/// # Errors
///
/// Returns a numerical representation validation error if the
/// supplied upstream numerical values are incompatible.
pub fn represent_structural_from_features(
    features: &AstFeatures,
) -> RepresentationResult<StructuralInput> {
    StructuralInput::from_features(features)
}

// ================================================================
// Compile-time representation invariants
// ================================================================

const _: () = {
    assert!(STRUCTURAL_FEATURE_COUNT == 11);

    assert!(STRUCTURAL_PAYLOAD_BYTES == 88);

    assert!(
        core::mem::size_of::<StructuralInput>() == STRUCTURAL_PAYLOAD_BYTES
    );

    assert!(
        core::mem::align_of::<StructuralInput>()
            == core::mem::align_of::<f64>()
    );
};

// ================================================================
// Unit tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use std::error::Error;

    use crate::schema::{
        FEATURE_PARITY_TOLERANCE, LEXICAL_FEATURES, STRUCTURAL_FEATURE_OFFSET,
    };

    // ------------------------------------------------------------
    // Shared analytical fixtures
    // ------------------------------------------------------------

    const REFERENCE_VALUES: StructuralVector =
        [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

    const FIRST_FUNCTION: &str = "def f(x):\n    return x * x";

    const RENAMED_FUNCTION: &str = "def g(n):\n    return n * n";

    const DIFFERENT_FUNCTION: &str = "def g(n):\n    return n + n";

    fn reference_input() -> StructuralInput {
        StructuralInput::try_new(REFERENCE_VALUES).unwrap()
    }

    fn assert_vector_close(
        actual: &StructuralInput,
        expected: StructuralVector,
    ) {
        for ((feature, actual_value), expected_value) in
            actual.entries().zip(expected)
        {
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
    // Numerical construction
    // ------------------------------------------------------------

    #[test]
    fn valid_array_constructs_structural_input() {
        let input = reference_input();

        assert_eq!(input.into_array(), REFERENCE_VALUES);
    }

    #[test]
    fn valid_slice_constructs_structural_input() {
        let input = StructuralInput::try_from_slice(&REFERENCE_VALUES).unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES);
    }

    #[test]
    fn zero_vector_is_valid() {
        let input = StructuralInput::try_new([0.0; 11]).unwrap();

        assert_eq!(input.into_array(), [0.0; 11]);
    }

    #[test]
    fn one_vector_is_valid() {
        let input = StructuralInput::try_new([1.0; 11]).unwrap();

        assert_eq!(input.into_array(), [1.0; 11]);
    }

    #[test]
    fn empty_slice_is_rejected() {
        let error = StructuralInput::try_from_slice(&[]).unwrap_err();

        assert_eq!(error.feature_counts(), Some((11, 0)));
    }

    #[test]
    fn short_slice_is_rejected() {
        let error = StructuralInput::try_from_slice(&[0.0; 10]).unwrap_err();

        assert_eq!(error.feature_counts(), Some((11, 10)));
    }

    #[test]
    fn long_slice_is_rejected() {
        let error = StructuralInput::try_from_slice(&[0.0; 12]).unwrap_err();

        assert_eq!(error.feature_counts(), Some((11, 12)));
    }

    #[test]
    fn all_dimensions_are_validated() {
        for length in 0..=64 {
            let values = vec![0.5; length];

            assert_eq!(
                StructuralInput::try_from_slice(&values).is_ok(),
                length == STRUCTURAL_FEATURE_COUNT,
            );
        }
    }

    #[test]
    fn dimensionality_precedes_numerical_validation() {
        let error = StructuralInput::try_from_slice(&[f64::NAN]).unwrap_err();

        assert!(matches!(
            error,
            RepresentationError::InvalidFeatureCount {
                representation: RepresentationKind::Structural,
                expected: 11,
                actual: 1,
            },
        ));
    }

    #[test]
    fn all_feature_positions_accept_valid_boundaries() {
        for feature in STRUCTURAL_FEATURES {
            for value in [0.0, -0.0, 0.5, 1.0] {
                let mut values = REFERENCE_VALUES;

                values[feature.local_index()] = value;

                assert!(StructuralInput::try_new(values).is_ok());
            }
        }
    }

    #[test]
    fn all_feature_positions_reject_nonfinite_values() {
        for feature in STRUCTURAL_FEATURES {
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut values = REFERENCE_VALUES;

                values[feature.local_index()] = value;

                let error = StructuralInput::try_new(values).unwrap_err();

                assert_eq!(error.feature(), Some(feature));
                assert!(error.is_numerical_error());
            }
        }
    }

    #[test]
    fn all_feature_positions_reject_out_of_domain_values() {
        for feature in STRUCTURAL_FEATURES {
            for value in [-1.0, -0.1, -1e-13, 1.0 + 1e-13, 1.1, 2.0] {
                let mut values = REFERENCE_VALUES;

                values[feature.local_index()] = value;

                let error = StructuralInput::try_new(values).unwrap_err();

                assert_eq!(error.feature(), Some(feature));
            }
        }
    }

    #[test]
    fn first_invalid_feature_is_reported() {
        let mut values = REFERENCE_VALUES;

        values[0] = f64::NAN;
        values[10] = -1.0;

        let error = StructuralInput::try_new(values).unwrap_err();

        assert_eq!(error.feature(), Some(CanonicalFeature::AstNodeCosine),);
    }

    #[test]
    fn negative_zero_is_preserved() {
        let mut values = REFERENCE_VALUES;

        values[0] = -0.0;

        let input = StructuralInput::try_new(values).unwrap();

        assert_eq!(input.as_array()[0].to_bits(), (-0.0_f64).to_bits(),);
    }

    #[test]
    fn numerical_values_are_preserved_bitwise() {
        let input = reference_input();

        assert_eq!(
            input.into_array().map(f64::to_bits),
            REFERENCE_VALUES.map(f64::to_bits),
        );
    }

    // ------------------------------------------------------------
    // Canonical representation metadata
    // ------------------------------------------------------------

    #[test]
    fn structural_kind_is_canonical() {
        let input = reference_input();

        assert_eq!(input.kind(), RepresentationKind::Structural,);
    }

    #[test]
    fn structural_input_contains_eleven_values() {
        let input = reference_input();

        assert_eq!(input.len(), 11);
    }

    #[test]
    fn structural_input_is_never_dimensionally_empty() {
        let input = StructuralInput::try_new([0.0; 11]).unwrap();

        assert!(!input.is_empty());
    }

    #[test]
    fn structural_input_reports_eighty_eight_payload_bytes() {
        let input = reference_input();

        assert_eq!(input.payload_bytes(), 88);
    }

    #[test]
    fn structural_input_reports_canonical_feature_ids() {
        let input = reference_input();

        assert_eq!(input.feature_ids(), &STRUCTURAL_FEATURES);
    }

    #[test]
    fn structural_feature_ids_cover_f12_through_f22() {
        let input = reference_input();

        assert_eq!(input.feature_ids()[0].id(), "F12");

        assert_eq!(input.feature_ids()[10].id(), "F22");
    }

    #[test]
    fn structural_feature_indices_preserve_global_offset() {
        let input = reference_input();

        for (index, feature) in input.feature_ids().iter().enumerate() {
            assert_eq!(feature.local_index(), index);

            assert_eq!(feature.index(), STRUCTURAL_FEATURE_OFFSET + index,);
        }
    }

    // ------------------------------------------------------------
    // Immutable numerical access
    // ------------------------------------------------------------

    #[test]
    fn borrowed_array_preserves_canonical_values() {
        let input = reference_input();

        assert_eq!(input.as_array(), &REFERENCE_VALUES);
    }

    #[test]
    fn borrowed_slice_preserves_canonical_values() {
        let input = reference_input();

        assert_eq!(input.as_slice(), REFERENCE_VALUES.as_slice(),);
    }

    #[test]
    fn every_local_index_accesses_expected_value() {
        let input = reference_input();

        for (index, expected) in REFERENCE_VALUES.into_iter().enumerate() {
            assert_eq!(input.get(index), Some(expected));
        }
    }

    #[test]
    fn out_of_range_indices_return_none() {
        let input = reference_input();

        assert_eq!(input.get(11), None);
        assert_eq!(input.get(22), None);
        assert_eq!(input.get(usize::MAX), None);
    }

    #[test]
    fn every_structural_feature_accesses_expected_value() {
        let input = reference_input();

        for (feature, expected) in
            STRUCTURAL_FEATURES.into_iter().zip(REFERENCE_VALUES)
        {
            assert_eq!(input.feature(feature), Some(expected),);

            assert_eq!(input.try_feature(feature).unwrap(), expected,);
        }
    }

    #[test]
    fn first_structural_feature_uses_local_index_zero() {
        let input = reference_input();

        assert_eq!(
            input.feature(CanonicalFeature::AstNodeCosine),
            Some(REFERENCE_VALUES[0]),
        );
    }

    #[test]
    fn last_structural_feature_uses_local_index_ten() {
        let input = reference_input();

        assert_eq!(
            input.feature(CanonicalFeature::AstOperatorCosine),
            Some(REFERENCE_VALUES[10]),
        );
    }

    #[test]
    fn lexical_feature_identities_return_none() {
        let input = reference_input();

        for feature in LEXICAL_FEATURES {
            assert_eq!(input.feature(feature), None);
        }
    }

    #[test]
    fn lexical_feature_requests_return_membership_errors() {
        let input = reference_input();

        for feature in LEXICAL_FEATURES {
            let error = input.try_feature(feature).unwrap_err();

            assert!(matches!(
                error,
                RepresentationError::FeatureNotInRepresentation {
                    representation: RepresentationKind::Structural,
                    feature: actual,
                } if actual == feature
            ));
        }
    }

    #[test]
    fn feature_access_matches_global_membership_contract() {
        let input = reference_input();

        for feature in CanonicalFeature::iter() {
            assert_eq!(
                input.feature(feature).is_some(),
                feature.is_structural(),
            );
        }
    }

    // ------------------------------------------------------------
    // Iterator behavior
    // ------------------------------------------------------------

    #[test]
    fn iterator_preserves_canonical_numerical_order() {
        let input = reference_input();

        assert!(input.iter().copied().eq(REFERENCE_VALUES));
    }

    #[test]
    fn iterator_supports_exact_cardinality() {
        let input = reference_input();

        let mut iterator = input.iter();

        assert_eq!(iterator.len(), 11);

        assert_eq!(iterator.next(), Some(&0.0));

        assert_eq!(iterator.len(), 10);
    }

    #[test]
    fn iterator_supports_reverse_iteration() {
        let input = reference_input();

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
        let input = reference_input();

        let expected = STRUCTURAL_FEATURES.into_iter().zip(REFERENCE_VALUES);

        assert!(input.entries().eq(expected));
    }

    #[test]
    fn entries_support_reverse_iteration() {
        let input = reference_input();

        let mut entries = input.entries();

        assert_eq!(
            entries.next_back(),
            Some((CanonicalFeature::AstOperatorCosine, 1.0,)),
        );

        assert_eq!(entries.len(), 10);
    }

    #[test]
    fn owned_into_iterator_preserves_values() {
        let input = reference_input();

        assert!(input.into_iter().eq(REFERENCE_VALUES));
    }

    #[test]
    fn borrowed_into_iterator_preserves_values() {
        let input = reference_input();

        assert!((&input).into_iter().copied().eq(REFERENCE_VALUES));
    }

    // ------------------------------------------------------------
    // Standard conversion traits
    // ------------------------------------------------------------

    #[test]
    fn try_from_array_preserves_numerical_values() {
        let input = StructuralInput::try_from(REFERENCE_VALUES).unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES);
    }

    #[test]
    fn try_from_slice_preserves_numerical_values() {
        let input =
            StructuralInput::try_from(REFERENCE_VALUES.as_slice()).unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES);
    }

    #[test]
    fn try_from_rejects_invalid_numerical_values() {
        let mut values = REFERENCE_VALUES;

        values[0] = f64::NAN;

        assert!(StructuralInput::try_from(values).is_err());
    }

    #[test]
    fn array_conversion_preserves_values() {
        let input = reference_input();

        let values: StructuralVector = input.into();

        assert_eq!(values, REFERENCE_VALUES);
    }

    #[test]
    fn as_ref_returns_canonical_slice() {
        let input = reference_input();

        assert_eq!(input.as_ref(), REFERENCE_VALUES.as_slice(),);
    }

    // ------------------------------------------------------------
    // Upstream feature adaptation
    // ------------------------------------------------------------

    #[test]
    fn upstream_features_are_adapted_without_modification() {
        let features =
            extract_features(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

        let input = StructuralInput::from_features(&features).unwrap();

        assert_eq!(input.as_slice(), features.as_array().as_slice(),);
    }

    #[test]
    fn upstream_feature_adaptation_preserves_numerical_bits() {
        let features =
            extract_features(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        let input = StructuralInput::from_features(&features).unwrap();

        assert_eq!(
            input.into_array().map(f64::to_bits),
            features.as_array().map(f64::to_bits),
        );
    }

    #[test]
    fn borrowed_upstream_conversion_preserves_values() {
        let features =
            extract_features(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

        let input = StructuralInput::try_from(&features).unwrap();

        assert_eq!(input.as_slice(), features.as_array().as_slice(),);
    }

    #[test]
    fn owned_upstream_conversion_preserves_values() {
        let features =
            extract_features(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

        let expected = *features.as_array();

        let input = StructuralInput::try_from(features).unwrap();

        assert_eq!(input.into_array(), expected);
    }

    #[test]
    fn public_feature_adapter_matches_direct_constructor() {
        let features =
            extract_features(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        let expected = StructuralInput::from_features(&features).unwrap();

        let actual = represent_structural_from_features(&features).unwrap();

        assert_eq!(actual, expected);
    }

    // ------------------------------------------------------------
    // Structural extraction fixtures
    // ------------------------------------------------------------

    #[test]
    fn identical_valid_sources_preserve_node_similarity() {
        let input =
            represent_structural(FIRST_FUNCTION, FIRST_FUNCTION).unwrap();

        let cosine =
            input.try_feature(CanonicalFeature::AstNodeCosine).unwrap();

        assert!((cosine - 1.0).abs() <= FEATURE_PARITY_TOLERANCE);

        assert_eq!(input.feature(CanonicalFeature::AstNodeJaccard), Some(1.0),);
    }

    #[test]
    fn identical_valid_sources_preserve_zero_distances() {
        let input =
            represent_structural(FIRST_FUNCTION, FIRST_FUNCTION).unwrap();

        assert_eq!(
            input.feature(CanonicalFeature::AstNodeDifference),
            Some(0.0),
        );

        assert_eq!(
            input.feature(CanonicalFeature::AstMaxDepthDifference,),
            Some(0.0),
        );
    }

    #[test]
    fn identifier_renaming_preserves_node_type_similarity() {
        let input =
            represent_structural(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

        let value = input.try_feature(CanonicalFeature::AstNodeCosine).unwrap();

        assert!((value - 1.0).abs() <= FEATURE_PARITY_TOLERANCE);
    }

    #[test]
    fn identifier_renaming_preserves_node_count() {
        let input =
            represent_structural(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

        assert_eq!(
            input.feature(CanonicalFeature::AstNodeDifference),
            Some(0.0),
        );
    }

    #[test]
    fn identifier_renaming_preserves_maximum_depth() {
        let input =
            represent_structural(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

        assert_eq!(
            input.feature(CanonicalFeature::AstMaxDepthDifference,),
            Some(0.0),
        );
    }

    #[test]
    fn different_operators_preserve_valid_numerical_domain() {
        let input =
            represent_structural(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        for value in input {
            assert!(value.is_finite());
            assert!((0.0..=1.0).contains(&value));
        }
    }

    #[test]
    fn changed_ast_size_produces_nonzero_node_difference() {
        let input =
            represent_structural("x = 1", "x = 1\ny = 2\nz = 3").unwrap();

        let difference = input
            .try_feature(CanonicalFeature::AstNodeDifference)
            .unwrap();

        assert!(difference > 0.0);
    }

    #[test]
    fn distance_features_are_not_inverted() {
        let input =
            represent_structural(FIRST_FUNCTION, FIRST_FUNCTION).unwrap();

        for feature in STRUCTURAL_FEATURES {
            if feature.is_distance() {
                assert_eq!(input.feature(feature), Some(0.0),);
            }
        }
    }

    // ------------------------------------------------------------
    // Canonical extraction parity
    // ------------------------------------------------------------

    #[test]
    fn adapter_matches_upstream_extraction_bitwise() {
        let expected =
            extract_features(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        let actual =
            represent_structural(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        assert_eq!(
            actual.into_array().map(f64::to_bits),
            expected.as_array().map(f64::to_bits),
        );
    }

    #[test]
    fn source_constructor_matches_public_interface() {
        let expected =
            represent_structural(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

        let actual =
            StructuralInput::from_sources(FIRST_FUNCTION, RENAMED_FUNCTION)
                .unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn byte_extraction_matches_text_extraction() {
        let first = "café = 42";
        let second = "π = 99";

        let expected = represent_structural(first, second).unwrap();

        let actual =
            represent_structural_bytes(first.as_bytes(), second.as_bytes())
                .unwrap();

        assert_eq!(
            actual.into_array().map(f64::to_bits),
            expected.into_array().map(f64::to_bits),
        );
    }

    #[test]
    fn byte_constructor_matches_public_interface() {
        let first = FIRST_FUNCTION.as_bytes();
        let second = RENAMED_FUNCTION.as_bytes();

        let expected = represent_structural_bytes(first, second).unwrap();

        let actual = StructuralInput::from_source_bytes(first, second).unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn all_extraction_paths_preserve_upstream_values() {
        let fixtures = [
            "pass",
            "x = 1",
            "x = y + z",
            "café = 42",
            "def f(x):\n    return x * x",
            "if x:\n    y = 1\nelse:\n    y = 2",
            "for x in items:\n    print(x)",
            "while x:\n    x -= 1",
        ];

        for first in fixtures {
            for second in fixtures {
                let upstream = extract_features(first, second).unwrap();

                let expected = upstream.as_array().map(f64::to_bits);

                let text = represent_structural(first, second).unwrap();

                let bytes = represent_structural_bytes(
                    first.as_bytes(),
                    second.as_bytes(),
                )
                .unwrap();

                let adapted =
                    represent_structural_from_features(&upstream).unwrap();

                assert_eq!(text.into_array().map(f64::to_bits), expected,);

                assert_eq!(bytes.into_array().map(f64::to_bits), expected,);

                assert_eq!(adapted.into_array().map(f64::to_bits), expected,);
            }
        }
    }

    // ------------------------------------------------------------
    // Source validation and parser failure propagation
    // ------------------------------------------------------------

    #[test]
    fn invalid_first_utf8_source_is_rejected() {
        let error = represent_structural_bytes(&[0xFF], b"pass").unwrap_err();

        assert!(error.is_extraction_error());
        assert!(error.structural_error().is_some());
        assert!(error.source().is_some());
    }

    #[test]
    fn invalid_second_utf8_source_is_rejected() {
        let error = represent_structural_bytes(b"pass", &[0xFF]).unwrap_err();

        assert!(error.is_extraction_error());
    }

    #[test]
    fn invalid_first_python_source_is_rejected() {
        let error = represent_structural("def (:", "pass").unwrap_err();

        assert!(error.is_extraction_error());
    }

    #[test]
    fn invalid_second_python_source_is_rejected() {
        let error = represent_structural("pass", "def (:").unwrap_err();

        assert!(error.is_extraction_error());
    }

    #[test]
    fn invalid_indentation_is_rejected() {
        let source = "if x:\ny = 1";

        assert!(represent_structural(source, "pass").is_err());
    }

    #[test]
    fn unclosed_expression_is_rejected() {
        assert!(represent_structural("x = (", "pass").is_err());
    }

    #[test]
    fn empty_source_is_rejected() {
        assert!(represent_structural("", "pass").is_err());
    }

    #[test]
    fn empty_second_source_is_rejected() {
        assert!(represent_structural("pass", "").is_err());
    }

    #[test]
    fn oversized_first_source_is_rejected() {
        let source = "x".repeat(65_537);

        assert!(represent_structural(&source, "pass").is_err());
    }

    #[test]
    fn oversized_second_source_is_rejected() {
        let source = "x".repeat(65_537);

        assert!(represent_structural("pass", &source).is_err());
    }

    #[test]
    fn structural_failures_use_stable_representation_code() {
        let error = represent_structural("def (:", "pass").unwrap_err();

        assert_eq!(error.code(), crate::error::STRUCTURAL_ERROR_CODE,);
    }

    #[test]
    fn structural_failures_preserve_upstream_error_source() {
        let error = represent_structural("def (:", "pass").unwrap_err();

        assert!(error.structural_error().is_some());
        assert!(error.source().is_some());
    }

    #[test]
    fn structural_failure_diagnostics_redact_source_text() {
        let source = "private_structural_identifier = (";

        let error = represent_structural(source, "pass").unwrap_err();

        assert!(!error.to_string().contains("private_structural_identifier",));

        assert!(
            !format!("{error:?}").contains("private_structural_identifier",)
        );
    }

    #[test]
    fn parser_failures_do_not_produce_zero_vectors() {
        let result = represent_structural("def (:", "pass");

        assert!(result.is_err());
    }

    // ------------------------------------------------------------
    // Pair symmetry
    // ------------------------------------------------------------

    #[test]
    fn structural_source_pair_reversal_preserves_features() {
        let fixtures = [
            "pass",
            "x = 1",
            "x = y + z",
            FIRST_FUNCTION,
            RENAMED_FUNCTION,
            DIFFERENT_FUNCTION,
            "if x:\n    y = 1",
        ];

        for first in fixtures {
            for second in fixtures {
                let forward = represent_structural(first, second).unwrap();

                let reverse = represent_structural(second, first).unwrap();

                assert_vector_close(&forward, reverse.into_array());
            }
        }
    }

    #[test]
    fn repeated_extraction_is_bitwise_deterministic() {
        let expected = represent_structural(FIRST_FUNCTION, DIFFERENT_FUNCTION)
            .unwrap()
            .into_array()
            .map(f64::to_bits);

        for _ in 0..32 {
            let actual =
                represent_structural(FIRST_FUNCTION, DIFFERENT_FUNCTION)
                    .unwrap()
                    .into_array()
                    .map(f64::to_bits);

            assert_eq!(actual, expected);
        }
    }

    // ------------------------------------------------------------
    // Ownership and lifetime independence
    // ------------------------------------------------------------

    #[test]
    fn structural_input_outlives_original_source_buffers() {
        let input = {
            let first = String::from(FIRST_FUNCTION);
            let second = String::from(RENAMED_FUNCTION);

            represent_structural(&first, &second).unwrap()
        };

        assert_eq!(input.len(), 11);
    }

    #[test]
    fn structural_input_outlives_upstream_features() {
        let input = {
            let features =
                extract_features(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

            StructuralInput::from_features(&features).unwrap()
        };

        assert_eq!(input.len(), 11);
    }

    #[test]
    fn structural_input_outlives_borrowed_numerical_slice() {
        let input = {
            let values = vec![0.5; 11];

            StructuralInput::try_from_slice(&values).unwrap()
        };

        assert_eq!(input.into_array(), [0.5; 11]);
    }

    #[test]
    fn copied_inputs_preserve_values() {
        let original = reference_input();

        let copied = original;

        assert_eq!(original, copied);
    }

    // ------------------------------------------------------------
    // Native memory layout
    // ------------------------------------------------------------

    #[test]
    fn structural_input_has_exact_payload_size() {
        assert_eq!(
            core::mem::size_of::<StructuralInput>(),
            STRUCTURAL_PAYLOAD_BYTES,
        );
    }

    #[test]
    fn structural_input_has_no_additional_storage() {
        assert_eq!(
            core::mem::size_of::<StructuralInput>(),
            core::mem::size_of::<StructuralVector>(),
        );
    }

    #[test]
    fn structural_input_preserves_f64_alignment() {
        assert_eq!(
            core::mem::align_of::<StructuralInput>(),
            core::mem::align_of::<f64>(),
        );
    }

    // ------------------------------------------------------------
    // Thread safety
    // ------------------------------------------------------------

    #[test]
    fn structural_input_supports_copy_send_and_sync() {
        fn assert_traits<T: Copy + Send + Sync>() {}

        assert_traits::<StructuralInput>();
    }

    #[test]
    fn independent_threads_produce_equal_inputs() {
        std::thread::scope(|scope| {
            let first = scope.spawn(|| {
                represent_structural(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap()
            });

            let second = scope.spawn(|| {
                represent_structural(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap()
            });

            assert_eq!(first.join().unwrap(), second.join().unwrap(),);
        });
    }

    // ------------------------------------------------------------
    // Diagnostic behavior
    // ------------------------------------------------------------

    #[test]
    fn debug_reports_structural_feature_names() {
        let input = reference_input();

        let diagnostic = format!("{input:?}");

        assert!(diagnostic.contains("StructuralInput"));

        for feature in STRUCTURAL_FEATURES {
            assert!(diagnostic.contains(feature.name()));
        }
    }

    #[test]
    fn debug_does_not_retain_original_source_text() {
        let source = "private_structural_identifier = 1";

        let input = represent_structural(source, "x = 1").unwrap();

        assert!(!format!("{input:?}").contains(source));
    }

    #[test]
    fn alternate_debug_preserves_representation_identity() {
        let input = reference_input();

        let diagnostic = format!("{input:#?}");

        assert!(diagnostic.contains("StructuralInput"));

        assert!(diagnostic.contains("ast_node_cosine"));
        assert!(diagnostic.contains("ast_operator_cosine"));
    }
}
