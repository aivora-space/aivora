//! Canonical hybrid numerical model inputs.
//!
//! This module combines canonical lexical and structural feature
//! representations into a single immutable numerical model input.
//!
//! # Architectural Responsibilities
//!
//! - Construct validated hybrid numerical representations.
//! - Combine existing lexical and structural model inputs.
//! - Extract hybrid inputs from UTF-8 source pairs.
//! - Extract hybrid inputs from source byte pairs.
//! - Adapt precomputed canonical feature representations.
//! - Preserve canonical global feature ordering.
//! - Expose contiguous numerical storage.
//! - Recover independent lexical and structural components.
//! - Propagate upstream extraction and validation failures.
//!
//! # Experimental Scope
//!
//! Hybrid numerical inputs are consumed by experiments E07,
//! E08 and E09.
//!
//! These experiments evaluate logistic regression, gradient
//! boosting and multilayer perceptron architectures using
//! identical handcrafted numerical representations.
//!
//! # Canonical Layout
//!
//! The hybrid representation contains twenty-two binary64
//! numerical values in the following order:
//!
//! | Local indices | Global features | Origin     |
//! |---------------|-----------------|------------|
//! | 0 through 10  | F01 through F11 | Lexical    |
//! | 11 through 21 | F12 through F22 | Structural |
//!
//! Lexical and structural values retain their original numerical
//! orientations and canonical extraction semantics.
//!
//! No feature rescaling, inversion, standardization or learned
//! numerical transformation is performed by this module.
//!
//! # Numerical Contract
//!
//! Every hybrid input contains exactly twenty-two finite
//! numerical values within the inclusive interval [0, 1].
//!
//! Arbitrary numerical representations are validated before
//! construction.
//!
//! Already validated lexical and structural model inputs may
//! be combined without repeating numerical validation.
//!
//! # Ownership
//!
//! Hybrid inputs own their complete numerical payload.
//!
//! No references to original source buffers, lexical profiles,
//! parser representations or structural trees are retained.
//!
//! # Memory Layout
//!
//! The numerical payload occupies exactly 176 bytes.
//!
//! The representation uses contiguous fixed-dimensional storage
//! and does not require heap allocation.
//!
//! This payload measurement excludes intermediate extraction
//! allocations, process memory, model parameters and executable
//! distribution size.
//!
//! # Extraction Policy
//!
//! Source-oriented extraction executes the lexical route first,
//! followed by the structural route.
//!
//! Extraction terminates at the first encountered failure.
//!
//! A structural failure does not produce a partially initialized
//! hybrid representation.
//!
//! Source-oriented extraction does not consult an implicit cache.
//!
//! # Conditional Compilation
//!
//! This module is available when the `hybrid` Cargo feature
//! is enabled.
//!
//! The hybrid feature transitively enables the lexical and
//! structural representation dependencies.
//!
//! # Scientific Boundaries
//!
//! Hybrid representations are numerical model inputs rather
//! than predictive classifications.
//!
//! A numerically valid representation does not establish
//! semantic equivalence, plagiarism or experimental eligibility.
//!
//! Component-based construction does not independently establish
//! that both components originate from the same source-code pair.
//!
//! Callers constructing hybrid inputs from precomputed components
//! are responsible for preserving source-pair provenance.

use core::fmt;

use crate::error::{
    RepresentationError, RepresentationResult, validate_feature_count,
    validate_feature_membership, validate_feature_values,
};

use crate::lexical::{
    LexicalInput, represent_lexical, represent_lexical_bytes,
};

use crate::schema::{
    CanonicalFeature, FEATURES, HYBRID_FEATURE_COUNT, HYBRID_PAYLOAD_BYTES,
    HybridVector, LEXICAL_FEATURE_COUNT, LEXICAL_PAYLOAD_BYTES, LexicalVector,
    RepresentationKind, STRUCTURAL_FEATURE_COUNT, STRUCTURAL_FEATURE_OFFSET,
    STRUCTURAL_PAYLOAD_BYTES, StructuralVector,
};

use crate::structural::{
    StructuralInput, represent_structural, represent_structural_bytes,
};

// ================================================================
// Canonical hybrid model input
// ================================================================

/// Immutable, validated hybrid numerical model input.
///
/// The representation contains the complete canonical numerical
/// feature sequence F01 through F22.
///
/// The first eleven values originate from lexical analysis.
///
/// The remaining eleven values originate from structural analysis.
///
/// # Numerical Validity
///
/// Public numerical constructors validate dimensionality and
/// numerical domain membership.
///
/// Component-based construction preserves the validated numerical
/// invariants of its constituent model inputs.
///
/// # Ownership
///
/// The complete numerical representation is owned by this type.
///
/// Mutable access to the internal numerical array is not exposed.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::{
///     CanonicalFeature,
///     HybridInput,
/// };
///
/// let input = HybridInput::try_new([0.5; 22]).unwrap();
///
/// assert_eq!(input.len(), 22);
/// assert_eq!(input.payload_bytes(), 176);
///
/// assert_eq!(
///     input.feature(CanonicalFeature::TokenCosine),
///     Some(0.5),
/// );
///
/// assert_eq!(
///     input.feature(CanonicalFeature::AstNodeCosine),
///     Some(0.5),
/// );
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq)]
pub struct HybridInput {
    values: HybridVector,
}

// ================================================================
// Numerical construction
// ================================================================

impl HybridInput {
    /// Constructs a validated hybrid numerical input.
    ///
    /// Values must follow canonical F01 through F22 ordering.
    ///
    /// Numerical values are preserved without modification.
    ///
    /// # Errors
    ///
    /// Returns the first invalid canonical numerical feature.
    pub fn try_new(values: HybridVector) -> RepresentationResult<Self> {
        validate_feature_values(RepresentationKind::Hybrid, &values)?;

        Ok(Self { values })
    }

    /// Constructs a hybrid input from a borrowed numerical slice.
    ///
    /// Dimensionality is checked before individual values.
    ///
    /// The resulting representation owns its numerical payload.
    ///
    /// # Errors
    ///
    /// Returns a dimensionality or numerical validation error.
    pub fn try_from_slice(values: &[f64]) -> RepresentationResult<Self> {
        validate_feature_count(RepresentationKind::Hybrid, values.len())?;

        let mut array = [0.0; HYBRID_FEATURE_COUNT];

        array.copy_from_slice(values);

        Self::try_new(array)
    }

    /// Combines validated lexical and structural model inputs.
    ///
    /// Lexical values occupy the canonical prefix.
    ///
    /// Structural values occupy the canonical suffix.
    ///
    /// Numerical values are copied into contiguous fixed-size
    /// storage without additional validation or heap allocation.
    ///
    /// Both supplied inputs must originate from the same source
    /// pair when used for experimental evaluation.
    ///
    /// This constructor does not independently verify provenance.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_representation::{
    ///     HybridInput,
    ///     LexicalInput,
    ///     StructuralInput,
    /// };
    ///
    /// let lexical = LexicalInput::try_new([0.25; 11]).unwrap();
    ///
    /// let structural =
    ///     StructuralInput::try_new([0.75; 11]).unwrap();
    ///
    /// let hybrid = HybridInput::from_components(
    ///     lexical,
    ///     structural,
    /// );
    ///
    /// assert_eq!(hybrid.lexical_slice(), &[0.25; 11]);
    /// assert_eq!(hybrid.structural_slice(), &[0.75; 11]);
    /// ```
    #[must_use]
    pub fn from_components(
        lexical: LexicalInput,
        structural: StructuralInput,
    ) -> Self {
        let mut values = [0.0; HYBRID_FEATURE_COUNT];

        values[..STRUCTURAL_FEATURE_OFFSET].copy_from_slice(lexical.as_slice());

        values[STRUCTURAL_FEATURE_OFFSET..]
            .copy_from_slice(structural.as_slice());

        Self { values }
    }

    /// Combines arbitrary lexical and structural numerical arrays.
    ///
    /// Both components are validated through the global hybrid
    /// numerical contract.
    ///
    /// Validation follows canonical global feature ordering.
    ///
    /// # Errors
    ///
    /// Returns the first invalid canonical numerical feature.
    pub fn try_from_arrays(
        lexical: LexicalVector,
        structural: StructuralVector,
    ) -> RepresentationResult<Self> {
        let mut values = [0.0; HYBRID_FEATURE_COUNT];

        values[..STRUCTURAL_FEATURE_OFFSET].copy_from_slice(&lexical);

        values[STRUCTURAL_FEATURE_OFFSET..].copy_from_slice(&structural);

        Self::try_new(values)
    }

    /// Combines arbitrary lexical and structural numerical slices.
    ///
    /// Both component dimensions are validated before individual
    /// numerical values are examined.
    ///
    /// Component dimensionality errors are reported using their
    /// corresponding representation identities.
    ///
    /// # Errors
    ///
    /// Returns a component dimensionality error or the first
    /// invalid canonical numerical feature.
    pub fn try_from_component_slices(
        lexical: &[f64],
        structural: &[f64],
    ) -> RepresentationResult<Self> {
        validate_feature_count(RepresentationKind::Lexical, lexical.len())?;

        validate_feature_count(
            RepresentationKind::Structural,
            structural.len(),
        )?;

        let mut values = [0.0; HYBRID_FEATURE_COUNT];

        values[..STRUCTURAL_FEATURE_OFFSET].copy_from_slice(lexical);

        values[STRUCTURAL_FEATURE_OFFSET..].copy_from_slice(structural);

        Self::try_new(values)
    }
}

// ================================================================
// Source-oriented construction
// ================================================================

impl HybridInput {
    /// Extracts a hybrid model input from two UTF-8 fragments.
    ///
    /// The lexical extraction route executes first.
    ///
    /// Structural extraction begins only after successful
    /// lexical extraction.
    ///
    /// No implicit profile or tree cache is consulted.
    ///
    /// # Errors
    ///
    /// Propagates the first recoverable lexical or structural
    /// extraction failure.
    pub fn from_sources(
        first: &str,
        second: &str,
    ) -> RepresentationResult<Self> {
        let lexical = represent_lexical(first, second)?;

        let structural = represent_structural(first, second)?;

        Ok(Self::from_components(lexical, structural))
    }

    /// Extracts a hybrid model input from two source byte buffers.
    ///
    /// Invalid UTF-8 is rejected rather than repaired.
    ///
    /// Invalid structural inputs are rejected rather than replaced
    /// with fabricated structural feature values.
    ///
    /// # Errors
    ///
    /// Propagates the first recoverable source validation,
    /// lexical extraction or structural extraction failure.
    pub fn from_source_bytes(
        first: &[u8],
        second: &[u8],
    ) -> RepresentationResult<Self> {
        let lexical = represent_lexical_bytes(first, second)?;

        let structural = represent_structural_bytes(first, second)?;

        Ok(Self::from_components(lexical, structural))
    }
}

// ================================================================
// Representation metadata
// ================================================================

impl HybridInput {
    /// Returns the canonical hybrid representation identity.
    #[must_use]
    pub const fn kind(&self) -> RepresentationKind {
        RepresentationKind::Hybrid
    }

    /// Returns the canonical numerical dimension.
    #[must_use]
    pub const fn len(&self) -> usize {
        HYBRID_FEATURE_COUNT
    }

    /// Returns whether the representation is dimensionally empty.
    ///
    /// This always returns false because the numerical dimension
    /// is fixed at twenty-two values.
    ///
    /// An all-zero vector is not dimensionally empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        false
    }

    /// Returns the complete numerical payload size in bytes.
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        HYBRID_PAYLOAD_BYTES
    }

    /// Returns the canonical lexical numerical dimension.
    #[must_use]
    pub const fn lexical_len(&self) -> usize {
        LEXICAL_FEATURE_COUNT
    }

    /// Returns the canonical structural numerical dimension.
    #[must_use]
    pub const fn structural_len(&self) -> usize {
        STRUCTURAL_FEATURE_COUNT
    }

    /// Returns canonical global feature identities.
    ///
    /// Feature identities follow F01 through F22 ordering.
    #[must_use]
    pub fn feature_ids(&self) -> &'static [CanonicalFeature] {
        crate::schema::features_for(RepresentationKind::Hybrid)
    }
}

// ================================================================
// Immutable numerical access
// ================================================================

impl HybridInput {
    /// Returns the complete fixed-dimensional numerical array.
    #[must_use]
    pub const fn as_array(&self) -> &HybridVector {
        &self.values
    }

    /// Returns the complete numerical payload as a borrowed slice.
    #[must_use]
    pub const fn as_slice(&self) -> &[f64] {
        &self.values
    }

    /// Consumes the representation and returns its numerical array.
    #[must_use]
    pub const fn into_array(self) -> HybridVector {
        self.values
    }

    /// Returns a feature value using its zero-based global index.
    ///
    /// Out-of-range indices return `None`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<f64> {
        self.values.get(index).copied()
    }

    /// Returns a value associated with a canonical feature.
    ///
    /// Every currently defined canonical numerical feature belongs
    /// to the hybrid representation.
    ///
    /// The optional return contract remains consistent with the
    /// independent lexical and structural model input types.
    #[must_use]
    pub fn feature(&self, feature: CanonicalFeature) -> Option<f64> {
        feature
            .index_in(RepresentationKind::Hybrid)
            .and_then(|index| self.get(index))
    }

    /// Returns a canonical feature or a membership error.
    ///
    /// # Errors
    ///
    /// Returns a feature membership error if the requested
    /// identity is absent from the hybrid representation.
    ///
    /// All currently defined canonical features are supported.
    pub fn try_feature(
        &self,
        feature: CanonicalFeature,
    ) -> RepresentationResult<f64> {
        let index =
            validate_feature_membership(RepresentationKind::Hybrid, feature)?;

        Ok(self.values[index])
    }

    /// Iterates over borrowed values in canonical global order.
    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = &f64> + DoubleEndedIterator + '_ {
        self.values.iter()
    }

    /// Iterates over canonical feature identities and values.
    pub fn entries(
        &self,
    ) -> impl ExactSizeIterator<Item = (CanonicalFeature, f64)>
    + DoubleEndedIterator
    + '_ {
        self.feature_ids()
            .iter()
            .copied()
            .zip(self.values.iter().copied())
    }
}

// ================================================================
// Component access
// ================================================================

impl HybridInput {
    /// Returns the lexical prefix as a borrowed numerical slice.
    ///
    /// No numerical copying, allocation or validation is performed.
    #[must_use]
    pub fn lexical_slice(&self) -> &[f64] {
        &self.values[..STRUCTURAL_FEATURE_OFFSET]
    }

    /// Returns the structural suffix as a borrowed numerical slice.
    ///
    /// No numerical copying, allocation or validation is performed.
    #[must_use]
    pub fn structural_slice(&self) -> &[f64] {
        &self.values[STRUCTURAL_FEATURE_OFFSET..]
    }

    /// Returns an owned lexical numerical array.
    ///
    /// Numerical contents are copied without modification.
    #[must_use]
    pub fn lexical_array(&self) -> LexicalVector {
        let mut values = [0.0; LEXICAL_FEATURE_COUNT];

        values.copy_from_slice(self.lexical_slice());

        values
    }

    /// Returns an owned structural numerical array.
    ///
    /// Numerical contents are copied without modification.
    #[must_use]
    pub fn structural_array(&self) -> StructuralVector {
        let mut values = [0.0; STRUCTURAL_FEATURE_COUNT];

        values.copy_from_slice(self.structural_slice());

        values
    }

    /// Recovers an independently validated lexical model input.
    ///
    /// The lexical component is reconstructed from its canonical
    /// numerical prefix.
    ///
    /// # Errors
    ///
    /// Propagates component validation errors if encountered.
    ///
    /// Under the current invariant-preserving constructors,
    /// such failures are not expected.
    pub fn lexical_input(&self) -> RepresentationResult<LexicalInput> {
        LexicalInput::try_new(self.lexical_array())
    }

    /// Recovers an independently validated structural model input.
    ///
    /// The structural component is reconstructed from its
    /// canonical numerical suffix.
    ///
    /// # Errors
    ///
    /// Propagates component validation errors if encountered.
    ///
    /// Under the current invariant-preserving constructors,
    /// such failures are not expected.
    pub fn structural_input(&self) -> RepresentationResult<StructuralInput> {
        StructuralInput::try_new(self.structural_array())
    }

    /// Recovers both independent model input components.
    ///
    /// The resulting tuple contains the lexical input first and
    /// the structural input second.
    ///
    /// # Errors
    ///
    /// Propagates the first component validation failure.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_representation::{
    ///     HybridInput,
    ///     LexicalInput,
    ///     StructuralInput,
    /// };
    ///
    /// let lexical = LexicalInput::try_new([0.2; 11]).unwrap();
    ///
    /// let structural =
    ///     StructuralInput::try_new([0.8; 11]).unwrap();
    ///
    /// let input = HybridInput::from_components(
    ///     lexical,
    ///     structural,
    /// );
    ///
    /// let (left, right) = input.into_components().unwrap();
    ///
    /// assert_eq!(left, lexical);
    /// assert_eq!(right, structural);
    /// ```
    pub fn into_components(
        self,
    ) -> RepresentationResult<(LexicalInput, StructuralInput)> {
        let lexical = self.lexical_input()?;

        let structural = self.structural_input()?;

        Ok((lexical, structural))
    }
}

// ================================================================
// Standard trait integration
// ================================================================

impl AsRef<[f64]> for HybridInput {
    fn as_ref(&self) -> &[f64] {
        self.as_slice()
    }
}

impl TryFrom<HybridVector> for HybridInput {
    type Error = RepresentationError;

    fn try_from(values: HybridVector) -> Result<Self, Self::Error> {
        Self::try_new(values)
    }
}

impl TryFrom<&[f64]> for HybridInput {
    type Error = RepresentationError;

    fn try_from(values: &[f64]) -> Result<Self, Self::Error> {
        Self::try_from_slice(values)
    }
}

impl From<(LexicalInput, StructuralInput)> for HybridInput {
    fn from(components: (LexicalInput, StructuralInput)) -> Self {
        Self::from_components(components.0, components.1)
    }
}

impl TryFrom<(LexicalVector, StructuralVector)> for HybridInput {
    type Error = RepresentationError;

    fn try_from(
        components: (LexicalVector, StructuralVector),
    ) -> Result<Self, Self::Error> {
        Self::try_from_arrays(components.0, components.1)
    }
}

impl From<HybridInput> for HybridVector {
    fn from(input: HybridInput) -> Self {
        input.into_array()
    }
}

impl IntoIterator for HybridInput {
    type Item = f64;

    type IntoIter = core::array::IntoIter<f64, HYBRID_FEATURE_COUNT>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.into_iter()
    }
}

impl<'a> IntoIterator for &'a HybridInput {
    type Item = &'a f64;

    type IntoIter = core::slice::Iter<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

// ================================================================
// Diagnostic representation
// ================================================================

impl fmt::Debug for HybridInput {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let mut output = formatter.debug_struct("HybridInput");

        for (feature, value) in self.entries() {
            output.field(feature.name(), &value);
        }

        output.finish()
    }
}

// ================================================================
// Public extraction interface
// ================================================================

/// Extracts a canonical hybrid numerical model input.
///
/// This is the standard uncached hybrid source extraction route.
///
/// # Errors
///
/// Propagates recoverable lexical and structural extraction
/// failures.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::represent_hybrid;
///
/// let input = represent_hybrid(
///     "def f(x):\n    return x * x",
///     "def g(n):\n    return n * n",
/// ).unwrap();
///
/// assert_eq!(input.len(), 22);
/// assert_eq!(input.payload_bytes(), 176);
/// ```
pub fn represent_hybrid(
    first: &str,
    second: &str,
) -> RepresentationResult<HybridInput> {
    HybridInput::from_sources(first, second)
}

/// Extracts a canonical hybrid input from source byte buffers.
///
/// # Errors
///
/// Propagates the first recoverable source validation or
/// extraction failure.
pub fn represent_hybrid_bytes(
    first: &[u8],
    second: &[u8],
) -> RepresentationResult<HybridInput> {
    HybridInput::from_source_bytes(first, second)
}

/// Combines existing validated numerical model input components.
///
/// No tokenization, parsing or feature extraction is performed.
///
/// The caller must ensure that both components originate from
/// the same source pair when used for experimental evaluation.
#[must_use]
pub fn represent_hybrid_from_components(
    lexical: LexicalInput,
    structural: StructuralInput,
) -> HybridInput {
    HybridInput::from_components(lexical, structural)
}

// ================================================================
// Compile-time representation invariants
// ================================================================

const _: () = {
    assert!(LEXICAL_FEATURE_COUNT == 11);

    assert!(STRUCTURAL_FEATURE_COUNT == 11);

    assert!(HYBRID_FEATURE_COUNT == 22);

    assert!(
        HYBRID_FEATURE_COUNT
            == LEXICAL_FEATURE_COUNT + STRUCTURAL_FEATURE_COUNT
    );

    assert!(STRUCTURAL_FEATURE_OFFSET == LEXICAL_FEATURE_COUNT);

    assert!(FEATURES.len() == HYBRID_FEATURE_COUNT);

    assert!(
        HYBRID_PAYLOAD_BYTES
            == LEXICAL_PAYLOAD_BYTES + STRUCTURAL_PAYLOAD_BYTES
    );

    assert!(HYBRID_PAYLOAD_BYTES == 176);

    assert!(core::mem::size_of::<HybridInput>() == HYBRID_PAYLOAD_BYTES);

    assert!(
        core::mem::align_of::<HybridInput>() == core::mem::align_of::<f64>()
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
        FEATURE_PARITY_TOLERANCE, LEXICAL_FEATURES, STRUCTURAL_FEATURES,
    };

    // ------------------------------------------------------------
    // Shared analytical fixtures
    // ------------------------------------------------------------

    const FIRST_FUNCTION: &str = "def f(x):\n    return x * x";

    const RENAMED_FUNCTION: &str = "def g(n):\n    return n * n";

    const DIFFERENT_FUNCTION: &str = "def g(n):\n    return n + n";

    const LEXICAL_VALUES: LexicalVector = [
        0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10,
    ];

    const STRUCTURAL_VALUES: StructuralVector = [
        0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.60,
    ];

    const REFERENCE_VALUES: HybridVector = [
        0.00, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.50,
        0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57, 0.58, 0.59, 0.60,
    ];

    fn reference_input() -> HybridInput {
        HybridInput::try_new(REFERENCE_VALUES).unwrap()
    }

    fn reference_components() -> (LexicalInput, StructuralInput) {
        let lexical = LexicalInput::try_new(LEXICAL_VALUES).unwrap();

        let structural = StructuralInput::try_new(STRUCTURAL_VALUES).unwrap();

        (lexical, structural)
    }

    fn assert_vector_close(actual: &HybridInput, expected: HybridVector) {
        for ((feature, value), expected_value) in actual.entries().zip(expected)
        {
            assert!(
                (value - expected_value).abs() <= FEATURE_PARITY_TOLERANCE,
                "{}: expected {}, received {}",
                feature.id(),
                expected_value,
                value,
            );
        }
    }

    // ------------------------------------------------------------
    // Numerical construction
    // ------------------------------------------------------------

    #[test]
    fn valid_array_constructs_hybrid_input() {
        let input = reference_input();

        assert_eq!(input.into_array(), REFERENCE_VALUES,);
    }

    #[test]
    fn valid_slice_constructs_hybrid_input() {
        let input = HybridInput::try_from_slice(&REFERENCE_VALUES).unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES,);
    }

    #[test]
    fn zero_vector_is_valid() {
        let input = HybridInput::try_new([0.0; 22]).unwrap();

        assert_eq!(input.into_array(), [0.0; 22]);
    }

    #[test]
    fn one_vector_is_valid() {
        let input = HybridInput::try_new([1.0; 22]).unwrap();

        assert_eq!(input.into_array(), [1.0; 22]);
    }

    #[test]
    fn empty_slice_is_rejected() {
        let error = HybridInput::try_from_slice(&[]).unwrap_err();

        assert_eq!(error.feature_counts(), Some((22, 0)),);
    }

    #[test]
    fn lexical_dimension_is_not_a_hybrid_dimension() {
        let error = HybridInput::try_from_slice(&[0.0; 11]).unwrap_err();

        assert_eq!(error.feature_counts(), Some((22, 11)),);
    }

    #[test]
    fn short_slice_is_rejected() {
        let error = HybridInput::try_from_slice(&[0.0; 21]).unwrap_err();

        assert_eq!(error.feature_counts(), Some((22, 21)),);
    }

    #[test]
    fn long_slice_is_rejected() {
        let error = HybridInput::try_from_slice(&[0.0; 23]).unwrap_err();

        assert_eq!(error.feature_counts(), Some((22, 23)),);
    }

    #[test]
    fn numerical_dimensions_are_exhaustively_checked() {
        for length in 0..=128 {
            let values = vec![0.5; length];

            assert_eq!(
                HybridInput::try_from_slice(&values).is_ok(),
                length == HYBRID_FEATURE_COUNT,
            );
        }
    }

    #[test]
    fn dimension_validation_precedes_numeric_validation() {
        let error = HybridInput::try_from_slice(&[f64::NAN]).unwrap_err();

        assert!(matches!(
            error,
            RepresentationError::InvalidFeatureCount {
                representation: RepresentationKind::Hybrid,
                expected: 22,
                actual: 1,
            },
        ));
    }

    #[test]
    fn every_feature_accepts_valid_boundaries() {
        for feature in CanonicalFeature::iter() {
            for value in [0.0, -0.0, 0.5, 1.0] {
                let mut values = REFERENCE_VALUES;

                values[feature.index()] = value;

                assert!(HybridInput::try_new(values).is_ok());
            }
        }
    }

    #[test]
    fn every_feature_rejects_nonfinite_values() {
        for feature in CanonicalFeature::iter() {
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut values = REFERENCE_VALUES;

                values[feature.index()] = value;

                let error = HybridInput::try_new(values).unwrap_err();

                assert_eq!(error.feature(), Some(feature),);

                assert!(error.is_numerical_error());
            }
        }
    }

    #[test]
    fn every_feature_rejects_out_of_domain_values() {
        for feature in CanonicalFeature::iter() {
            for value in [-1.0, -0.1, -1e-13, 1.0 + 1e-13, 1.1, 2.0] {
                let mut values = REFERENCE_VALUES;

                values[feature.index()] = value;

                let error = HybridInput::try_new(values).unwrap_err();

                assert_eq!(error.feature(), Some(feature),);
            }
        }
    }

    #[test]
    fn first_invalid_feature_is_reported_globally() {
        let mut values = REFERENCE_VALUES;

        values[4] = f64::NAN;
        values[20] = -1.0;

        let error = HybridInput::try_new(values).unwrap_err();

        assert_eq!(error.feature(), Some(CanonicalFeature::BigramJaccard),);
    }

    #[test]
    fn structural_failure_preserves_global_feature_identity() {
        let mut values = REFERENCE_VALUES;

        values[11] = f64::NAN;

        let error = HybridInput::try_new(values).unwrap_err();

        assert_eq!(error.feature(), Some(CanonicalFeature::AstNodeCosine),);
    }

    #[test]
    fn negative_zero_is_preserved_bitwise() {
        let mut values = REFERENCE_VALUES;

        values[0] = -0.0;
        values[11] = -0.0;

        let input = HybridInput::try_new(values).unwrap();

        assert_eq!(
            input.into_array().map(f64::to_bits),
            values.map(f64::to_bits),
        );
    }

    // ------------------------------------------------------------
    // Component construction
    // ------------------------------------------------------------

    #[test]
    fn validated_components_construct_hybrid_input() {
        let (lexical, structural) = reference_components();

        let input = HybridInput::from_components(lexical, structural);

        assert_eq!(input.into_array(), REFERENCE_VALUES,);
    }

    #[test]
    fn component_arrays_construct_hybrid_input() {
        let input =
            HybridInput::try_from_arrays(LEXICAL_VALUES, STRUCTURAL_VALUES)
                .unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES,);
    }

    #[test]
    fn component_slices_construct_hybrid_input() {
        let input = HybridInput::try_from_component_slices(
            &LEXICAL_VALUES,
            &STRUCTURAL_VALUES,
        )
        .unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES,);
    }

    #[test]
    fn lexical_component_occupies_canonical_prefix() {
        let (lexical, structural) = reference_components();

        let input = HybridInput::from_components(lexical, structural);

        assert_eq!(&input.as_array()[..11], &LEXICAL_VALUES,);
    }

    #[test]
    fn structural_component_occupies_canonical_suffix() {
        let (lexical, structural) = reference_components();

        let input = HybridInput::from_components(lexical, structural);

        assert_eq!(&input.as_array()[11..], &STRUCTURAL_VALUES,);
    }

    #[test]
    fn component_combination_preserves_boundary_values() {
        let lexical = LexicalInput::try_new([0.25; 11]).unwrap();

        let structural = StructuralInput::try_new([0.75; 11]).unwrap();

        let input = HybridInput::from_components(lexical, structural);

        assert_eq!(input.get(10), Some(0.25));
        assert_eq!(input.get(11), Some(0.75));
    }

    #[test]
    fn component_combination_preserves_numeric_bits() {
        let mut lexical = LEXICAL_VALUES;
        let mut structural = STRUCTURAL_VALUES;

        lexical[0] = -0.0;
        structural[0] = -0.0;

        let first = LexicalInput::try_new(lexical).unwrap();

        let second = StructuralInput::try_new(structural).unwrap();

        let input = HybridInput::from_components(first, second);

        assert_eq!(
            input.lexical_array().map(f64::to_bits),
            lexical.map(f64::to_bits),
        );

        assert_eq!(
            input.structural_array().map(f64::to_bits),
            structural.map(f64::to_bits),
        );
    }

    #[test]
    fn invalid_lexical_array_is_rejected() {
        let mut lexical = LEXICAL_VALUES;

        lexical[0] = -1.0;

        let error = HybridInput::try_from_arrays(lexical, STRUCTURAL_VALUES)
            .unwrap_err();

        assert_eq!(error.feature(), Some(CanonicalFeature::TokenCosine),);
    }

    #[test]
    fn invalid_structural_array_is_rejected() {
        let mut structural = STRUCTURAL_VALUES;

        structural[0] = f64::NAN;

        let error = HybridInput::try_from_arrays(LEXICAL_VALUES, structural)
            .unwrap_err();

        assert_eq!(error.feature(), Some(CanonicalFeature::AstNodeCosine),);
    }

    #[test]
    fn lexical_validation_precedes_structural_validation() {
        let mut lexical = LEXICAL_VALUES;
        let mut structural = STRUCTURAL_VALUES;

        lexical[10] = -1.0;
        structural[0] = f64::NAN;

        let error =
            HybridInput::try_from_arrays(lexical, structural).unwrap_err();

        assert_eq!(error.feature(), Some(CanonicalFeature::LineDifference),);
    }

    #[test]
    fn invalid_lexical_component_dimension_is_rejected() {
        let error = HybridInput::try_from_component_slices(
            &[0.0; 10],
            &STRUCTURAL_VALUES,
        )
        .unwrap_err();

        assert_eq!(error.representation(), Some(RepresentationKind::Lexical),);

        assert_eq!(error.feature_counts(), Some((11, 10)),);
    }

    #[test]
    fn invalid_structural_component_dimension_is_rejected() {
        let error =
            HybridInput::try_from_component_slices(&LEXICAL_VALUES, &[0.0; 12])
                .unwrap_err();

        assert_eq!(
            error.representation(),
            Some(RepresentationKind::Structural),
        );

        assert_eq!(error.feature_counts(), Some((11, 12)),);
    }

    #[test]
    fn component_dimensions_precede_numerical_validation() {
        let error =
            HybridInput::try_from_component_slices(&[f64::NAN; 11], &[0.0; 10])
                .unwrap_err();

        assert_eq!(
            error.representation(),
            Some(RepresentationKind::Structural),
        );

        assert_eq!(error.feature_counts(), Some((11, 10)),);
    }

    #[test]
    fn component_dimension_validation_is_exhaustive() {
        for lexical_length in 0..=32 {
            for structural_length in 0..=32 {
                let lexical = vec![0.2; lexical_length];

                let structural = vec![0.8; structural_length];

                assert_eq!(
                    HybridInput::try_from_component_slices(
                        &lexical,
                        &structural,
                    )
                    .is_ok(),
                    lexical_length == LEXICAL_FEATURE_COUNT
                        && structural_length == STRUCTURAL_FEATURE_COUNT,
                );
            }
        }
    }

    #[test]
    fn public_component_constructor_matches_direct_constructor() {
        let (lexical, structural) = reference_components();

        let expected = HybridInput::from_components(lexical, structural);

        let actual = represent_hybrid_from_components(lexical, structural);

        assert_eq!(actual, expected);
    }

    // ------------------------------------------------------------
    // Canonical metadata
    // ------------------------------------------------------------

    #[test]
    fn hybrid_kind_is_canonical() {
        assert_eq!(reference_input().kind(), RepresentationKind::Hybrid,);
    }

    #[test]
    fn hybrid_dimension_is_twenty_two() {
        assert_eq!(reference_input().len(), 22);
    }

    #[test]
    fn hybrid_input_is_never_dimensionally_empty() {
        let input = HybridInput::try_new([0.0; 22]).unwrap();

        assert!(!input.is_empty());
    }

    #[test]
    fn hybrid_payload_is_one_hundred_seventy_six_bytes() {
        assert_eq!(reference_input().payload_bytes(), 176,);
    }

    #[test]
    fn lexical_dimension_is_eleven() {
        assert_eq!(reference_input().lexical_len(), 11,);
    }

    #[test]
    fn structural_dimension_is_eleven() {
        assert_eq!(reference_input().structural_len(), 11,);
    }

    #[test]
    fn component_dimensions_sum_to_hybrid_dimension() {
        let input = reference_input();

        assert_eq!(input.lexical_len() + input.structural_len(), input.len(),);
    }

    #[test]
    fn canonical_feature_identities_cover_all_features() {
        let input = reference_input();

        assert!(
            input
                .feature_ids()
                .iter()
                .copied()
                .eq(CanonicalFeature::iter())
        );
    }

    #[test]
    fn canonical_feature_boundaries_are_exact() {
        let input = reference_input();

        let features = input.feature_ids();

        assert_eq!(features[0].id(), "F01");
        assert_eq!(features[10].id(), "F11");
        assert_eq!(features[11].id(), "F12");
        assert_eq!(features[21].id(), "F22");
    }

    #[test]
    fn lexical_metadata_is_the_hybrid_prefix() {
        let input = reference_input();

        assert_eq!(&input.feature_ids()[..11], &LEXICAL_FEATURES,);
    }

    #[test]
    fn structural_metadata_is_the_hybrid_suffix() {
        let input = reference_input();

        assert_eq!(&input.feature_ids()[11..], &STRUCTURAL_FEATURES,);
    }

    // ------------------------------------------------------------
    // Immutable numerical access
    // ------------------------------------------------------------

    #[test]
    fn borrowed_array_preserves_canonical_order() {
        assert_eq!(reference_input().as_array(), &REFERENCE_VALUES,);
    }

    #[test]
    fn borrowed_slice_preserves_canonical_order() {
        assert_eq!(reference_input().as_slice(), REFERENCE_VALUES.as_slice(),);
    }

    #[test]
    fn all_global_indices_access_expected_values() {
        let input = reference_input();

        for (index, expected) in REFERENCE_VALUES.into_iter().enumerate() {
            assert_eq!(input.get(index), Some(expected),);
        }
    }

    #[test]
    fn out_of_range_indices_return_none() {
        let input = reference_input();

        assert_eq!(input.get(22), None);
        assert_eq!(input.get(23), None);
        assert_eq!(input.get(usize::MAX), None);
    }

    #[test]
    fn all_canonical_features_are_accessible() {
        let input = reference_input();

        for (feature, expected) in
            CanonicalFeature::iter().zip(REFERENCE_VALUES)
        {
            assert_eq!(input.feature(feature), Some(expected),);

            assert_eq!(input.try_feature(feature).unwrap(), expected,);
        }
    }

    #[test]
    fn first_structural_feature_uses_global_index_eleven() {
        let input = reference_input();

        assert_eq!(
            input.feature(CanonicalFeature::AstNodeCosine,),
            Some(REFERENCE_VALUES[11]),
        );
    }

    #[test]
    fn last_structural_feature_uses_global_index_twenty_one() {
        let input = reference_input();

        assert_eq!(
            input.feature(CanonicalFeature::AstOperatorCosine,),
            Some(REFERENCE_VALUES[21]),
        );
    }

    #[test]
    fn last_lexical_feature_uses_global_index_ten() {
        let input = reference_input();

        assert_eq!(
            input.feature(CanonicalFeature::LineDifference,),
            Some(REFERENCE_VALUES[10]),
        );
    }

    // ------------------------------------------------------------
    // Component access and recovery
    // ------------------------------------------------------------

    #[test]
    fn lexical_slice_preserves_all_lexical_values() {
        assert_eq!(reference_input().lexical_slice(), &LEXICAL_VALUES,);
    }

    #[test]
    fn structural_slice_preserves_all_structural_values() {
        assert_eq!(reference_input().structural_slice(), &STRUCTURAL_VALUES,);
    }

    #[test]
    fn lexical_array_preserves_all_lexical_values() {
        assert_eq!(reference_input().lexical_array(), LEXICAL_VALUES,);
    }

    #[test]
    fn structural_array_preserves_all_structural_values() {
        assert_eq!(reference_input().structural_array(), STRUCTURAL_VALUES,);
    }

    #[test]
    fn lexical_slice_borrows_original_numerical_storage() {
        let input = reference_input();

        assert_eq!(input.lexical_slice().as_ptr(), input.as_slice().as_ptr(),);
    }

    #[test]
    fn structural_slice_borrows_original_numerical_storage() {
        let input = reference_input();

        let expected = input.as_slice()[11..].as_ptr();

        assert_eq!(input.structural_slice().as_ptr(), expected,);
    }

    #[test]
    fn lexical_input_recovery_preserves_original_values() {
        let input = reference_input();

        let lexical = input.lexical_input().unwrap();

        assert_eq!(lexical.into_array(), LEXICAL_VALUES,);
    }

    #[test]
    fn structural_input_recovery_preserves_original_values() {
        let input = reference_input();

        let structural = input.structural_input().unwrap();

        assert_eq!(structural.into_array(), STRUCTURAL_VALUES,);
    }

    #[test]
    fn complete_component_round_trip_is_lossless() {
        let (lexical, structural) = reference_components();

        let input = HybridInput::from_components(lexical, structural);

        let recovered = input.into_components().unwrap();

        assert_eq!(recovered, (lexical, structural),);
    }

    #[test]
    fn splitting_and_recombining_preserves_hybrid_input() {
        let original = reference_input();

        let (lexical, structural) = original.into_components().unwrap();

        let reconstructed = HybridInput::from_components(lexical, structural);

        assert_eq!(original, reconstructed);
    }

    #[test]
    fn splitting_preserves_negative_zero() {
        let mut values = REFERENCE_VALUES;

        values[0] = -0.0;
        values[11] = -0.0;

        let input = HybridInput::try_new(values).unwrap();

        let (lexical, structural) = input.into_components().unwrap();

        assert_eq!(lexical.as_array()[0].to_bits(), (-0.0_f64).to_bits(),);

        assert_eq!(structural.as_array()[0].to_bits(), (-0.0_f64).to_bits(),);
    }

    #[test]
    fn every_component_value_survives_bitwise_round_trip() {
        let input = reference_input();

        let (lexical, structural) = input.into_components().unwrap();

        let recovered = HybridInput::from_components(lexical, structural);

        assert_eq!(
            recovered.into_array().map(f64::to_bits),
            input.into_array().map(f64::to_bits),
        );
    }

    // ------------------------------------------------------------
    // Iteration
    // ------------------------------------------------------------

    #[test]
    fn iterator_preserves_global_numerical_order() {
        let input = reference_input();

        assert!(input.iter().copied().eq(REFERENCE_VALUES));
    }

    #[test]
    fn iterator_reports_exact_cardinality() {
        let input = reference_input();

        let mut iterator = input.iter();

        assert_eq!(iterator.len(), 22);

        assert_eq!(iterator.next(), Some(&0.0));

        assert_eq!(iterator.len(), 21);
    }

    #[test]
    fn iterator_supports_reverse_traversal() {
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
    fn entries_preserve_feature_value_associations() {
        let input = reference_input();

        let expected = CanonicalFeature::iter().zip(REFERENCE_VALUES);

        assert!(input.entries().eq(expected));
    }

    #[test]
    fn entries_support_reverse_traversal() {
        let input = reference_input();

        let mut entries = input.entries();

        assert_eq!(
            entries.next_back(),
            Some((CanonicalFeature::AstOperatorCosine, 0.60,)),
        );

        assert_eq!(entries.len(), 21);
    }

    #[test]
    fn owned_into_iterator_preserves_numerical_order() {
        let input = reference_input();

        assert!(input.into_iter().eq(REFERENCE_VALUES));
    }

    #[test]
    fn borrowed_into_iterator_preserves_numerical_order() {
        let input = reference_input();

        assert!((&input).into_iter().copied().eq(REFERENCE_VALUES));
    }

    // ------------------------------------------------------------
    // Standard conversion traits
    // ------------------------------------------------------------

    #[test]
    fn try_from_array_preserves_values() {
        let input = HybridInput::try_from(REFERENCE_VALUES).unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES,);
    }

    #[test]
    fn try_from_slice_preserves_values() {
        let input = HybridInput::try_from(REFERENCE_VALUES.as_slice()).unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES,);
    }

    #[test]
    fn try_from_rejects_invalid_numerical_arrays() {
        let mut values = REFERENCE_VALUES;

        values[21] = f64::NAN;

        assert!(HybridInput::try_from(values).is_err());
    }

    #[test]
    fn component_tuple_conversion_preserves_values() {
        let components = reference_components();

        let input: HybridInput = components.into();

        assert_eq!(input.into_array(), REFERENCE_VALUES,);
    }

    #[test]
    fn numerical_array_tuple_conversion_preserves_values() {
        let input =
            HybridInput::try_from((LEXICAL_VALUES, STRUCTURAL_VALUES)).unwrap();

        assert_eq!(input.into_array(), REFERENCE_VALUES,);
    }

    #[test]
    fn numerical_array_tuple_rejects_invalid_values() {
        let invalid = [f64::NAN; 11];

        assert!(HybridInput::try_from((LEXICAL_VALUES, invalid,)).is_err());
    }

    #[test]
    fn array_conversion_preserves_values() {
        let input = reference_input();

        let values: HybridVector = input.into();

        assert_eq!(values, REFERENCE_VALUES);
    }

    #[test]
    fn as_ref_returns_contiguous_numerical_values() {
        let input = reference_input();

        assert_eq!(input.as_ref(), REFERENCE_VALUES.as_slice(),);
    }

    // ------------------------------------------------------------
    // Source extraction
    // ------------------------------------------------------------

    #[test]
    fn valid_source_pair_produces_hybrid_input() {
        let input = represent_hybrid(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

        assert_eq!(input.len(), 22);
        assert_eq!(input.payload_bytes(), 176);
    }

    #[test]
    fn source_constructor_matches_public_interface() {
        let expected =
            represent_hybrid(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

        let actual =
            HybridInput::from_sources(FIRST_FUNCTION, RENAMED_FUNCTION)
                .unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn byte_constructor_matches_public_interface() {
        let first = FIRST_FUNCTION.as_bytes();

        let second = RENAMED_FUNCTION.as_bytes();

        let expected = represent_hybrid_bytes(first, second).unwrap();

        let actual = HybridInput::from_source_bytes(first, second).unwrap();

        assert_eq!(actual, expected);
    }

    #[test]
    fn hybrid_extraction_preserves_lexical_prefix_bitwise() {
        let expected =
            represent_lexical(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        let actual =
            represent_hybrid(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        assert_eq!(
            actual.lexical_array().map(f64::to_bits),
            expected.into_array().map(f64::to_bits),
        );
    }

    #[test]
    fn hybrid_extraction_preserves_structural_suffix_bitwise() {
        let expected =
            represent_structural(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        let actual =
            represent_hybrid(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        assert_eq!(
            actual.structural_array().map(f64::to_bits),
            expected.into_array().map(f64::to_bits),
        );
    }

    #[test]
    fn hybrid_extraction_matches_independent_component_paths() {
        let lexical =
            represent_lexical(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        let structural =
            represent_structural(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        let expected = represent_hybrid_from_components(lexical, structural);

        let actual =
            represent_hybrid(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        assert_eq!(
            actual.into_array().map(f64::to_bits),
            expected.into_array().map(f64::to_bits),
        );
    }

    #[test]
    fn unicode_source_bytes_match_text_extraction() {
        let first = "café = 42";

        let second = "π = 99";

        let expected = represent_hybrid(first, second).unwrap();

        let actual =
            represent_hybrid_bytes(first.as_bytes(), second.as_bytes())
                .unwrap();

        assert_eq!(
            actual.into_array().map(f64::to_bits),
            expected.into_array().map(f64::to_bits),
        );
    }

    #[test]
    fn identical_valid_sources_preserve_zero_distances() {
        let input = represent_hybrid(FIRST_FUNCTION, FIRST_FUNCTION).unwrap();

        for feature in CanonicalFeature::iter() {
            if feature.is_distance() {
                assert_eq!(input.feature(feature), Some(0.0),);
            }
        }
    }

    #[test]
    fn identifier_renaming_preserves_normalized_token_similarity() {
        let input = represent_hybrid(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

        let similarity =
            input.try_feature(CanonicalFeature::TokenCosine).unwrap();

        assert!((similarity - 1.0).abs() <= FEATURE_PARITY_TOLERANCE);
    }

    #[test]
    fn identifier_renaming_preserves_node_similarity() {
        let input = represent_hybrid(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap();

        let similarity =
            input.try_feature(CanonicalFeature::AstNodeCosine).unwrap();

        assert!((similarity - 1.0).abs() <= FEATURE_PARITY_TOLERANCE);
    }

    #[test]
    fn all_extracted_values_remain_in_canonical_domain() {
        let input =
            represent_hybrid(FIRST_FUNCTION, DIFFERENT_FUNCTION).unwrap();

        for value in input {
            assert!(value.is_finite());

            assert!((0.0..=1.0).contains(&value));
        }
    }

    // ------------------------------------------------------------
    // Cross-route numerical parity
    // ------------------------------------------------------------

    #[test]
    fn all_extraction_paths_agree_across_valid_fixtures() {
        let fixtures = [
            "pass",
            "x = 1",
            "x = y + z",
            "café = 42",
            "π = 99",
            FIRST_FUNCTION,
            RENAMED_FUNCTION,
            DIFFERENT_FUNCTION,
            "if x:\n    y = 1\nelse:\n    y = 2",
            "for x in items:\n    print(x)",
            "while x:\n    x -= 1",
        ];

        for first in fixtures {
            for second in fixtures {
                let lexical = represent_lexical(first, second).unwrap();

                let structural = represent_structural(first, second).unwrap();

                let expected =
                    HybridInput::from_components(lexical, structural);

                let text = represent_hybrid(first, second).unwrap();

                let bytes =
                    represent_hybrid_bytes(first.as_bytes(), second.as_bytes())
                        .unwrap();

                assert_eq!(
                    text.into_array().map(f64::to_bits),
                    expected.into_array().map(f64::to_bits),
                );

                assert_eq!(
                    bytes.into_array().map(f64::to_bits),
                    expected.into_array().map(f64::to_bits),
                );
            }
        }
    }

    #[test]
    fn lexical_profile_reuse_preserves_hybrid_values() {
        let first = FIRST_FUNCTION;
        let second = DIFFERENT_FUNCTION;

        let first_profile = aivora_lexical::build_profile(first).unwrap();

        let second_profile = aivora_lexical::build_profile(second).unwrap();

        let lexical =
            LexicalInput::from_profiles(&first_profile, &second_profile)
                .unwrap();

        let structural = represent_structural(first, second).unwrap();

        let cached = HybridInput::from_components(lexical, structural);

        let uncached = represent_hybrid(first, second).unwrap();

        assert_eq!(
            cached.into_array().map(f64::to_bits),
            uncached.into_array().map(f64::to_bits),
        );
    }

    #[test]
    fn precomputed_ast_features_preserve_hybrid_values() {
        let first = FIRST_FUNCTION;
        let second = DIFFERENT_FUNCTION;

        let lexical = represent_lexical(first, second).unwrap();

        let ast_features = aivora_ast::extract_features(first, second).unwrap();

        let structural = StructuralInput::from_features(&ast_features).unwrap();

        let precomputed = HybridInput::from_components(lexical, structural);

        let uncached = represent_hybrid(first, second).unwrap();

        assert_eq!(
            precomputed.into_array().map(f64::to_bits),
            uncached.into_array().map(f64::to_bits),
        );
    }

    // ------------------------------------------------------------
    // Source validation and error propagation
    // ------------------------------------------------------------

    #[test]
    fn invalid_first_utf8_source_is_rejected() {
        let error = represent_hybrid_bytes(&[0xFF], b"pass").unwrap_err();

        assert!(error.is_extraction_error());
        assert!(error.is_input_error());
        assert!(error.lexical_error().is_some());
    }

    #[test]
    fn invalid_second_utf8_source_is_rejected() {
        let error = represent_hybrid_bytes(b"pass", &[0xFF]).unwrap_err();

        assert!(error.is_extraction_error());
        assert!(error.is_input_error());
    }

    #[test]
    fn invalid_first_python_source_is_rejected() {
        let error = represent_hybrid("def (:", "pass").unwrap_err();

        assert!(error.is_extraction_error());
        assert!(error.structural_error().is_some());
    }

    #[test]
    fn invalid_second_python_source_is_rejected() {
        let error = represent_hybrid("pass", "def (:").unwrap_err();

        assert!(error.is_extraction_error());
        assert!(error.structural_error().is_some());
    }

    #[test]
    fn lexically_valid_but_syntactically_invalid_source_is_rejected() {
        let invalid = "x +";

        assert!(represent_lexical(invalid, "pass").is_ok());

        assert!(represent_hybrid(invalid, "pass").is_err());
    }

    #[test]
    fn empty_first_source_is_rejected_by_structural_route() {
        let error = represent_hybrid("", "pass").unwrap_err();

        assert!(error.structural_error().is_some());
    }

    #[test]
    fn empty_second_source_is_rejected_by_structural_route() {
        let error = represent_hybrid("pass", "").unwrap_err();

        assert!(error.structural_error().is_some());
    }

    #[test]
    fn oversized_first_source_is_rejected() {
        let source = "x".repeat(65_537);

        let error = represent_hybrid(&source, "pass").unwrap_err();

        assert!(error.is_input_error());
        assert!(error.lexical_error().is_some());
    }

    #[test]
    fn oversized_second_source_is_rejected() {
        let source = "x".repeat(65_537);

        let error = represent_hybrid("pass", &source).unwrap_err();

        assert!(error.is_input_error());
    }

    #[test]
    fn maximum_source_size_is_accepted_for_valid_python() {
        let mut source = String::from("pass\n#");

        source.push_str(&"x".repeat(65_536 - source.len()));

        assert_eq!(source.len(), 65_536);

        let input = represent_hybrid(&source, "pass").unwrap();

        assert_eq!(input.len(), 22);
    }

    #[test]
    fn lexical_failure_precedes_structural_failure() {
        let error = represent_hybrid_bytes(b"def (:", &[0xFF]).unwrap_err();

        assert!(error.lexical_error().is_some());

        assert!(error.structural_error().is_none());
    }

    #[test]
    fn structural_failure_preserves_upstream_error() {
        let error = represent_hybrid("x = (", "pass").unwrap_err();

        assert_eq!(error.code(), crate::error::STRUCTURAL_ERROR_CODE,);

        assert!(error.source().is_some());
    }

    #[test]
    fn lexical_failure_preserves_upstream_error() {
        let error = represent_hybrid_bytes(&[0xFF], b"pass").unwrap_err();

        assert_eq!(error.code(), crate::error::LEXICAL_ERROR_CODE,);

        let lexical = error.lexical_error().unwrap();

        assert_eq!(lexical.lexer_error().unwrap().code(), "invalid_utf8",);
    }

    #[test]
    fn structural_failures_do_not_produce_partial_inputs() {
        let result = represent_hybrid("pass", "x = (");

        assert!(result.is_err());
    }

    #[test]
    fn error_diagnostics_do_not_expose_original_source() {
        let source = "private_hybrid_identifier = (";

        let error = represent_hybrid(source, "pass").unwrap_err();

        assert!(!error.to_string().contains("private_hybrid_identifier",));

        assert!(!format!("{error:?}").contains("private_hybrid_identifier",));
    }

    // ------------------------------------------------------------
    // Pair symmetry and deterministic execution
    // ------------------------------------------------------------

    #[test]
    fn pair_reversal_preserves_hybrid_values() {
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
                let forward = represent_hybrid(first, second).unwrap();

                let reverse = represent_hybrid(second, first).unwrap();

                assert_vector_close(&forward, reverse.into_array());
            }
        }
    }

    #[test]
    fn repeated_extraction_is_bitwise_deterministic() {
        let expected = represent_hybrid(FIRST_FUNCTION, DIFFERENT_FUNCTION)
            .unwrap()
            .into_array()
            .map(f64::to_bits);

        for _ in 0..32 {
            let actual = represent_hybrid(FIRST_FUNCTION, DIFFERENT_FUNCTION)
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
    fn hybrid_input_outlives_original_source_buffers() {
        let input = {
            let first = String::from(FIRST_FUNCTION);

            let second = String::from(RENAMED_FUNCTION);

            represent_hybrid(&first, &second).unwrap()
        };

        assert_eq!(input.len(), 22);
    }

    #[test]
    fn hybrid_input_outlives_borrowed_numerical_slice() {
        let input = {
            let values = vec![0.5; 22];

            HybridInput::try_from_slice(&values).unwrap()
        };

        assert_eq!(input.into_array(), [0.5; 22],);
    }

    #[test]
    fn hybrid_input_outlives_component_slices() {
        let input = {
            let lexical = vec![0.2; 11];

            let structural = vec![0.8; 11];

            HybridInput::try_from_component_slices(&lexical, &structural)
                .unwrap()
        };

        assert_eq!(input.lexical_slice(), &[0.2; 11],);

        assert_eq!(input.structural_slice(), &[0.8; 11],);
    }

    #[test]
    fn copied_inputs_preserve_numerical_contents() {
        let original = reference_input();

        let copied = original;

        assert_eq!(original, copied);
    }

    // ------------------------------------------------------------
    // Native memory layout
    // ------------------------------------------------------------

    #[test]
    fn hybrid_input_has_exact_native_payload_size() {
        assert_eq!(core::mem::size_of::<HybridInput>(), HYBRID_PAYLOAD_BYTES,);
    }

    #[test]
    fn wrapper_has_no_additional_numerical_storage() {
        assert_eq!(
            core::mem::size_of::<HybridInput>(),
            core::mem::size_of::<HybridVector>(),
        );
    }

    #[test]
    fn native_size_equals_sum_of_component_sizes() {
        assert_eq!(
            core::mem::size_of::<HybridInput>(),
            core::mem::size_of::<LexicalInput>()
                + core::mem::size_of::<StructuralInput>(),
        );
    }

    #[test]
    fn hybrid_input_preserves_f64_alignment() {
        assert_eq!(
            core::mem::align_of::<HybridInput>(),
            core::mem::align_of::<f64>(),
        );
    }

    // ------------------------------------------------------------
    // Thread safety
    // ------------------------------------------------------------

    #[test]
    fn hybrid_input_supports_copy_send_and_sync() {
        fn assert_traits<T: Copy + Send + Sync>() {}

        assert_traits::<HybridInput>();
    }

    #[test]
    fn independent_threads_produce_equal_inputs() {
        std::thread::scope(|scope| {
            let first = scope.spawn(|| {
                represent_hybrid(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap()
            });

            let second = scope.spawn(|| {
                represent_hybrid(FIRST_FUNCTION, RENAMED_FUNCTION).unwrap()
            });

            assert_eq!(first.join().unwrap(), second.join().unwrap(),);
        });
    }

    // ------------------------------------------------------------
    // Diagnostic formatting
    // ------------------------------------------------------------

    #[test]
    fn debug_reports_hybrid_representation_identity() {
        let input = reference_input();

        assert!(format!("{input:?}").contains("HybridInput"));
    }

    #[test]
    fn debug_reports_every_canonical_feature_name() {
        let input = reference_input();

        let diagnostic = format!("{input:?}");

        for feature in CanonicalFeature::iter() {
            assert!(diagnostic.contains(feature.name()));
        }
    }

    #[test]
    fn alternate_debug_preserves_representation_identity() {
        let input = reference_input();

        let diagnostic = format!("{input:#?}");

        assert!(diagnostic.contains("HybridInput"));
        assert!(diagnostic.contains("token_cosine"));
        assert!(diagnostic.contains("ast_node_cosine"));
        assert!(diagnostic.contains("ast_operator_cosine"));
    }

    #[test]
    fn debug_does_not_retain_original_source_text() {
        let source = "private_hybrid_identifier = 1";

        let input = represent_hybrid(source, "x = 1").unwrap();

        assert!(!format!("{input:?}").contains(source));
    }
}
