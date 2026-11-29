//! Canonical lexical feature schema.
//!
//! This module establishes the immutable feature identities,
//! dimensionality, ordering, mathematical operations, and numerical
//! orientations of the handcrafted lexical representation.
//!
//! The schema is shared by experimental feature generation and native
//! predictive inference. Every feature occupies a stable position in
//! the numerical representation.
//!
//! # Architectural Responsibilities
//!
//! This module defines:
//!
//! - Canonical feature dimensionality.
//! - Stable zero-based feature indices.
//! - Experimental feature identifiers.
//! - Canonical machine-readable feature names.
//! - Mathematical operation classifications.
//! - Numerical orientation classifications.
//! - Static feature metadata.
//! - Bidirectional feature identity lookup.
//!
//! This module does not perform tokenization, histogram construction,
//! mathematical comparison, feature extraction, or predictive
//! inference.
//!
//! # Numerical Representation
//!
//! The canonical lexical representation contains eleven
//! double-precision floating-point values.
//!
//! Its numerical payload occupies exactly 88 bytes, excluding
//! external storage, serialization, and representation metadata.
//!
//! # Stability Contract
//!
//! Feature ordering is part of the experimental representation
//! contract. Existing feature discriminants, names, identifiers,
//! and mathematical meanings must not be modified silently.
//!
//! Changes to the canonical feature schema require explicit
//! experimental versioning and regeneration of affected training,
//! validation, testing, and inference artifacts.
//!
//! # Memory and Execution
//!
//! All schema metadata is statically defined.
//!
//! Schema access and feature lookup require no heap allocation,
//! external execution runtime, network connectivity, or additional
//! dependencies.

use core::fmt;

// -----------------------------------------------------------------------------
// Canonical representation constants
// -----------------------------------------------------------------------------

/// Number of numerical dimensions in the canonical lexical
/// representation.
///
/// Every lexical feature vector contains exactly this number of
/// double-precision floating-point values.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::schema::FEATURE_COUNT;
///
/// assert_eq!(FEATURE_COUNT, 11);
/// ```
pub const FEATURE_COUNT: usize = 11;

/// Size in bytes of one canonical numerical feature value.
///
/// The experimental representation uses double-precision
/// floating-point arithmetic through Rust's `f64` type.
pub const FEATURE_VALUE_BYTES: usize = core::mem::size_of::<f64>();

/// Size in bytes of the complete numerical lexical feature payload.
///
/// This constant describes only the numerical array. It excludes
/// intermediate representations, serialization metadata, allocator
/// overhead, and other process-level memory consumption.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::schema::{
///     FEATURE_COUNT,
///     FEATURE_PAYLOAD_BYTES,
/// };
///
/// assert_eq!(FEATURE_PAYLOAD_BYTES, 88);
/// assert_eq!(
///     FEATURE_PAYLOAD_BYTES,
///     core::mem::size_of::<[f64; FEATURE_COUNT]>()
/// );
/// ```
pub const FEATURE_PAYLOAD_BYTES: usize = FEATURE_COUNT * FEATURE_VALUE_BYTES;

/// Minimum valid value of a canonical lexical feature.
pub const FEATURE_MIN_VALUE: f64 = 0.0;

/// Maximum valid value of a canonical lexical feature.
pub const FEATURE_MAX_VALUE: f64 = 1.0;

/// Absolute numerical tolerance used for experimental feature parity.
///
/// This tolerance applies to comparisons between independently
/// computed numerical feature values.
///
/// Discrete metadata, feature identities, token sequences, and
/// feature ordering require exact agreement.
pub const FEATURE_PARITY_TOLERANCE: f64 = 1e-12;

/// Number of features calculated using cosine similarity.
pub const COSINE_FEATURE_COUNT: usize = 6;

/// Number of features calculated using Jaccard similarity.
pub const JACCARD_FEATURE_COUNT: usize = 2;

/// Number of features calculated using normalized difference.
pub const DIFFERENCE_FEATURE_COUNT: usize = 3;

/// Number of features whose values increase with representational
/// agreement.
pub const SIMILARITY_FEATURE_COUNT: usize =
    COSINE_FEATURE_COUNT + JACCARD_FEATURE_COUNT;

/// Number of features whose values decrease with numerical
/// agreement.
pub const DISTANCE_FEATURE_COUNT: usize = DIFFERENCE_FEATURE_COUNT;

// -----------------------------------------------------------------------------
// Mathematical operation classification
// -----------------------------------------------------------------------------

/// Mathematical operation associated with a canonical lexical feature.
///
/// This classification identifies the mathematical primitive used to
/// compute a feature. It does not perform the operation itself.
///
/// All mathematical calculations are delegated to `aivora-math`.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::schema::{
///     FeatureOperation,
///     FeatureOrientation,
/// };
///
/// assert_eq!(
///     FeatureOperation::Cosine.orientation(),
///     FeatureOrientation::Similarity
/// );
///
/// assert_eq!(
///     FeatureOperation::NormalizedDifference.orientation(),
///     FeatureOrientation::Distance
/// );
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FeatureOperation {
    /// Directional similarity between nonnegative frequency
    /// distributions.
    Cosine = 0,

    /// Set-based similarity between unique representation elements.
    Jaccard = 1,

    /// Relative difference between nonnegative scalar observations.
    NormalizedDifference = 2,
}

impl FeatureOperation {
    /// Returns the canonical machine-readable operation name.
    ///
    /// The returned string is statically allocated.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::Jaccard => "jaccard",
            Self::NormalizedDifference => "normalized_difference",
        }
    }

    /// Returns the numerical orientation of this operation.
    ///
    /// Cosine and Jaccard represent similarity. Normalized
    /// difference represents distance.
    #[must_use]
    pub const fn orientation(self) -> FeatureOrientation {
        match self {
            Self::Cosine | Self::Jaccard => FeatureOrientation::Similarity,
            Self::NormalizedDifference => FeatureOrientation::Distance,
        }
    }

    /// Returns whether this operation represents similarity.
    #[must_use]
    pub const fn is_similarity(self) -> bool {
        self.orientation().is_similarity()
    }

    /// Returns whether this operation represents distance.
    #[must_use]
    pub const fn is_distance(self) -> bool {
        self.orientation().is_distance()
    }
}

impl fmt::Display for FeatureOperation {
    /// Formats the canonical machine-readable operation name.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

// -----------------------------------------------------------------------------
// Numerical orientation
// -----------------------------------------------------------------------------

/// Numerical orientation of a canonical lexical feature.
///
/// Similarity and distance features share the same numerical range
/// but express different forms of representational agreement.
///
/// No automatic inversion or transformation is performed by this
/// classification.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::schema::FeatureOrientation;
///
/// assert!(FeatureOrientation::Similarity.is_similarity());
/// assert!(FeatureOrientation::Distance.is_distance());
///
/// assert!(!FeatureOrientation::Similarity.is_distance());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FeatureOrientation {
    /// Higher values indicate greater representational agreement.
    Similarity = 0,

    /// Lower values indicate greater numerical agreement.
    Distance = 1,
}

impl FeatureOrientation {
    /// Returns the canonical machine-readable orientation name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Similarity => "similarity",
            Self::Distance => "distance",
        }
    }

    /// Returns whether this orientation represents similarity.
    #[must_use]
    pub const fn is_similarity(self) -> bool {
        matches!(self, Self::Similarity)
    }

    /// Returns whether this orientation represents distance.
    #[must_use]
    pub const fn is_distance(self) -> bool {
        matches!(self, Self::Distance)
    }
}

impl fmt::Display for FeatureOrientation {
    /// Formats the canonical machine-readable orientation name.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

// -----------------------------------------------------------------------------
// Canonical feature identities
// -----------------------------------------------------------------------------

/// Strongly typed identity of a canonical lexical feature.
///
/// Each feature has an explicit discriminant corresponding to its
/// zero-based position in the numerical representation.
///
/// The discriminants are part of the experimental schema and must
/// remain stable throughout training and inference.
///
/// # Representation
///
/// The enumeration uses an unsigned eight-bit discriminant.
/// Conversion to a numerical array index is performed through
/// [`LexicalFeature::index`].
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::schema::LexicalFeature;
///
/// let feature = LexicalFeature::RawBigramCosine;
///
/// assert_eq!(feature.index(), 5);
/// assert_eq!(feature.id(), "F06");
/// assert_eq!(feature.name(), "raw_bigram_cosine");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum LexicalFeature {
    /// F01: cosine similarity between normalized token frequency
    /// distributions.
    TokenCosine = 0,

    /// F02: cosine similarity between normalized consecutive
    /// two-token frequency distributions.
    BigramCosine = 1,

    /// F03: cosine similarity between normalized consecutive
    /// three-token frequency distributions.
    TrigramCosine = 2,

    /// F04: Jaccard similarity between normalized token vocabularies.
    TokenJaccard = 3,

    /// F05: Jaccard similarity between normalized bigram
    /// vocabularies.
    BigramJaccard = 4,

    /// F06: cosine similarity between raw consecutive two-token
    /// frequency distributions.
    RawBigramCosine = 5,

    /// F07: cosine similarity between normalized lexical line
    /// frequency distributions.
    LineCosine = 6,

    /// F08: cosine similarity between lexical indentation frequency
    /// distributions.
    IndentCosine = 7,

    /// F09: normalized difference between original source byte
    /// lengths.
    ByteDifference = 8,

    /// F10: normalized difference between emitted token counts.
    TokenDifference = 9,

    /// F11: normalized difference between nonempty lexical line
    /// counts.
    LineDifference = 10,
}

impl LexicalFeature {
    /// All canonical lexical features in experimental order.
    ///
    /// The position of every element corresponds to its explicit
    /// numerical discriminant.
    pub const ALL: [Self; FEATURE_COUNT] = [
        Self::TokenCosine,
        Self::BigramCosine,
        Self::TrigramCosine,
        Self::TokenJaccard,
        Self::BigramJaccard,
        Self::RawBigramCosine,
        Self::LineCosine,
        Self::IndentCosine,
        Self::ByteDifference,
        Self::TokenDifference,
        Self::LineDifference,
    ];

    /// Returns the zero-based numerical position of this feature.
    ///
    /// The returned index is always less than [`FEATURE_COUNT`].
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns the one-based experimental feature number.
    ///
    /// This number corresponds to the numerical component of the
    /// experimental feature identifier.
    #[must_use]
    pub const fn number(self) -> usize {
        self.index() + 1
    }

    /// Returns the experimental identifier of this feature.
    ///
    /// Identifiers range from `F01` through `F11`.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexical::schema::LexicalFeature;
    ///
    /// assert_eq!(LexicalFeature::TokenCosine.id(), "F01");
    /// assert_eq!(LexicalFeature::LineDifference.id(), "F11");
    /// ```
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::TokenCosine => "F01",
            Self::BigramCosine => "F02",
            Self::TrigramCosine => "F03",
            Self::TokenJaccard => "F04",
            Self::BigramJaccard => "F05",
            Self::RawBigramCosine => "F06",
            Self::LineCosine => "F07",
            Self::IndentCosine => "F08",
            Self::ByteDifference => "F09",
            Self::TokenDifference => "F10",
            Self::LineDifference => "F11",
        }
    }

    /// Returns the canonical machine-readable name of this feature.
    ///
    /// Names use lowercase ASCII characters and underscores.
    ///
    /// These names are intended for experimental manifests,
    /// tabular feature exports, diagnostics, and reproducibility
    /// reports.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::TokenCosine => "token_cosine",
            Self::BigramCosine => "bigram_cosine",
            Self::TrigramCosine => "trigram_cosine",
            Self::TokenJaccard => "token_jaccard",
            Self::BigramJaccard => "bigram_jaccard",
            Self::RawBigramCosine => "raw_bigram_cosine",
            Self::LineCosine => "line_cosine",
            Self::IndentCosine => "indent_cosine",
            Self::ByteDifference => "byte_difference",
            Self::TokenDifference => "token_difference",
            Self::LineDifference => "line_difference",
        }
    }

    /// Returns a human-readable description of this feature.
    ///
    /// Descriptions document the canonical mathematical meaning
    /// without changing the representation itself.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::TokenCosine => {
                "Cosine similarity of normalized token frequencies."
            }
            Self::BigramCosine => {
                "Cosine similarity of normalized bigram frequencies."
            }
            Self::TrigramCosine => {
                "Cosine similarity of normalized trigram frequencies."
            }
            Self::TokenJaccard => {
                "Jaccard similarity of normalized token vocabularies."
            }
            Self::BigramJaccard => {
                "Jaccard similarity of normalized bigram vocabularies."
            }
            Self::RawBigramCosine => {
                "Cosine similarity of raw bigram frequencies."
            }
            Self::LineCosine => {
                "Cosine similarity of normalized lexical line frequencies."
            }
            Self::IndentCosine => {
                "Cosine similarity of lexical indentation frequencies."
            }
            Self::ByteDifference => {
                "Normalized difference of original source byte lengths."
            }
            Self::TokenDifference => {
                "Normalized difference of emitted token counts."
            }
            Self::LineDifference => {
                "Normalized difference of nonempty lexical line counts."
            }
        }
    }

    /// Returns the mathematical operation associated with this
    /// feature.
    #[must_use]
    pub const fn operation(self) -> FeatureOperation {
        match self {
            Self::TokenCosine
            | Self::BigramCosine
            | Self::TrigramCosine
            | Self::RawBigramCosine
            | Self::LineCosine
            | Self::IndentCosine => FeatureOperation::Cosine,

            Self::TokenJaccard | Self::BigramJaccard => {
                FeatureOperation::Jaccard
            }

            Self::ByteDifference
            | Self::TokenDifference
            | Self::LineDifference => FeatureOperation::NormalizedDifference,
        }
    }

    /// Returns the numerical orientation of this feature.
    #[must_use]
    pub const fn orientation(self) -> FeatureOrientation {
        self.operation().orientation()
    }

    /// Returns whether this feature represents similarity.
    #[must_use]
    pub const fn is_similarity(self) -> bool {
        self.orientation().is_similarity()
    }

    /// Returns whether this feature represents distance.
    #[must_use]
    pub const fn is_distance(self) -> bool {
        self.orientation().is_distance()
    }

    /// Resolves a feature from its zero-based numerical index.
    ///
    /// Returns `None` when the index is outside the canonical
    /// feature range.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexical::schema::LexicalFeature;
    ///
    /// assert_eq!(
    ///     LexicalFeature::from_index(0),
    ///     Some(LexicalFeature::TokenCosine)
    /// );
    ///
    /// assert_eq!(LexicalFeature::from_index(11), None);
    /// ```
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        if index < FEATURE_COUNT {
            Some(Self::ALL[index])
        } else {
            None
        }
    }

    /// Resolves a feature from its one-based experimental number.
    ///
    /// Returns `None` for zero or any number greater than
    /// [`FEATURE_COUNT`].
    #[must_use]
    pub const fn from_number(number: usize) -> Option<Self> {
        if number == 0 {
            return None;
        }

        Self::from_index(number - 1)
    }

    /// Resolves a feature from its exact experimental identifier.
    ///
    /// Matching is case-sensitive. No whitespace trimming,
    /// normalization, or allocation is performed.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexical::schema::LexicalFeature;
    ///
    /// assert_eq!(
    ///     LexicalFeature::from_id("F06"),
    ///     Some(LexicalFeature::RawBigramCosine)
    /// );
    ///
    /// assert_eq!(LexicalFeature::from_id("f06"), None);
    /// ```
    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|feature| feature.id() == id)
    }

    /// Resolves a feature from its exact canonical name.
    ///
    /// Matching is case-sensitive. Alternative spellings, aliases,
    /// and surrounding whitespace are not accepted.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexical::schema::LexicalFeature;
    ///
    /// assert_eq!(
    ///     LexicalFeature::from_name("line_cosine"),
    ///     Some(LexicalFeature::LineCosine)
    /// );
    ///
    /// assert_eq!(
    ///     LexicalFeature::from_name("unknown"),
    ///     None
    /// );
    /// ```
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|feature| feature.name() == name)
    }

    /// Returns the features in canonical experimental order.
    ///
    /// The iterator supports exact length reporting and
    /// bidirectional traversal.
    ///
    /// No dynamic collection is constructed.
    #[must_use]
    pub fn iter() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        Self::ALL.into_iter()
    }
}

impl fmt::Display for LexicalFeature {
    /// Formats the canonical machine-readable feature name.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl From<LexicalFeature> for usize {
    /// Converts a feature identity to its canonical array index.
    fn from(feature: LexicalFeature) -> Self {
        feature.index()
    }
}

// -----------------------------------------------------------------------------
// Canonical static metadata
// -----------------------------------------------------------------------------

/// All canonical lexical features in experimental order.
pub const FEATURES: [LexicalFeature; FEATURE_COUNT] = LexicalFeature::ALL;

/// Builds the canonical feature name array at compile time.
///
/// Feature names are derived from the authoritative feature
/// identities rather than maintained as an independent schema.
const fn build_feature_names() -> [&'static str; FEATURE_COUNT] {
    let mut names = [""; FEATURE_COUNT];
    let mut index = 0;

    while index < FEATURE_COUNT {
        names[index] = FEATURES[index].name();
        index += 1;
    }

    names
}

/// Builds the canonical feature identifier array at compile time.
const fn build_feature_ids() -> [&'static str; FEATURE_COUNT] {
    let mut ids = [""; FEATURE_COUNT];
    let mut index = 0;

    while index < FEATURE_COUNT {
        ids[index] = FEATURES[index].id();
        index += 1;
    }

    ids
}

/// Canonical machine-readable feature names in experimental order.
///
/// The array is derived at compile time from the canonical feature
/// enumeration.
///
/// It can be used directly to construct experimental dataset
/// headers without rebuilding feature metadata.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::schema::FEATURE_NAMES;
///
/// assert_eq!(FEATURE_NAMES[0], "token_cosine");
/// assert_eq!(FEATURE_NAMES[10], "line_difference");
/// ```
pub const FEATURE_NAMES: [&str; FEATURE_COUNT] = build_feature_names();

/// Canonical experimental feature identifiers in numerical order.
///
/// The array contains the identifiers `F01` through `F11`.
pub const FEATURE_IDS: [&str; FEATURE_COUNT] = build_feature_ids();

// -----------------------------------------------------------------------------
// Compile-time schema invariants
// -----------------------------------------------------------------------------

const _: () = {
    assert!(FEATURE_COUNT == 11);
    assert!(FEATURE_VALUE_BYTES == 8);
    assert!(FEATURE_PAYLOAD_BYTES == 88);

    assert!(
        COSINE_FEATURE_COUNT + JACCARD_FEATURE_COUNT + DIFFERENCE_FEATURE_COUNT
            == FEATURE_COUNT
    );

    assert!(SIMILARITY_FEATURE_COUNT + DISTANCE_FEATURE_COUNT == FEATURE_COUNT);

    let mut index = 0;

    let mut cosine_count = 0;
    let mut jaccard_count = 0;
    let mut difference_count = 0;

    while index < FEATURE_COUNT {
        let feature = FEATURES[index];

        assert!(feature.index() == index);

        match feature.operation() {
            FeatureOperation::Cosine => cosine_count += 1,
            FeatureOperation::Jaccard => jaccard_count += 1,
            FeatureOperation::NormalizedDifference => {
                difference_count += 1;
            }
        }

        index += 1;
    }

    assert!(cosine_count == COSINE_FEATURE_COUNT);
    assert!(jaccard_count == JACCARD_FEATURE_COUNT);
    assert!(difference_count == DIFFERENCE_FEATURE_COUNT);
};

// -----------------------------------------------------------------------------
// Unit tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeSet;

    const EXPECTED_NAMES: [&str; 11] = [
        "token_cosine",
        "bigram_cosine",
        "trigram_cosine",
        "token_jaccard",
        "bigram_jaccard",
        "raw_bigram_cosine",
        "line_cosine",
        "indent_cosine",
        "byte_difference",
        "token_difference",
        "line_difference",
    ];

    const EXPECTED_IDS: [&str; 11] = [
        "F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09", "F10",
        "F11",
    ];

    const EXPECTED_FEATURES: [LexicalFeature; 11] = [
        LexicalFeature::TokenCosine,
        LexicalFeature::BigramCosine,
        LexicalFeature::TrigramCosine,
        LexicalFeature::TokenJaccard,
        LexicalFeature::BigramJaccard,
        LexicalFeature::RawBigramCosine,
        LexicalFeature::LineCosine,
        LexicalFeature::IndentCosine,
        LexicalFeature::ByteDifference,
        LexicalFeature::TokenDifference,
        LexicalFeature::LineDifference,
    ];

    const EXPECTED_OPERATIONS: [FeatureOperation; 11] = [
        FeatureOperation::Cosine,
        FeatureOperation::Cosine,
        FeatureOperation::Cosine,
        FeatureOperation::Jaccard,
        FeatureOperation::Jaccard,
        FeatureOperation::Cosine,
        FeatureOperation::Cosine,
        FeatureOperation::Cosine,
        FeatureOperation::NormalizedDifference,
        FeatureOperation::NormalizedDifference,
        FeatureOperation::NormalizedDifference,
    ];

    // -------------------------------------------------------------------------
    // Canonical numerical constants
    // -------------------------------------------------------------------------

    #[test]
    fn canonical_feature_count() {
        assert_eq!(FEATURE_COUNT, 11);
        assert_eq!(FEATURES.len(), 11);
        assert_eq!(FEATURE_NAMES.len(), 11);
        assert_eq!(FEATURE_IDS.len(), 11);
    }

    #[test]
    fn canonical_value_size() {
        assert_eq!(FEATURE_VALUE_BYTES, 8);
        assert_eq!(FEATURE_VALUE_BYTES, core::mem::size_of::<f64>());
    }

    #[test]
    fn canonical_payload_size() {
        assert_eq!(FEATURE_PAYLOAD_BYTES, 88);

        assert_eq!(
            FEATURE_PAYLOAD_BYTES,
            core::mem::size_of::<[f64; FEATURE_COUNT]>()
        );
    }

    #[test]
    fn canonical_numerical_bounds() {
        assert_eq!(FEATURE_MIN_VALUE, 0.0);
        assert_eq!(FEATURE_MAX_VALUE, 1.0);
    }

    #[test]
    fn canonical_parity_tolerance() {
        assert_eq!(FEATURE_PARITY_TOLERANCE, 1e-12);
    }

    #[test]
    fn canonical_operation_counts() {
        assert_eq!(COSINE_FEATURE_COUNT, 6);
        assert_eq!(JACCARD_FEATURE_COUNT, 2);
        assert_eq!(DIFFERENCE_FEATURE_COUNT, 3);
    }

    #[test]
    fn canonical_orientation_counts() {
        assert_eq!(SIMILARITY_FEATURE_COUNT, 8);
        assert_eq!(DISTANCE_FEATURE_COUNT, 3);
    }

    // -------------------------------------------------------------------------
    // Feature identity and ordering
    // -------------------------------------------------------------------------

    #[test]
    fn exact_canonical_feature_order() {
        assert_eq!(FEATURES, EXPECTED_FEATURES);
        assert_eq!(LexicalFeature::ALL, EXPECTED_FEATURES);
    }

    #[test]
    fn exact_feature_discriminants() {
        for (index, feature) in EXPECTED_FEATURES.into_iter().enumerate() {
            assert_eq!(feature as u8, index as u8);
        }
    }

    #[test]
    fn feature_indices_match_canonical_positions() {
        for (index, feature) in LexicalFeature::iter().enumerate() {
            assert_eq!(feature.index(), index);
        }
    }

    #[test]
    fn experimental_numbers_are_one_based() {
        for (index, feature) in LexicalFeature::iter().enumerate() {
            assert_eq!(feature.number(), index + 1);
        }
    }

    #[test]
    fn feature_discriminants_are_unique() {
        let discriminants: BTreeSet<u8> = LexicalFeature::iter()
            .map(|feature| feature as u8)
            .collect();

        assert_eq!(discriminants.len(), FEATURE_COUNT);
    }

    #[test]
    fn feature_enum_uses_one_byte() {
        assert_eq!(core::mem::size_of::<LexicalFeature>(), 1);
    }

    #[test]
    fn enum_order_matches_experimental_order() {
        let ordered: BTreeSet<LexicalFeature> =
            FEATURES.into_iter().rev().collect();

        assert!(ordered.into_iter().eq(EXPECTED_FEATURES));
    }

    // -------------------------------------------------------------------------
    // Canonical identifiers and names
    // -------------------------------------------------------------------------

    #[test]
    fn exact_canonical_feature_names() {
        assert_eq!(FEATURE_NAMES, EXPECTED_NAMES);
    }

    #[test]
    fn exact_canonical_feature_ids() {
        assert_eq!(FEATURE_IDS, EXPECTED_IDS);
    }

    #[test]
    fn feature_names_match_enum_metadata() {
        for feature in LexicalFeature::iter() {
            assert_eq!(FEATURE_NAMES[feature.index()], feature.name());
        }
    }

    #[test]
    fn feature_ids_match_enum_metadata() {
        for feature in LexicalFeature::iter() {
            assert_eq!(FEATURE_IDS[feature.index()], feature.id());
        }
    }

    #[test]
    fn feature_names_are_unique() {
        let names: BTreeSet<&str> = FEATURE_NAMES.into_iter().collect();

        assert_eq!(names.len(), FEATURE_COUNT);
    }

    #[test]
    fn feature_ids_are_unique() {
        let ids: BTreeSet<&str> = FEATURE_IDS.into_iter().collect();

        assert_eq!(ids.len(), FEATURE_COUNT);
    }

    #[test]
    fn feature_names_use_canonical_ascii_format() {
        for name in FEATURE_NAMES {
            assert!(!name.is_empty());
            assert!(!name.starts_with('_'));
            assert!(!name.ends_with('_'));

            assert!(
                name.bytes()
                    .all(|byte| { byte.is_ascii_lowercase() || byte == b'_' })
            );
        }
    }

    #[test]
    fn feature_identifiers_use_canonical_format() {
        for (index, id) in FEATURE_IDS.into_iter().enumerate() {
            assert_eq!(id, format!("F{:02}", index + 1));
        }
    }

    #[test]
    fn every_feature_has_a_description() {
        for feature in LexicalFeature::iter() {
            assert!(!feature.description().is_empty());
        }
    }

    #[test]
    fn feature_descriptions_are_unique() {
        let descriptions: BTreeSet<&str> = LexicalFeature::iter()
            .map(LexicalFeature::description)
            .collect();

        assert_eq!(descriptions.len(), FEATURE_COUNT);
    }

    // -------------------------------------------------------------------------
    // Index and experimental number lookup
    // -------------------------------------------------------------------------

    #[test]
    fn valid_index_lookup() {
        for (index, expected) in EXPECTED_FEATURES.into_iter().enumerate() {
            assert_eq!(LexicalFeature::from_index(index), Some(expected));
        }
    }

    #[test]
    fn invalid_index_lookup() {
        assert_eq!(LexicalFeature::from_index(FEATURE_COUNT), None);

        assert_eq!(LexicalFeature::from_index(FEATURE_COUNT + 1), None);

        assert_eq!(LexicalFeature::from_index(usize::MAX), None);
    }

    #[test]
    fn index_round_trip() {
        for feature in LexicalFeature::iter() {
            assert_eq!(
                LexicalFeature::from_index(feature.index()),
                Some(feature)
            );
        }
    }

    #[test]
    fn valid_experimental_number_lookup() {
        for (index, expected) in EXPECTED_FEATURES.into_iter().enumerate() {
            assert_eq!(LexicalFeature::from_number(index + 1), Some(expected));
        }
    }

    #[test]
    fn invalid_experimental_number_lookup() {
        assert_eq!(LexicalFeature::from_number(0), None);

        assert_eq!(LexicalFeature::from_number(FEATURE_COUNT + 1), None);

        assert_eq!(LexicalFeature::from_number(usize::MAX), None);
    }

    #[test]
    fn experimental_number_round_trip() {
        for feature in LexicalFeature::iter() {
            assert_eq!(
                LexicalFeature::from_number(feature.number()),
                Some(feature)
            );
        }
    }

    #[test]
    fn exhaustive_small_index_domain() {
        for index in 0..=usize::from(u8::MAX) {
            let expected = EXPECTED_FEATURES.get(index).copied();
            let resolved = LexicalFeature::from_index(index);

            assert_eq!(
                resolved, expected,
                "unexpected feature resolution at index {index}"
            );
        }
    } // -------------------------------------------------------------------------
    // Identifier lookup
    // -------------------------------------------------------------------------

    #[test]
    fn valid_identifier_lookup() {
        for (id, expected) in EXPECTED_IDS.into_iter().zip(EXPECTED_FEATURES) {
            assert_eq!(LexicalFeature::from_id(id), Some(expected));
        }
    }

    #[test]
    fn identifier_round_trip() {
        for feature in LexicalFeature::iter() {
            assert_eq!(LexicalFeature::from_id(feature.id()), Some(feature));
        }
    }

    #[test]
    fn malformed_identifiers_are_rejected() {
        let invalid = [
            "",
            "F00",
            "F12",
            "F99",
            "F1",
            "F001",
            "F-1",
            "01",
            "f01",
            " F01",
            "F01 ",
            "F01\n",
            "Ｆ０１",
        ];

        for id in invalid {
            assert_eq!(
                LexicalFeature::from_id(id),
                None,
                "unexpected identifier: {id:?}"
            );
        }
    }

    #[test]
    fn exhaustive_two_digit_identifier_domain() {
        for number in 0..=99 {
            let id = format!("F{number:02}");

            let expected = if (1..=FEATURE_COUNT).contains(&number) {
                Some(EXPECTED_FEATURES[number - 1])
            } else {
                None
            };

            assert_eq!(LexicalFeature::from_id(&id), expected);
        }
    }

    // -------------------------------------------------------------------------
    // Name lookup
    // -------------------------------------------------------------------------

    #[test]
    fn valid_name_lookup() {
        for (name, expected) in
            EXPECTED_NAMES.into_iter().zip(EXPECTED_FEATURES)
        {
            assert_eq!(LexicalFeature::from_name(name), Some(expected));
        }
    }

    #[test]
    fn name_round_trip() {
        for feature in LexicalFeature::iter() {
            assert_eq!(
                LexicalFeature::from_name(feature.name()),
                Some(feature)
            );
        }
    }

    #[test]
    fn malformed_names_are_rejected() {
        let invalid = [
            "",
            "unknown",
            "TokenCosine",
            "TOKEN_COSINE",
            "token-cosine",
            "token cosine",
            " token_cosine",
            "token_cosine ",
            "token_cosine\n",
            "token",
            "F01",
        ];

        for name in invalid {
            assert_eq!(
                LexicalFeature::from_name(name),
                None,
                "unexpected feature name: {name:?}"
            );
        }
    }

    #[test]
    fn names_and_identifiers_are_distinct_lookup_domains() {
        for feature in LexicalFeature::iter() {
            assert_eq!(LexicalFeature::from_id(feature.name()), None);

            assert_eq!(LexicalFeature::from_name(feature.id()), None);
        }
    }

    // -------------------------------------------------------------------------
    // Mathematical operations
    // -------------------------------------------------------------------------

    #[test]
    fn exact_feature_operation_mapping() {
        for (feature, expected) in
            EXPECTED_FEATURES.into_iter().zip(EXPECTED_OPERATIONS)
        {
            assert_eq!(feature.operation(), expected);
        }
    }

    #[test]
    fn cosine_feature_inventory() {
        let features: Vec<LexicalFeature> = LexicalFeature::iter()
            .filter(|feature| feature.operation() == FeatureOperation::Cosine)
            .collect();

        assert_eq!(
            features,
            [
                LexicalFeature::TokenCosine,
                LexicalFeature::BigramCosine,
                LexicalFeature::TrigramCosine,
                LexicalFeature::RawBigramCosine,
                LexicalFeature::LineCosine,
                LexicalFeature::IndentCosine,
            ]
        );

        assert_eq!(features.len(), COSINE_FEATURE_COUNT);
    }

    #[test]
    fn jaccard_feature_inventory() {
        let features: Vec<LexicalFeature> = LexicalFeature::iter()
            .filter(|feature| feature.operation() == FeatureOperation::Jaccard)
            .collect();

        assert_eq!(
            features,
            [LexicalFeature::TokenJaccard, LexicalFeature::BigramJaccard,]
        );

        assert_eq!(features.len(), JACCARD_FEATURE_COUNT);
    }

    #[test]
    fn difference_feature_inventory() {
        let features: Vec<LexicalFeature> = LexicalFeature::iter()
            .filter(|feature| {
                feature.operation() == FeatureOperation::NormalizedDifference
            })
            .collect();

        assert_eq!(
            features,
            [
                LexicalFeature::ByteDifference,
                LexicalFeature::TokenDifference,
                LexicalFeature::LineDifference,
            ]
        );

        assert_eq!(features.len(), DIFFERENCE_FEATURE_COUNT);
    }

    #[test]
    fn operation_names_are_canonical() {
        assert_eq!(FeatureOperation::Cosine.name(), "cosine");

        assert_eq!(FeatureOperation::Jaccard.name(), "jaccard");

        assert_eq!(
            FeatureOperation::NormalizedDifference.name(),
            "normalized_difference"
        );
    }

    #[test]
    fn operation_enum_uses_one_byte() {
        assert_eq!(core::mem::size_of::<FeatureOperation>(), 1);
    }

    // -------------------------------------------------------------------------
    // Numerical orientation
    // -------------------------------------------------------------------------

    #[test]
    fn exact_operation_orientation_mapping() {
        assert_eq!(
            FeatureOperation::Cosine.orientation(),
            FeatureOrientation::Similarity
        );

        assert_eq!(
            FeatureOperation::Jaccard.orientation(),
            FeatureOrientation::Similarity
        );

        assert_eq!(
            FeatureOperation::NormalizedDifference.orientation(),
            FeatureOrientation::Distance
        );
    }

    #[test]
    fn exact_feature_orientation_mapping() {
        for (index, feature) in EXPECTED_FEATURES.into_iter().enumerate() {
            let expected = if index < 8 {
                FeatureOrientation::Similarity
            } else {
                FeatureOrientation::Distance
            };

            assert_eq!(feature.orientation(), expected);
        }
    }

    #[test]
    fn feature_orientation_predicates_are_exclusive() {
        for feature in LexicalFeature::iter() {
            assert_ne!(feature.is_similarity(), feature.is_distance());
        }
    }

    #[test]
    fn operation_orientation_predicates_are_exclusive() {
        let operations = [
            FeatureOperation::Cosine,
            FeatureOperation::Jaccard,
            FeatureOperation::NormalizedDifference,
        ];

        for operation in operations {
            assert_ne!(operation.is_similarity(), operation.is_distance());
        }
    }

    #[test]
    fn orientation_predicates_are_canonical() {
        assert!(FeatureOrientation::Similarity.is_similarity());
        assert!(!FeatureOrientation::Similarity.is_distance());

        assert!(FeatureOrientation::Distance.is_distance());
        assert!(!FeatureOrientation::Distance.is_similarity());
    }

    #[test]
    fn similarity_feature_inventory() {
        let count = LexicalFeature::iter()
            .filter(|feature| feature.is_similarity())
            .count();

        assert_eq!(count, SIMILARITY_FEATURE_COUNT);
    }

    #[test]
    fn distance_feature_inventory() {
        let count = LexicalFeature::iter()
            .filter(|feature| feature.is_distance())
            .count();

        assert_eq!(count, DISTANCE_FEATURE_COUNT);
    }

    #[test]
    fn orientation_names_are_canonical() {
        assert_eq!(FeatureOrientation::Similarity.name(), "similarity");

        assert_eq!(FeatureOrientation::Distance.name(), "distance");
    }

    #[test]
    fn orientation_enum_uses_one_byte() {
        assert_eq!(core::mem::size_of::<FeatureOrientation>(), 1);
    }

    // -------------------------------------------------------------------------
    // Iteration and conversion
    // -------------------------------------------------------------------------

    #[test]
    fn iterator_preserves_canonical_order() {
        assert!(LexicalFeature::iter().eq(EXPECTED_FEATURES));
    }

    #[test]
    fn iterator_has_exact_length() {
        let mut iterator = LexicalFeature::iter();

        assert_eq!(iterator.len(), FEATURE_COUNT);

        assert_eq!(iterator.next(), Some(LexicalFeature::TokenCosine));

        assert_eq!(iterator.len(), FEATURE_COUNT - 1);
    }

    #[test]
    fn iterator_supports_reverse_traversal() {
        assert!(
            LexicalFeature::iter()
                .rev()
                .eq(EXPECTED_FEATURES.into_iter().rev())
        );
    }

    #[test]
    fn iterator_supports_bidirectional_traversal() {
        let mut iterator = LexicalFeature::iter();

        assert_eq!(iterator.next(), Some(LexicalFeature::TokenCosine));

        assert_eq!(iterator.next_back(), Some(LexicalFeature::LineDifference));

        assert_eq!(iterator.len(), FEATURE_COUNT - 2);
    }

    #[test]
    fn iterator_exhaustion_is_stable() {
        let mut iterator = LexicalFeature::iter();

        for _ in 0..FEATURE_COUNT {
            assert!(iterator.next().is_some());
        }

        assert_eq!(iterator.next(), None);
        assert_eq!(iterator.next_back(), None);
        assert_eq!(iterator.len(), 0);
    }

    #[test]
    fn feature_conversion_to_usize() {
        for feature in LexicalFeature::iter() {
            assert_eq!(usize::from(feature), feature.index());
        }
    }

    #[test]
    fn typed_feature_indexing() {
        let mut values = [0.0_f64; FEATURE_COUNT];

        values[LexicalFeature::RawBigramCosine.index()] = 0.5;
        values[LexicalFeature::ByteDifference.index()] = 0.25;

        assert_eq!(values[5], 0.5);
        assert_eq!(values[8], 0.25);
    }

    // -------------------------------------------------------------------------
    // Display and compile-time access
    // -------------------------------------------------------------------------

    #[test]
    fn feature_display_uses_canonical_name() {
        for feature in LexicalFeature::iter() {
            assert_eq!(feature.to_string(), feature.name());
        }
    }

    #[test]
    fn operation_display_uses_canonical_name() {
        assert_eq!(FeatureOperation::Cosine.to_string(), "cosine");

        assert_eq!(FeatureOperation::Jaccard.to_string(), "jaccard");

        assert_eq!(
            FeatureOperation::NormalizedDifference.to_string(),
            "normalized_difference"
        );
    }

    #[test]
    fn orientation_display_uses_canonical_name() {
        assert_eq!(FeatureOrientation::Similarity.to_string(), "similarity");

        assert_eq!(FeatureOrientation::Distance.to_string(), "distance");
    }

    #[test]
    fn schema_metadata_is_available_at_compile_time() {
        const FEATURE: LexicalFeature = LexicalFeature::RawBigramCosine;

        const INDEX: usize = FEATURE.index();
        const NUMBER: usize = FEATURE.number();
        const ID: &str = FEATURE.id();
        const NAME: &str = FEATURE.name();
        const DESCRIPTION: &str = FEATURE.description();

        const OPERATION: FeatureOperation = FEATURE.operation();

        const ORIENTATION: FeatureOrientation = FEATURE.orientation();

        const RESOLVED: Option<LexicalFeature> =
            LexicalFeature::from_index(INDEX);

        const NUMBER_RESOLVED: Option<LexicalFeature> =
            LexicalFeature::from_number(NUMBER);

        assert_eq!(INDEX, 5);
        assert_eq!(NUMBER, 6);
        assert_eq!(ID, "F06");
        assert_eq!(NAME, "raw_bigram_cosine");
        assert!(!DESCRIPTION.is_empty());

        assert_eq!(OPERATION, FeatureOperation::Cosine);
        assert_eq!(ORIENTATION, FeatureOrientation::Similarity);

        assert_eq!(RESOLVED, Some(FEATURE));
        assert_eq!(NUMBER_RESOLVED, Some(FEATURE));
    }

    #[test]
    fn schema_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<LexicalFeature>();
        assert_send_sync::<FeatureOperation>();
        assert_send_sync::<FeatureOrientation>();
    }
}
