//! Canonical model representation and experimental schema.
//!
//! This module defines the representation-independent contracts
//! shared by the Aivora Sovereign Engine research extractor,
//! training pipeline and native inference implementation.
//!
//! # Architectural Responsibilities
//!
//! This module defines:
//!
//! - Canonical representation identities.
//! - Canonical predictive model family identities.
//! - Canonical experimental configuration identities.
//! - Global handcrafted feature identities and ordering.
//! - Numerical representation dimensions.
//! - Numerical payload sizes.
//! - Siamese CNN architecture constants.
//! - Vocabulary and sequence encoding constants.
//! - Compile-time representation route availability.
//!
//! This module does not perform:
//!
//! - Lexical analysis.
//! - Structural analysis.
//! - Feature extraction.
//! - Vocabulary fitting or loading.
//! - Sequence encoding.
//! - Model training.
//! - Predictive inference.
//! - Experimental dataset eligibility validation.
//!
//! # Experimental Design
//!
//! The canonical experimental campaign consists of nine
//! factorial configurations and one learned representation
//! configuration.
//!
//! | Family | Lexical | Structural | Hybrid |
//! |---|---|---|---|
//! | Logistic regression | E01 | E04 | E07 |
//! | Gradient boosting | E02 | E05 | E08 |
//! | Multilayer perceptron | E03 | E06 | E09 |
//!
//! Experiment E10 uses a shared-weight Siamese convolutional
//! neural network operating on canonical token sequences.
//!
//! # Feature Ordering
//!
//! The canonical handcrafted representation contains twenty-two
//! numerical features.
//!
//! Lexical features occupy global indices 0 through 10.
//! Structural features occupy global indices 11 through 21.
//!
//! Hybrid representations concatenate lexical features followed
//! by structural features without reordering, rescaling or
//! recomputing their values.
//!
//! # Conditional Compilation
//!
//! Schema identities and constants remain available regardless
//! of enabled Cargo representation features.
//!
//! Compile-time route availability is independent of the
//! existence of a canonical experimental configuration.
//!
//! A disabled route does not invalidate its experiment identity.
//! It only indicates that the corresponding representation
//! pipeline is unavailable in the current compilation.
//!
//! # Numerical Contract
//!
//! Handcrafted feature values are finite binary64 floating-point
//! values within the inclusive interval [0, 1].
//!
//! Numerical parity tolerances do not expand this domain.
//!
//! # Reproducibility
//!
//! Feature identities, dimensions, numerical conventions and
//! sequence configuration are part of the experimental contract.
//!
//! Incompatible modifications require explicit schema versioning
//! and regeneration of affected research artifacts.
//!
//! This module introduces no external dependencies and performs
//! no heap allocation.

use core::fmt;

// ================================================================
// Canonical schema identity
// ================================================================

/// Canonical model representation schema identifier.
///
/// This identifier versions the representation contract independently
/// of the Cargo package version.
pub const REPRESENTATION_SCHEMA_ID: &str = "aivora-representation-2026-11-29";

/// Numeric revision of the representation schema.
pub const REPRESENTATION_SCHEMA_VERSION: u32 = 1;

/// Number of canonical model input representations.
pub const REPRESENTATION_COUNT: usize = 4;

/// Number of canonical predictive model families.
pub const MODEL_FAMILY_COUNT: usize = 4;

/// Number of canonical experimental configurations.
pub const EXPERIMENT_COUNT: usize = 10;

/// Number of handcrafted factorial configurations.
pub const HANDCRAFTED_EXPERIMENT_COUNT: usize = 9;

/// Number of learned representation configurations.
pub const LEARNED_EXPERIMENT_COUNT: usize = 1;

// ================================================================
// Numerical representation constants
// ================================================================

/// Number of canonical lexical features.
pub const LEXICAL_FEATURE_COUNT: usize = 11;

/// Number of canonical structural features.
pub const STRUCTURAL_FEATURE_COUNT: usize = 11;

/// Number of canonical hybrid features.
pub const HYBRID_FEATURE_COUNT: usize =
    LEXICAL_FEATURE_COUNT + STRUCTURAL_FEATURE_COUNT;

/// Total number of canonical handcrafted feature identities.
pub const CANONICAL_FEATURE_COUNT: usize = HYBRID_FEATURE_COUNT;

/// Global starting index of lexical features.
pub const LEXICAL_FEATURE_OFFSET: usize = 0;

/// Global starting index of structural features.
pub const STRUCTURAL_FEATURE_OFFSET: usize = LEXICAL_FEATURE_COUNT;

/// Number of bytes occupied by one binary64 feature value.
pub const FEATURE_VALUE_BYTES: usize = core::mem::size_of::<f64>();

/// Numerical payload size of a lexical representation.
pub const LEXICAL_PAYLOAD_BYTES: usize =
    LEXICAL_FEATURE_COUNT * FEATURE_VALUE_BYTES;

/// Numerical payload size of a structural representation.
pub const STRUCTURAL_PAYLOAD_BYTES: usize =
    STRUCTURAL_FEATURE_COUNT * FEATURE_VALUE_BYTES;

/// Numerical payload size of a hybrid representation.
pub const HYBRID_PAYLOAD_BYTES: usize =
    HYBRID_FEATURE_COUNT * FEATURE_VALUE_BYTES;

/// Minimum valid handcrafted feature value.
pub const FEATURE_MIN_VALUE: f64 = 0.0;

/// Maximum valid handcrafted feature value.
pub const FEATURE_MAX_VALUE: f64 = 1.0;

/// Absolute numerical parity tolerance for handcrafted features.
pub const FEATURE_PARITY_TOLERANCE: f64 = 1e-12;

/// Number of canonical cosine similarity features.
pub const COSINE_FEATURE_COUNT: usize = 13;

/// Number of canonical Jaccard similarity features.
pub const JACCARD_FEATURE_COUNT: usize = 4;

/// Number of canonical normalized difference features.
pub const DIFFERENCE_FEATURE_COUNT: usize = 5;

/// Number of canonical similarity-oriented features.
pub const SIMILARITY_FEATURE_COUNT: usize =
    COSINE_FEATURE_COUNT + JACCARD_FEATURE_COUNT;

/// Number of canonical distance-oriented features.
pub const DISTANCE_FEATURE_COUNT: usize = DIFFERENCE_FEATURE_COUNT;

// ================================================================
// Canonical feature array types
// ================================================================

/// Fixed-dimensional lexical numerical payload.
///
/// This alias describes storage and dimensionality only.
/// It does not independently enforce numerical validity.
pub type LexicalVector = [f64; LEXICAL_FEATURE_COUNT];

/// Fixed-dimensional structural numerical payload.
///
/// This alias describes storage and dimensionality only.
/// It does not independently enforce numerical validity.
pub type StructuralVector = [f64; STRUCTURAL_FEATURE_COUNT];

/// Fixed-dimensional hybrid numerical payload.
///
/// Lexical values occupy the first eleven positions.
/// Structural values occupy the final eleven positions.
///
/// This alias does not independently enforce numerical validity.
pub type HybridVector = [f64; HYBRID_FEATURE_COUNT];

// ================================================================
// Vocabulary constants
// ================================================================

/// Total number of vocabulary identifier slots.
pub const VOCABULARY_SIZE: usize = 128;

/// Reserved artificial padding token identifier.
pub const PAD_TOKEN_ID: u8 = 0;

/// Reserved unknown token identifier.
pub const UNK_TOKEN_ID: u8 = 1;

/// Number of permanently reserved special token identifiers.
pub const SPECIAL_TOKEN_COUNT: usize = 2;

/// First identifier available for a learned vocabulary token.
pub const FIRST_LEARNED_TOKEN_ID: u8 = 2;

/// Maximum identifier permitted by the canonical vocabulary.
pub const MAX_TOKEN_ID: u8 = 127;

/// Maximum number of learned vocabulary entries.
pub const MAX_LEARNED_TOKENS: usize = VOCABULARY_SIZE - SPECIAL_TOKEN_COUNT;

/// Number of bytes occupied by one native token identifier.
///
/// This is a native representation choice, not a persistent
/// artifact serialization contract.
pub const TOKEN_ID_BYTES: usize = core::mem::size_of::<u8>();

/// Canonical native token identifier storage type.
pub type TokenId = u8;

// ================================================================
// Sequence encoding constants
// ================================================================

/// Fixed number of token positions in an encoded fragment.
pub const SEQUENCE_LENGTH: usize = 1024;

/// Number of prefix tokens retained during truncation.
pub const TRUNCATION_PREFIX_LENGTH: usize = 512;

/// Number of suffix tokens retained during truncation.
pub const TRUNCATION_SUFFIX_LENGTH: usize = 512;

/// Number of segments in an untruncated nonempty sequence.
pub const UNTRUNCATED_SEGMENT_COUNT: usize = 1;

/// Number of retained segments in a truncated sequence.
pub const TRUNCATED_SEGMENT_COUNT: usize = 2;

/// Maximum number of retained lexical segments.
pub const MAX_SEGMENT_COUNT: usize = TRUNCATED_SEGMENT_COUNT;

/// First position of the retained suffix after truncation.
pub const TRUNCATION_SEAM_INDEX: usize = TRUNCATION_PREFIX_LENGTH;

/// Number of bytes in one encoded token identifier array.
///
/// Sequence metadata and masks are excluded.
pub const SEQUENCE_TOKEN_PAYLOAD_BYTES: usize =
    SEQUENCE_LENGTH * TOKEN_ID_BYTES;

/// Number of bytes in two encoded token identifier arrays.
///
/// Sequence metadata and masks are excluded.
pub const PAIR_TOKEN_PAYLOAD_BYTES: usize = 2 * SEQUENCE_TOKEN_PAYLOAD_BYTES;

/// Fixed-dimensional native token identifier array.
///
/// This alias does not independently enforce padding,
/// vocabulary or segment invariants.
pub type TokenSequence = [TokenId; SEQUENCE_LENGTH];

// ================================================================
// Siamese CNN architecture constants
// ================================================================

/// Number of embedding dimensions per token.
pub const CNN_EMBEDDING_DIM: usize = 16;

/// Number of shared convolutional filters.
pub const CNN_FILTER_COUNT: usize = 32;

/// Width of each one-dimensional convolution kernel.
pub const CNN_KERNEL_WIDTH: usize = 3;

/// Convolution stride.
pub const CNN_STRIDE: usize = 1;

/// Maximum number of convolution windows per sequence.
pub const CNN_WINDOW_COUNT: usize = SEQUENCE_LENGTH - CNN_KERNEL_WIDTH + 1;

/// Number of invalid windows crossing the truncation seam.
pub const CNN_SEAM_WINDOW_COUNT: usize = CNN_KERNEL_WIDTH - 1;

/// First convolution window crossing the truncation seam.
pub const CNN_FIRST_SEAM_WINDOW: usize =
    TRUNCATION_SEAM_INDEX - CNN_KERNEL_WIDTH + 1;

/// Last convolution window crossing the truncation seam.
pub const CNN_LAST_SEAM_WINDOW: usize = TRUNCATION_SEAM_INDEX - 1;

/// Maximum valid windows in a truncated encoded sequence.
pub const CNN_TRUNCATED_VALID_WINDOWS: usize =
    CNN_WINDOW_COUNT - CNN_SEAM_WINDOW_COUNT;

/// Number of pooled numerical values per encoded fragment.
pub const CNN_POOLED_DIM: usize = CNN_FILTER_COUNT;

/// Number of inputs to the symmetric comparison head.
pub const CNN_HEAD_INPUT_DIM: usize = CNN_POOLED_DIM;

/// Number of predictive output units.
pub const CNN_OUTPUT_DIM: usize = 1;

/// Number of scalar embedding parameters.
///
/// The reserved PAD embedding row is included in storage.
pub const CNN_EMBEDDING_PARAMETER_COUNT: usize =
    VOCABULARY_SIZE * CNN_EMBEDDING_DIM;

/// Number of scalar convolution weight parameters.
pub const CNN_CONV_WEIGHT_COUNT: usize =
    CNN_FILTER_COUNT * CNN_EMBEDDING_DIM * CNN_KERNEL_WIDTH;

/// Number of scalar convolution bias parameters.
pub const CNN_CONV_BIAS_COUNT: usize = CNN_FILTER_COUNT;

/// Total number of scalar convolution parameters.
pub const CNN_CONV_PARAMETER_COUNT: usize =
    CNN_CONV_WEIGHT_COUNT + CNN_CONV_BIAS_COUNT;

/// Number of scalar comparison head weight parameters.
pub const CNN_HEAD_WEIGHT_COUNT: usize = CNN_HEAD_INPUT_DIM * CNN_OUTPUT_DIM;

/// Number of scalar comparison head bias parameters.
pub const CNN_HEAD_BIAS_COUNT: usize = CNN_OUTPUT_DIM;

/// Total number of comparison head parameters.
pub const CNN_HEAD_PARAMETER_COUNT: usize =
    CNN_HEAD_WEIGHT_COUNT + CNN_HEAD_BIAS_COUNT;

/// Total stored scalar parameters in the shared-weight CNN.
///
/// Parameters are counted once because the two source
/// fragments use the same encoder weights.
pub const CNN_PARAMETER_COUNT: usize = CNN_EMBEDDING_PARAMETER_COUNT
    + CNN_CONV_PARAMETER_COUNT
    + CNN_HEAD_PARAMETER_COUNT;

/// Number of bytes occupied by a binary32 neural parameter.
pub const NEURAL_PARAMETER_BYTES: usize = core::mem::size_of::<f32>();

/// Stored CNN parameter payload size.
///
/// Vocabulary bytes, thresholds, model headers and other
/// deployment metadata are excluded.
pub const CNN_PARAMETER_PAYLOAD_BYTES: usize =
    CNN_PARAMETER_COUNT * NEURAL_PARAMETER_BYTES;

// ================================================================
// Multilayer perceptron architecture constants
// ================================================================

/// Width of the first MLP hidden layer.
pub const MLP_HIDDEN_ONE_DIM: usize = 16;

/// Width of the second MLP hidden layer.
pub const MLP_HIDDEN_TWO_DIM: usize = 8;

/// Number of MLP predictive output units.
pub const MLP_OUTPUT_DIM: usize = 1;

// ================================================================
// Native inference parity constants
// ================================================================

/// Absolute parity tolerance for logistic regression inference.
pub const LOGISTIC_PARITY_TOLERANCE: f64 = 1e-8;

/// Absolute parity tolerance for gradient boosting inference.
pub const BOOSTING_PARITY_TOLERANCE: f64 = 1e-8;

/// Absolute parity tolerance for multilayer perceptron inference.
pub const MLP_PARITY_TOLERANCE: f64 = 1e-5;

/// Absolute parity tolerance for Siamese CNN inference.
pub const CNN_PARITY_TOLERANCE: f64 = 1e-5;

// ================================================================
// Representation identities
// ================================================================

/// Canonical model input representation identity.
///
/// Representation identities remain available even when the
/// associated extraction route is disabled at compile time.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::schema::RepresentationKind;
///
/// assert_eq!(
///     RepresentationKind::Hybrid.feature_count(),
///     Some(22),
/// );
///
/// assert_eq!(
///     RepresentationKind::SequencePair.feature_count(),
///     None,
/// );
/// ```
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum RepresentationKind {
    /// Eleven lexical handcrafted features.
    Lexical = 0,

    /// Eleven structural handcrafted features.
    Structural = 1,

    /// Twenty-two concatenated handcrafted features.
    Hybrid = 2,

    /// Two fixed-length normalized token sequences.
    SequencePair = 3,
}

impl RepresentationKind {
    /// All canonical representations in stable schema order.
    pub const ALL: [Self; REPRESENTATION_COUNT] = [
        Self::Lexical,
        Self::Structural,
        Self::Hybrid,
        Self::SequencePair,
    ];

    /// Returns the stable zero-based representation index.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns the canonical representation name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lexical => "lexical",
            Self::Structural => "structural",
            Self::Hybrid => "hybrid",
            Self::SequencePair => "sequence_pair",
        }
    }

    /// Returns the Cargo feature associated with the route.
    #[must_use]
    pub const fn cargo_feature(self) -> &'static str {
        match self {
            Self::Lexical => "lexical",
            Self::Structural => "structural",
            Self::Hybrid => "hybrid",
            Self::SequencePair => "sequence",
        }
    }

    /// Returns the canonical representation description.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::Lexical => "Canonical lexical handcrafted features",
            Self::Structural => "Canonical AST-derived handcrafted features",
            Self::Hybrid => "Concatenated lexical and structural features",
            Self::SequencePair => "Paired normalized token sequences",
        }
    }

    /// Returns the handcrafted feature count, if applicable.
    ///
    /// Sequence representations do not have a handcrafted
    /// numerical feature dimension.
    #[must_use]
    pub const fn feature_count(self) -> Option<usize> {
        match self {
            Self::Lexical => Some(LEXICAL_FEATURE_COUNT),
            Self::Structural => Some(STRUCTURAL_FEATURE_COUNT),
            Self::Hybrid => Some(HYBRID_FEATURE_COUNT),
            Self::SequencePair => None,
        }
    }

    /// Returns the handcrafted numerical payload size.
    ///
    /// Sequence metadata and token storage are not represented
    /// by this method.
    #[must_use]
    pub const fn feature_payload_bytes(self) -> Option<usize> {
        match self {
            Self::Lexical => Some(LEXICAL_PAYLOAD_BYTES),
            Self::Structural => Some(STRUCTURAL_PAYLOAD_BYTES),
            Self::Hybrid => Some(HYBRID_PAYLOAD_BYTES),
            Self::SequencePair => None,
        }
    }

    /// Returns the corresponding global feature index range.
    ///
    /// The returned range is half-open.
    #[must_use]
    pub const fn feature_range(self) -> Option<core::ops::Range<usize>> {
        match self {
            Self::Lexical => {
                Some(LEXICAL_FEATURE_OFFSET..STRUCTURAL_FEATURE_OFFSET)
            }
            Self::Structural => {
                Some(STRUCTURAL_FEATURE_OFFSET..CANONICAL_FEATURE_COUNT)
            }
            Self::Hybrid => Some(0..CANONICAL_FEATURE_COUNT),
            Self::SequencePair => None,
        }
    }

    /// Returns whether this is a handcrafted representation.
    #[must_use]
    pub const fn is_handcrafted(self) -> bool {
        !self.is_sequence()
    }

    /// Returns whether this is a token sequence representation.
    #[must_use]
    pub const fn is_sequence(self) -> bool {
        matches!(self, Self::SequencePair)
    }

    /// Returns whether lexical feature extraction is required.
    #[must_use]
    pub const fn requires_lexical_features(self) -> bool {
        matches!(self, Self::Lexical | Self::Hybrid)
    }

    /// Returns whether structural feature extraction is required.
    #[must_use]
    pub const fn requires_structural_features(self) -> bool {
        matches!(self, Self::Structural | Self::Hybrid)
    }

    /// Returns whether normalized token encoding is required.
    #[must_use]
    pub const fn requires_sequence_encoding(self) -> bool {
        matches!(self, Self::SequencePair)
    }

    /// Returns whether canonical lexical tokenization is required.
    ///
    /// Shared input validation alone does not constitute lexical
    /// tokenization.
    #[must_use]
    pub const fn requires_tokenization(self) -> bool {
        matches!(self, Self::Lexical | Self::Hybrid | Self::SequencePair,)
    }

    /// Returns whether a supplied model family accepts this input.
    #[must_use]
    pub const fn supports_model(self, family: ModelFamily) -> bool {
        match family {
            ModelFamily::SiameseCnn => self.is_sequence(),
            ModelFamily::LogisticRegression
            | ModelFamily::GradientBoosting
            | ModelFamily::MultilayerPerceptron => self.is_handcrafted(),
        }
    }

    /// Returns whether the corresponding Cargo feature is enabled.
    ///
    /// This reports the compile-time configuration rather than
    /// claiming that the route has passed runtime verification.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        match self {
            Self::Lexical => cfg!(feature = "lexical"),
            Self::Structural => {
                cfg!(feature = "structural")
            }
            Self::Hybrid => cfg!(feature = "hybrid"),
            Self::SequencePair => {
                cfg!(feature = "sequence")
            }
        }
    }

    /// Resolves a canonical representation from its index.
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::Lexical),
            1 => Some(Self::Structural),
            2 => Some(Self::Hybrid),
            3 => Some(Self::SequencePair),
            _ => None,
        }
    }

    /// Resolves a canonical representation name.
    ///
    /// Lookup is exact and case-sensitive.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::iter().find(|kind| kind.name() == name)
    }

    /// Iterates over all canonical representation identities.
    pub fn iter() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        Self::ALL.into_iter()
    }
}

impl fmt::Display for RepresentationKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl From<RepresentationKind> for usize {
    fn from(kind: RepresentationKind) -> Self {
        kind.index()
    }
}

// ================================================================
// Predictive model family identities
// ================================================================

/// Canonical predictive model family.
///
/// Model families describe predictive architectures rather
/// than their fitted parameters or experimental configuration.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::schema::ModelFamily;
///
/// assert!(
///     ModelFamily::LogisticRegression.is_handcrafted()
/// );
///
/// assert!(ModelFamily::SiameseCnn.is_neural());
/// ```
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ModelFamily {
    /// Binary logistic regression.
    LogisticRegression = 0,

    /// Gradient-boosted regression-tree ensemble.
    GradientBoosting = 1,

    /// Compact multilayer perceptron.
    MultilayerPerceptron = 2,

    /// Shared-weight Siamese one-dimensional CNN.
    SiameseCnn = 3,
}

impl ModelFamily {
    /// All canonical predictive families in stable order.
    pub const ALL: [Self; MODEL_FAMILY_COUNT] = [
        Self::LogisticRegression,
        Self::GradientBoosting,
        Self::MultilayerPerceptron,
        Self::SiameseCnn,
    ];

    /// Returns the stable zero-based family index.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns the canonical model family name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::LogisticRegression => "logistic_regression",
            Self::GradientBoosting => "gradient_boosting",
            Self::MultilayerPerceptron => "multilayer_perceptron",
            Self::SiameseCnn => "siamese_cnn",
        }
    }

    /// Returns the short canonical family identifier.
    #[must_use]
    pub const fn abbreviation(self) -> &'static str {
        match self {
            Self::LogisticRegression => "LR",
            Self::GradientBoosting => "GB",
            Self::MultilayerPerceptron => "MLP",
            Self::SiameseCnn => "CNN",
        }
    }

    /// Returns whether the model consumes handcrafted features.
    #[must_use]
    pub const fn is_handcrafted(self) -> bool {
        !self.is_sequence()
    }

    /// Returns whether the model consumes token sequences.
    #[must_use]
    pub const fn is_sequence(self) -> bool {
        matches!(self, Self::SiameseCnn)
    }

    /// Returns whether the model is a neural architecture.
    #[must_use]
    pub const fn is_neural(self) -> bool {
        matches!(self, Self::MultilayerPerceptron | Self::SiameseCnn,)
    }

    /// Returns whether the model uses a linear predictor.
    #[must_use]
    pub const fn is_linear(self) -> bool {
        matches!(self, Self::LogisticRegression)
    }

    /// Returns whether the model is a tree ensemble.
    #[must_use]
    pub const fn is_tree_ensemble(self) -> bool {
        matches!(self, Self::GradientBoosting)
    }

    /// Returns the absolute inference parity tolerance.
    ///
    /// This is a score/logit agreement requirement, not an
    /// accuracy, calibration or classification guarantee.
    #[must_use]
    pub const fn parity_tolerance(self) -> f64 {
        match self {
            Self::LogisticRegression => LOGISTIC_PARITY_TOLERANCE,
            Self::GradientBoosting => BOOSTING_PARITY_TOLERANCE,
            Self::MultilayerPerceptron => MLP_PARITY_TOLERANCE,
            Self::SiameseCnn => CNN_PARITY_TOLERANCE,
        }
    }

    /// Returns whether the supplied representation is supported.
    #[must_use]
    pub const fn supports_representation(
        self,
        representation: RepresentationKind,
    ) -> bool {
        representation.supports_model(self)
    }

    /// Resolves a model family from its canonical index.
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::LogisticRegression),
            1 => Some(Self::GradientBoosting),
            2 => Some(Self::MultilayerPerceptron),
            3 => Some(Self::SiameseCnn),
            _ => None,
        }
    }

    /// Resolves a canonical model family name.
    ///
    /// Lookup is exact and case-sensitive.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::iter().find(|family| family.name() == name)
    }

    /// Resolves a canonical model family abbreviation.
    #[must_use]
    pub fn from_abbreviation(value: &str) -> Option<Self> {
        Self::iter().find(|family| family.abbreviation() == value)
    }

    /// Iterates over all canonical model families.
    pub fn iter() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        Self::ALL.into_iter()
    }
}

impl fmt::Display for ModelFamily {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl From<ModelFamily> for usize {
    fn from(family: ModelFamily) -> Self {
        family.index()
    }
}

// ================================================================
// Experimental configuration identities
// ================================================================

/// Canonical experimental configuration identity.
///
/// An experiment combines one representation with one predictive
/// model family.
///
/// An experiment identity does not identify a particular training
/// run, random seed, fitted checkpoint or decision threshold.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::schema::{
///     ExperimentId,
///     ModelFamily,
///     RepresentationKind,
/// };
///
/// let experiment = ExperimentId::E07;
///
/// assert_eq!(experiment.id(), "E07");
///
/// assert_eq!(
///     experiment.representation(),
///     RepresentationKind::Hybrid,
/// );
///
/// assert_eq!(
///     experiment.model_family(),
///     ModelFamily::LogisticRegression,
/// );
///
/// assert_eq!(experiment.feature_count(), Some(22));
/// ```
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ExperimentId {
    /// Lexical logistic regression.
    E01 = 1,

    /// Lexical gradient boosting.
    E02 = 2,

    /// Lexical multilayer perceptron.
    E03 = 3,

    /// Structural logistic regression.
    E04 = 4,

    /// Structural gradient boosting.
    E05 = 5,

    /// Structural multilayer perceptron.
    E06 = 6,

    /// Hybrid logistic regression.
    E07 = 7,

    /// Hybrid gradient boosting.
    E08 = 8,

    /// Hybrid multilayer perceptron.
    E09 = 9,

    /// Siamese convolutional token sequence model.
    E10 = 10,
}

impl ExperimentId {
    /// All canonical experiments in stable numerical order.
    pub const ALL: [Self; EXPERIMENT_COUNT] = [
        Self::E01,
        Self::E02,
        Self::E03,
        Self::E04,
        Self::E05,
        Self::E06,
        Self::E07,
        Self::E08,
        Self::E09,
        Self::E10,
    ];

    /// Returns the one-based experimental configuration number.
    #[must_use]
    pub const fn number(self) -> usize {
        self as usize
    }

    /// Returns the zero-based experimental configuration index.
    #[must_use]
    pub const fn index(self) -> usize {
        self.number() - 1
    }

    /// Returns the canonical experimental identifier.
    #[must_use]
    pub const fn id(self) -> &'static str {
        match self {
            Self::E01 => "E01",
            Self::E02 => "E02",
            Self::E03 => "E03",
            Self::E04 => "E04",
            Self::E05 => "E05",
            Self::E06 => "E06",
            Self::E07 => "E07",
            Self::E08 => "E08",
            Self::E09 => "E09",
            Self::E10 => "E10",
        }
    }

    /// Returns the canonical model input representation.
    #[must_use]
    pub const fn representation(self) -> RepresentationKind {
        match self {
            Self::E01 | Self::E02 | Self::E03 => RepresentationKind::Lexical,
            Self::E04 | Self::E05 | Self::E06 => RepresentationKind::Structural,
            Self::E07 | Self::E08 | Self::E09 => RepresentationKind::Hybrid,
            Self::E10 => RepresentationKind::SequencePair,
        }
    }

    /// Returns the canonical predictive model family.
    #[must_use]
    pub const fn model_family(self) -> ModelFamily {
        match self {
            Self::E01 | Self::E04 | Self::E07 => {
                ModelFamily::LogisticRegression
            }
            Self::E02 | Self::E05 | Self::E08 => ModelFamily::GradientBoosting,
            Self::E03 | Self::E06 | Self::E09 => {
                ModelFamily::MultilayerPerceptron
            }
            Self::E10 => ModelFamily::SiameseCnn,
        }
    }

    /// Returns the experiment's canonical descriptive name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::E01 => "lexical_logistic",
            Self::E02 => "lexical_boosting",
            Self::E03 => "lexical_mlp",
            Self::E04 => "structural_logistic",
            Self::E05 => "structural_boosting",
            Self::E06 => "structural_mlp",
            Self::E07 => "hybrid_logistic",
            Self::E08 => "hybrid_boosting",
            Self::E09 => "hybrid_mlp",
            Self::E10 => "siamese_cnn",
        }
    }

    /// Returns whether this is a handcrafted factorial experiment.
    #[must_use]
    pub const fn is_handcrafted(self) -> bool {
        self.representation().is_handcrafted()
    }

    /// Returns whether this is the learned sequence experiment.
    #[must_use]
    pub const fn is_sequence(self) -> bool {
        self.representation().is_sequence()
    }

    /// Returns whether the predictive architecture is neural.
    #[must_use]
    pub const fn is_neural(self) -> bool {
        self.model_family().is_neural()
    }

    /// Returns the handcrafted numerical input dimension.
    #[must_use]
    pub const fn feature_count(self) -> Option<usize> {
        self.representation().feature_count()
    }

    /// Returns the handcrafted numerical input payload size.
    #[must_use]
    pub const fn feature_payload_bytes(self) -> Option<usize> {
        self.representation().feature_payload_bytes()
    }

    /// Returns the required global handcrafted feature range.
    #[must_use]
    pub const fn feature_range(self) -> Option<core::ops::Range<usize>> {
        self.representation().feature_range()
    }

    /// Returns the native inference parity tolerance.
    #[must_use]
    pub const fn parity_tolerance(self) -> f64 {
        self.model_family().parity_tolerance()
    }

    /// Returns whether the representation route is compiled in.
    ///
    /// This does not indicate that a trained predictive model
    /// is available.
    #[must_use]
    pub const fn is_representation_enabled(self) -> bool {
        self.representation().is_enabled()
    }

    /// Resolves a canonical experiment number.
    #[must_use]
    pub const fn from_number(number: usize) -> Option<Self> {
        match number {
            1 => Some(Self::E01),
            2 => Some(Self::E02),
            3 => Some(Self::E03),
            4 => Some(Self::E04),
            5 => Some(Self::E05),
            6 => Some(Self::E06),
            7 => Some(Self::E07),
            8 => Some(Self::E08),
            9 => Some(Self::E09),
            10 => Some(Self::E10),
            _ => None,
        }
    }

    /// Resolves a zero-based experimental configuration index.
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index.checked_add(1) {
            Some(number) => Self::from_number(number),
            None => None,
        }
    }

    /// Resolves an exact canonical experimental identifier.
    ///
    /// Lowercase aliases, whitespace and noncanonical numeric
    /// formatting are rejected.
    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        Self::iter().find(|experiment| experiment.id() == id)
    }

    /// Resolves a canonical experimental descriptive name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::iter().find(|experiment| experiment.name() == name)
    }

    /// Resolves an experiment from representation and model family.
    ///
    /// Unsupported combinations return `None`.
    ///
    /// Compile-time route availability does not affect identity
    /// resolution.
    #[must_use]
    pub const fn from_configuration(
        representation: RepresentationKind,
        family: ModelFamily,
    ) -> Option<Self> {
        use ModelFamily::{
            GradientBoosting, LogisticRegression, MultilayerPerceptron,
            SiameseCnn,
        };

        use RepresentationKind::{Hybrid, Lexical, SequencePair, Structural};

        match (representation, family) {
            (Lexical, LogisticRegression) => Some(Self::E01),
            (Lexical, GradientBoosting) => Some(Self::E02),
            (Lexical, MultilayerPerceptron) => Some(Self::E03),

            (Structural, LogisticRegression) => Some(Self::E04),
            (Structural, GradientBoosting) => Some(Self::E05),
            (Structural, MultilayerPerceptron) => Some(Self::E06),

            (Hybrid, LogisticRegression) => Some(Self::E07),
            (Hybrid, GradientBoosting) => Some(Self::E08),
            (Hybrid, MultilayerPerceptron) => Some(Self::E09),

            (SequencePair, SiameseCnn) => Some(Self::E10),

            _ => None,
        }
    }

    /// Iterates over all canonical experimental configurations.
    pub fn iter() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        Self::ALL.into_iter()
    }
}

impl fmt::Display for ExperimentId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.id())
    }
}

impl From<ExperimentId> for usize {
    /// Converts an experiment to its zero-based schema index.
    fn from(experiment: ExperimentId) -> Self {
        experiment.index()
    }
}

// ================================================================
// Feature operation identities
// ================================================================

/// Mathematical operation associated with a handcrafted feature.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeatureOperation {
    /// Cosine similarity over frequency distributions.
    Cosine = 0,

    /// Jaccard similarity over unique feature keys.
    Jaccard = 1,

    /// Normalized unsigned cardinality difference.
    NormalizedDifference = 2,
}

impl FeatureOperation {
    /// Returns the canonical mathematical operation name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::Jaccard => "jaccard",
            Self::NormalizedDifference => "normalized_difference",
        }
    }

    /// Returns the mathematical orientation of the operation.
    #[must_use]
    pub const fn orientation(self) -> FeatureOrientation {
        match self {
            Self::Cosine | Self::Jaccard => FeatureOrientation::Similarity,
            Self::NormalizedDifference => FeatureOrientation::Distance,
        }
    }

    /// Returns whether the operation measures similarity.
    #[must_use]
    pub const fn is_similarity(self) -> bool {
        self.orientation().is_similarity()
    }

    /// Returns whether the operation measures distance.
    #[must_use]
    pub const fn is_distance(self) -> bool {
        self.orientation().is_distance()
    }
}

impl fmt::Display for FeatureOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Mathematical orientation of a handcrafted feature.
///
/// Orientation describes how the numerical feature changes.
/// It does not specify the learned predictive coefficient.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum FeatureOrientation {
    /// Larger values indicate greater measured similarity.
    Similarity = 0,

    /// Larger values indicate greater measured difference.
    Distance = 1,
}

impl FeatureOrientation {
    /// Returns the canonical feature orientation name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Similarity => "similarity",
            Self::Distance => "distance",
        }
    }

    /// Returns whether this is a similarity orientation.
    #[must_use]
    pub const fn is_similarity(self) -> bool {
        matches!(self, Self::Similarity)
    }

    /// Returns whether this is a distance orientation.
    #[must_use]
    pub const fn is_distance(self) -> bool {
        matches!(self, Self::Distance)
    }
}

impl fmt::Display for FeatureOrientation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

// ================================================================
// Canonical global feature identities
// ================================================================

/// Canonical handcrafted feature identity.
///
/// Discriminants correspond to global zero-based feature indices.
///
/// Lexical features occupy indices 0 through 10.
/// Structural features occupy indices 11 through 21.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::schema::CanonicalFeature;
///
/// let feature = CanonicalFeature::AstNodeCosine;
///
/// assert_eq!(feature.id(), "F12");
/// assert_eq!(feature.index(), 11);
/// assert_eq!(feature.local_index(), 0);
/// assert!(feature.is_structural());
/// ```
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CanonicalFeature {
    /// F01: normalized token cosine similarity.
    TokenCosine = 0,

    /// F02: normalized bigram cosine similarity.
    BigramCosine = 1,

    /// F03: normalized trigram cosine similarity.
    TrigramCosine = 2,

    /// F04: normalized token Jaccard similarity.
    TokenJaccard = 3,

    /// F05: normalized bigram Jaccard similarity.
    BigramJaccard = 4,

    /// F06: raw bigram cosine similarity.
    RawBigramCosine = 5,

    /// F07: normalized lexical line cosine similarity.
    LineCosine = 6,

    /// F08: indentation histogram cosine similarity.
    IndentCosine = 7,

    /// F09: normalized source byte-count difference.
    ByteDifference = 8,

    /// F10: normalized lexical token-count difference.
    TokenDifference = 9,

    /// F11: normalized lexical line-count difference.
    LineDifference = 10,

    /// F12: canonical AST node-label cosine similarity.
    AstNodeCosine = 11,

    /// F13: canonical AST node-label Jaccard similarity.
    AstNodeJaccard = 12,

    /// F14: canonical AST edge cosine similarity.
    AstEdgeCosine = 13,

    /// F15: canonical AST subtree fingerprint Jaccard similarity.
    AstSubtreeJaccard = 14,

    /// F16: canonical AST structural path cosine similarity.
    AstPathCosine = 15,

    /// F17: canonical AST depth histogram cosine similarity.
    AstDepthCosine = 16,

    /// F18: normalized canonical AST node-count difference.
    AstNodeDifference = 17,

    /// F19: normalized canonical AST maximum-depth difference.
    AstMaxDepthDifference = 18,

    /// F20: canonical AST branch signature cosine similarity.
    AstBranchCosine = 19,

    /// F21: canonical AST loop signature cosine similarity.
    AstLoopCosine = 20,

    /// F22: canonical AST operator histogram cosine similarity.
    AstOperatorCosine = 21,
}

impl CanonicalFeature {
    /// All handcrafted features in canonical global order.
    pub const ALL: [Self; CANONICAL_FEATURE_COUNT] = [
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
        Self::AstNodeCosine,
        Self::AstNodeJaccard,
        Self::AstEdgeCosine,
        Self::AstSubtreeJaccard,
        Self::AstPathCosine,
        Self::AstDepthCosine,
        Self::AstNodeDifference,
        Self::AstMaxDepthDifference,
        Self::AstBranchCosine,
        Self::AstLoopCosine,
        Self::AstOperatorCosine,
    ];

    /// Returns the global zero-based feature index.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns the global one-based feature number.
    #[must_use]
    pub const fn number(self) -> usize {
        self.index() + 1
    }

    /// Returns the canonical experimental feature identifier.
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
            Self::AstNodeCosine => "F12",
            Self::AstNodeJaccard => "F13",
            Self::AstEdgeCosine => "F14",
            Self::AstSubtreeJaccard => "F15",
            Self::AstPathCosine => "F16",
            Self::AstDepthCosine => "F17",
            Self::AstNodeDifference => "F18",
            Self::AstMaxDepthDifference => "F19",
            Self::AstBranchCosine => "F20",
            Self::AstLoopCosine => "F21",
            Self::AstOperatorCosine => "F22",
        }
    }

    /// Returns the canonical feature column name.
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
            Self::AstNodeCosine => "ast_node_cosine",
            Self::AstNodeJaccard => "ast_node_jaccard",
            Self::AstEdgeCosine => "ast_edge_cosine",
            Self::AstSubtreeJaccard => "ast_subtree_jaccard",
            Self::AstPathCosine => "ast_path_cosine",
            Self::AstDepthCosine => "ast_depth_cosine",
            Self::AstNodeDifference => "ast_node_difference",
            Self::AstMaxDepthDifference => "ast_max_depth_difference",
            Self::AstBranchCosine => "ast_branch_cosine",
            Self::AstLoopCosine => "ast_loop_cosine",
            Self::AstOperatorCosine => "ast_operator_cosine",
        }
    }

    /// Returns the canonical feature description.
    #[must_use]
    pub const fn description(self) -> &'static str {
        match self {
            Self::TokenCosine => "Normalized token frequency similarity",
            Self::BigramCosine => "Normalized bigram frequency similarity",
            Self::TrigramCosine => "Normalized trigram frequency similarity",
            Self::TokenJaccard => "Normalized unique token overlap",
            Self::BigramJaccard => "Normalized unique bigram overlap",
            Self::RawBigramCosine => "Raw bigram frequency similarity",
            Self::LineCosine => "Normalized lexical line frequency similarity",
            Self::IndentCosine => "Lexical indentation frequency similarity",
            Self::ByteDifference => "Relative original source byte difference",
            Self::TokenDifference => {
                "Relative emitted lexical token difference"
            }
            Self::LineDifference => "Relative emitted lexical line difference",
            Self::AstNodeCosine => {
                "Canonical AST node-label frequency similarity"
            }
            Self::AstNodeJaccard => "Canonical AST unique node-label overlap",
            Self::AstEdgeCosine => "Canonical AST labeled edge similarity",
            Self::AstSubtreeJaccard => {
                "Canonical AST subtree fingerprint overlap"
            }
            Self::AstPathCosine => "Canonical AST three-node path similarity",
            Self::AstDepthCosine => {
                "Canonical AST depth distribution similarity"
            }
            Self::AstNodeDifference => {
                "Relative canonical AST node-count difference"
            }
            Self::AstMaxDepthDifference => {
                "Relative canonical AST maximum-depth difference"
            }
            Self::AstBranchCosine => {
                "Canonical AST branch signature similarity"
            }
            Self::AstLoopCosine => "Canonical AST loop signature similarity",
            Self::AstOperatorCosine => {
                "Canonical AST operator frequency similarity"
            }
        }
    }

    /// Returns the mathematical operation associated with the feature.
    #[must_use]
    pub const fn operation(self) -> FeatureOperation {
        match self {
            Self::TokenJaccard
            | Self::BigramJaccard
            | Self::AstNodeJaccard
            | Self::AstSubtreeJaccard => FeatureOperation::Jaccard,

            Self::ByteDifference
            | Self::TokenDifference
            | Self::LineDifference
            | Self::AstNodeDifference
            | Self::AstMaxDepthDifference => {
                FeatureOperation::NormalizedDifference
            }

            Self::TokenCosine
            | Self::BigramCosine
            | Self::TrigramCosine
            | Self::RawBigramCosine
            | Self::LineCosine
            | Self::IndentCosine
            | Self::AstNodeCosine
            | Self::AstEdgeCosine
            | Self::AstPathCosine
            | Self::AstDepthCosine
            | Self::AstBranchCosine
            | Self::AstLoopCosine
            | Self::AstOperatorCosine => FeatureOperation::Cosine,
        }
    }

    /// Returns the mathematical orientation of this feature.
    #[must_use]
    pub const fn orientation(self) -> FeatureOrientation {
        self.operation().orientation()
    }

    /// Returns whether this feature measures similarity.
    #[must_use]
    pub const fn is_similarity(self) -> bool {
        self.orientation().is_similarity()
    }

    /// Returns whether this feature measures distance.
    #[must_use]
    pub const fn is_distance(self) -> bool {
        self.orientation().is_distance()
    }

    /// Returns whether the feature originates from lexical analysis.
    #[must_use]
    pub const fn is_lexical(self) -> bool {
        self.index() < STRUCTURAL_FEATURE_OFFSET
    }

    /// Returns whether the feature originates from AST analysis.
    #[must_use]
    pub const fn is_structural(self) -> bool {
        !self.is_lexical()
    }

    /// Returns the feature's originating representation.
    ///
    /// Hybrid is not an originating extraction family because
    /// it concatenates existing lexical and structural features.
    #[must_use]
    pub const fn origin(self) -> RepresentationKind {
        if self.is_lexical() {
            RepresentationKind::Lexical
        } else {
            RepresentationKind::Structural
        }
    }

    /// Returns the feature index within its originating vector.
    #[must_use]
    pub const fn local_index(self) -> usize {
        if self.is_lexical() {
            self.index()
        } else {
            self.index() - STRUCTURAL_FEATURE_OFFSET
        }
    }

    /// Returns the feature index within a requested representation.
    ///
    /// Returns `None` when the requested representation does not
    /// contain the feature.
    #[must_use]
    pub const fn index_in(
        self,
        representation: RepresentationKind,
    ) -> Option<usize> {
        match representation {
            RepresentationKind::Lexical => {
                if self.is_lexical() {
                    Some(self.local_index())
                } else {
                    None
                }
            }

            RepresentationKind::Structural => {
                if self.is_structural() {
                    Some(self.local_index())
                } else {
                    None
                }
            }

            RepresentationKind::Hybrid => Some(self.index()),

            RepresentationKind::SequencePair => None,
        }
    }

    /// Returns whether the requested representation contains
    /// this feature.
    #[must_use]
    pub const fn belongs_to(self, representation: RepresentationKind) -> bool {
        self.index_in(representation).is_some()
    }

    /// Resolves a canonical feature from its global index.
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        if index < CANONICAL_FEATURE_COUNT {
            Some(Self::ALL[index])
        } else {
            None
        }
    }

    /// Resolves a canonical feature from its global number.
    #[must_use]
    pub const fn from_number(number: usize) -> Option<Self> {
        match number.checked_sub(1) {
            Some(index) => Self::from_index(index),
            None => None,
        }
    }

    /// Resolves a feature from an exact canonical identifier.
    #[must_use]
    pub fn from_id(id: &str) -> Option<Self> {
        Self::iter().find(|feature| feature.id() == id)
    }

    /// Resolves a feature from an exact canonical column name.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::iter().find(|feature| feature.name() == name)
    }

    /// Resolves a feature from a representation-local index.
    #[must_use]
    pub const fn from_local_index(
        representation: RepresentationKind,
        index: usize,
    ) -> Option<Self> {
        match representation {
            RepresentationKind::Lexical => {
                if index < LEXICAL_FEATURE_COUNT {
                    Self::from_index(index)
                } else {
                    None
                }
            }

            RepresentationKind::Structural => {
                if index < STRUCTURAL_FEATURE_COUNT {
                    Self::from_index(STRUCTURAL_FEATURE_OFFSET + index)
                } else {
                    None
                }
            }

            RepresentationKind::Hybrid => Self::from_index(index),

            RepresentationKind::SequencePair => None,
        }
    }

    /// Iterates over all canonical handcrafted features.
    pub fn iter() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        Self::ALL.into_iter()
    }
}

impl fmt::Display for CanonicalFeature {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl From<CanonicalFeature> for usize {
    fn from(feature: CanonicalFeature) -> Self {
        feature.index()
    }
}

// ================================================================
// Canonical feature metadata collections
// ================================================================

/// All canonical handcrafted feature identities.
pub const FEATURES: [CanonicalFeature; CANONICAL_FEATURE_COUNT] =
    CanonicalFeature::ALL;

/// All canonical feature identifiers in global order.
pub const FEATURE_IDS: [&str; CANONICAL_FEATURE_COUNT] = collect_feature_ids();

/// All canonical feature column names in global order.
pub const FEATURE_NAMES: [&str; CANONICAL_FEATURE_COUNT] =
    collect_feature_names();

/// Canonical lexical feature identities in local order.
pub const LEXICAL_FEATURES: [CanonicalFeature; LEXICAL_FEATURE_COUNT] =
    collect_lexical_features();

/// Canonical structural feature identities in local order.
pub const STRUCTURAL_FEATURES: [CanonicalFeature; STRUCTURAL_FEATURE_COUNT] =
    collect_structural_features();

const fn collect_feature_ids() -> [&'static str; CANONICAL_FEATURE_COUNT] {
    let mut output = [""; CANONICAL_FEATURE_COUNT];
    let mut index = 0;

    while index < CANONICAL_FEATURE_COUNT {
        output[index] = FEATURES[index].id();
        index += 1;
    }

    output
}

const fn collect_feature_names() -> [&'static str; CANONICAL_FEATURE_COUNT] {
    let mut output = [""; CANONICAL_FEATURE_COUNT];
    let mut index = 0;

    while index < CANONICAL_FEATURE_COUNT {
        output[index] = FEATURES[index].name();
        index += 1;
    }

    output
}

const fn collect_lexical_features() -> [CanonicalFeature; LEXICAL_FEATURE_COUNT]
{
    let mut output = [CanonicalFeature::TokenCosine; LEXICAL_FEATURE_COUNT];

    let mut index = 0;

    while index < LEXICAL_FEATURE_COUNT {
        output[index] = FEATURES[index];
        index += 1;
    }

    output
}

const fn collect_structural_features()
-> [CanonicalFeature; STRUCTURAL_FEATURE_COUNT] {
    let mut output =
        [CanonicalFeature::AstNodeCosine; STRUCTURAL_FEATURE_COUNT];

    let mut index = 0;

    while index < STRUCTURAL_FEATURE_COUNT {
        output[index] = FEATURES[STRUCTURAL_FEATURE_OFFSET + index];

        index += 1;
    }

    output
}

// ================================================================
// Canonical representation metadata access
// ================================================================

/// Returns handcrafted feature identities for a representation.
///
/// Sequence representations return an empty slice because they
/// do not contain handcrafted numerical features.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::schema::{
///     RepresentationKind,
///     features_for,
/// };
///
/// assert_eq!(
///     features_for(RepresentationKind::Hybrid).len(),
///     22,
/// );
///
/// assert!(
///     features_for(RepresentationKind::SequencePair)
///         .is_empty()
/// );
/// ```
#[must_use]
pub fn features_for(
    representation: RepresentationKind,
) -> &'static [CanonicalFeature] {
    match representation {
        RepresentationKind::Lexical => &LEXICAL_FEATURES,
        RepresentationKind::Structural => &STRUCTURAL_FEATURES,
        RepresentationKind::Hybrid => &FEATURES,
        RepresentationKind::SequencePair => &[],
    }
}

/// Returns the canonical feature names for a representation.
#[must_use]
pub fn feature_names_for(
    representation: RepresentationKind,
) -> &'static [&'static str] {
    match representation {
        RepresentationKind::Lexical => &FEATURE_NAMES[..LEXICAL_FEATURE_COUNT],
        RepresentationKind::Structural => {
            &FEATURE_NAMES[STRUCTURAL_FEATURE_OFFSET..]
        }
        RepresentationKind::Hybrid => &FEATURE_NAMES,
        RepresentationKind::SequencePair => &[],
    }
}

/// Returns the canonical feature identifiers for a representation.
#[must_use]
pub fn feature_ids_for(
    representation: RepresentationKind,
) -> &'static [&'static str] {
    match representation {
        RepresentationKind::Lexical => &FEATURE_IDS[..LEXICAL_FEATURE_COUNT],
        RepresentationKind::Structural => {
            &FEATURE_IDS[STRUCTURAL_FEATURE_OFFSET..]
        }
        RepresentationKind::Hybrid => &FEATURE_IDS,
        RepresentationKind::SequencePair => &[],
    }
}

/// Iterates over representation identities enabled in this build.
///
/// The iteration preserves canonical representation order.
pub fn enabled_representations() -> impl Iterator<Item = RepresentationKind> {
    RepresentationKind::iter().filter(|kind| kind.is_enabled())
}

/// Iterates over experiments whose representation routes are enabled.
///
/// This does not establish the availability of trained models.
pub fn enabled_experiments() -> impl Iterator<Item = ExperimentId> {
    ExperimentId::iter()
        .filter(|experiment| experiment.is_representation_enabled())
}

// ================================================================
// Vocabulary and sequence schema helpers
// ================================================================

/// Returns whether a token identifier is within vocabulary capacity.
///
/// This does not establish whether a learned identifier has been
/// assigned to a token in a specific vocabulary artifact.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::schema::is_valid_token_id;
///
/// assert!(is_valid_token_id(0));
/// assert!(is_valid_token_id(127));
/// assert!(!is_valid_token_id(128));
/// ```
#[must_use]
pub const fn is_valid_token_id(id: TokenId) -> bool {
    id <= MAX_TOKEN_ID
}

/// Returns whether an identifier denotes artificial padding.
#[must_use]
pub const fn is_padding_id(id: TokenId) -> bool {
    id == PAD_TOKEN_ID
}

/// Returns whether an identifier denotes an unknown token.
#[must_use]
pub const fn is_unknown_id(id: TokenId) -> bool {
    id == UNK_TOKEN_ID
}

/// Returns whether an identifier occupies a special token slot.
#[must_use]
pub const fn is_special_token_id(id: TokenId) -> bool {
    is_padding_id(id) || is_unknown_id(id)
}

/// Returns whether an identifier occupies the learned-token range.
///
/// A true result does not guarantee that the corresponding slot
/// is assigned in the supplied vocabulary.
#[must_use]
pub const fn is_learned_token_id(id: TokenId) -> bool {
    id >= FIRST_LEARNED_TOKEN_ID && id <= MAX_TOKEN_ID
}

/// Returns whether an identifier can represent a real token.
///
/// PAD cannot represent a real token. UNK can.
///
/// Assignment of learned identifier slots must be validated
/// separately by the vocabulary implementation.
#[must_use]
pub const fn is_real_token_id(id: TokenId) -> bool {
    is_valid_token_id(id) && !is_padding_id(id)
}

/// Returns whether a source token count requires truncation.
#[must_use]
pub const fn requires_truncation(token_count: usize) -> bool {
    token_count > SEQUENCE_LENGTH
}

/// Returns the number of retained real token positions.
#[must_use]
pub const fn retained_token_count(token_count: usize) -> usize {
    if requires_truncation(token_count) {
        SEQUENCE_LENGTH
    } else {
        token_count
    }
}

/// Returns the number of discarded source tokens.
#[must_use]
pub const fn discarded_token_count(token_count: usize) -> usize {
    token_count.saturating_sub(SEQUENCE_LENGTH)
}

/// Returns the number of required artificial padding positions.
#[must_use]
pub const fn padding_token_count(token_count: usize) -> usize {
    SEQUENCE_LENGTH - retained_token_count(token_count)
}

/// Returns the number of retained nonempty lexical segments.
///
/// Empty sequences contain zero real segments.
#[must_use]
pub const fn retained_segment_count(token_count: usize) -> usize {
    if token_count == 0 {
        0
    } else if requires_truncation(token_count) {
        TRUNCATED_SEGMENT_COUNT
    } else {
        UNTRUNCATED_SEGMENT_COUNT
    }
}

/// Returns the theoretical valid convolution window count.
///
/// This calculation assumes canonical sequence construction
/// with correct right padding, token identifiers and segments.
///
/// It does not independently validate an encoded sequence.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::schema::valid_window_count;
///
/// assert_eq!(valid_window_count(2), 0);
/// assert_eq!(valid_window_count(3), 1);
/// assert_eq!(valid_window_count(1024), 1022);
/// assert_eq!(valid_window_count(1025), 1020);
/// ```
#[must_use]
pub const fn valid_window_count(token_count: usize) -> usize {
    if requires_truncation(token_count) {
        CNN_TRUNCATED_VALID_WINDOWS
    } else {
        token_count.saturating_sub(CNN_KERNEL_WIDTH - 1)
    }
}

/// Returns whether a window crosses the artificial truncation seam.
///
/// The caller supplies whether truncation occurred.
///
/// Out-of-range window indices return false because they do not
/// describe a convolution window in the canonical sequence.
#[must_use]
pub const fn crosses_truncation_seam(
    window_start: usize,
    truncated: bool,
) -> bool {
    truncated
        && window_start < CNN_WINDOW_COUNT
        && window_start >= CNN_FIRST_SEAM_WINDOW
        && window_start <= CNN_LAST_SEAM_WINDOW
}

// ================================================================
// Fixed neural architecture helpers
// ================================================================

/// Returns the number of stored logistic regression parameters.
///
/// The count includes one bias term and excludes the decision
/// threshold.
///
/// Sequence representations are unsupported.
#[must_use]
pub const fn logistic_parameter_count(
    representation: RepresentationKind,
) -> Option<usize> {
    match representation.feature_count() {
        Some(dimensions) => Some(dimensions + 1),
        None => None,
    }
}

/// Returns the number of stored MLP parameters.
///
/// All three dense layers include bias terms.
///
/// Sequence representations are unsupported.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::schema::{
///     RepresentationKind,
///     mlp_parameter_count,
/// };
///
/// assert_eq!(
///     mlp_parameter_count(RepresentationKind::Lexical),
///     Some(337),
/// );
///
/// assert_eq!(
///     mlp_parameter_count(RepresentationKind::Hybrid),
///     Some(513),
/// );
/// ```
#[must_use]
pub const fn mlp_parameter_count(
    representation: RepresentationKind,
) -> Option<usize> {
    match representation.feature_count() {
        Some(dimensions) => {
            let first = dimensions * MLP_HIDDEN_ONE_DIM + MLP_HIDDEN_ONE_DIM;

            let second =
                MLP_HIDDEN_ONE_DIM * MLP_HIDDEN_TWO_DIM + MLP_HIDDEN_TWO_DIM;

            let output = MLP_HIDDEN_TWO_DIM * MLP_OUTPUT_DIM + MLP_OUTPUT_DIM;

            Some(first + second + output)
        }

        None => None,
    }
}

/// Returns the statically determined model parameter count.
///
/// Gradient boosting returns `None` because the number of
/// tree nodes and leaves depends on the fitted model.
#[must_use]
pub const fn fixed_parameter_count(experiment: ExperimentId) -> Option<usize> {
    match experiment.model_family() {
        ModelFamily::LogisticRegression => {
            logistic_parameter_count(experiment.representation())
        }

        ModelFamily::GradientBoosting => None,

        ModelFamily::MultilayerPerceptron => {
            mlp_parameter_count(experiment.representation())
        }

        ModelFamily::SiameseCnn => Some(CNN_PARAMETER_COUNT),
    }
}

/// Returns the statically determined parameter payload size.
///
/// The result excludes thresholds, vocabulary bytes, artifact
/// headers, runtime metadata and deployment dependencies.
///
/// Gradient boosting returns `None`.
#[must_use]
pub const fn fixed_parameter_payload_bytes(
    experiment: ExperimentId,
) -> Option<usize> {
    let bytes_per_parameter = match experiment.model_family() {
        ModelFamily::LogisticRegression => FEATURE_VALUE_BYTES,

        ModelFamily::MultilayerPerceptron | ModelFamily::SiameseCnn => {
            NEURAL_PARAMETER_BYTES
        }

        ModelFamily::GradientBoosting => return None,
    };

    match fixed_parameter_count(experiment) {
        Some(count) => Some(count * bytes_per_parameter),
        None => None,
    }
}

// ================================================================
// Compile-time schema invariants
// ================================================================

const _: () = {
    assert!(REPRESENTATION_SCHEMA_VERSION == 1);

    assert!(REPRESENTATION_COUNT == 4);
    assert!(MODEL_FAMILY_COUNT == 4);

    assert!(EXPERIMENT_COUNT == 10);
    assert!(HANDCRAFTED_EXPERIMENT_COUNT == 9);
    assert!(LEARNED_EXPERIMENT_COUNT == 1);

    assert!(
        HANDCRAFTED_EXPERIMENT_COUNT + LEARNED_EXPERIMENT_COUNT
            == EXPERIMENT_COUNT
    );

    assert!(LEXICAL_FEATURE_COUNT == 11);
    assert!(STRUCTURAL_FEATURE_COUNT == 11);
    assert!(HYBRID_FEATURE_COUNT == 22);

    assert!(LEXICAL_FEATURE_OFFSET == 0);
    assert!(STRUCTURAL_FEATURE_OFFSET == 11);

    assert!(FEATURE_VALUE_BYTES == 8);

    assert!(LEXICAL_PAYLOAD_BYTES == 88);
    assert!(STRUCTURAL_PAYLOAD_BYTES == 88);
    assert!(HYBRID_PAYLOAD_BYTES == 176);

    assert!(SIMILARITY_FEATURE_COUNT == 17);
    assert!(DISTANCE_FEATURE_COUNT == 5);

    assert!(
        SIMILARITY_FEATURE_COUNT + DISTANCE_FEATURE_COUNT
            == CANONICAL_FEATURE_COUNT
    );

    assert!(VOCABULARY_SIZE == 128);
    assert!(PAD_TOKEN_ID == 0);
    assert!(UNK_TOKEN_ID == 1);
    assert!(MAX_LEARNED_TOKENS == 126);
    assert!(MAX_TOKEN_ID as usize + 1 == VOCABULARY_SIZE);

    assert!(SEQUENCE_LENGTH == 1024);

    assert!(
        TRUNCATION_PREFIX_LENGTH + TRUNCATION_SUFFIX_LENGTH == SEQUENCE_LENGTH
    );

    assert!(CNN_EMBEDDING_DIM == 16);
    assert!(CNN_FILTER_COUNT == 32);
    assert!(CNN_KERNEL_WIDTH == 3);
    assert!(CNN_STRIDE == 1);

    assert!(CNN_WINDOW_COUNT == 1022);
    assert!(CNN_FIRST_SEAM_WINDOW == 510);
    assert!(CNN_LAST_SEAM_WINDOW == 511);
    assert!(CNN_TRUNCATED_VALID_WINDOWS == 1020);

    assert!(CNN_EMBEDDING_PARAMETER_COUNT == 2048);
    assert!(CNN_CONV_PARAMETER_COUNT == 1568);
    assert!(CNN_HEAD_PARAMETER_COUNT == 33);
    assert!(CNN_PARAMETER_COUNT == 3649);
    assert!(CNN_PARAMETER_PAYLOAD_BYTES == 14596);

    assert!(MLP_HIDDEN_ONE_DIM == 16);
    assert!(MLP_HIDDEN_TWO_DIM == 8);
    assert!(MLP_OUTPUT_DIM == 1);

    let mut index = 0;

    while index < CANONICAL_FEATURE_COUNT {
        assert!(FEATURES[index].index() == index);
        index += 1;
    }

    let mut experiment_index = 0;

    while experiment_index < EXPERIMENT_COUNT {
        assert!(
            ExperimentId::ALL[experiment_index].index() == experiment_index
        );

        experiment_index += 1;
    }

    let mut cosine_count = 0;
    let mut jaccard_count = 0;
    let mut difference_count = 0;
    let mut feature_index = 0;

    while feature_index < CANONICAL_FEATURE_COUNT {
        match FEATURES[feature_index].operation() {
            FeatureOperation::Cosine => cosine_count += 1,
            FeatureOperation::Jaccard => jaccard_count += 1,
            FeatureOperation::NormalizedDifference => {
                difference_count += 1;
            }
        }

        feature_index += 1;
    }

    assert!(cosine_count == COSINE_FEATURE_COUNT);
    assert!(jaccard_count == JACCARD_FEATURE_COUNT);
    assert!(difference_count == DIFFERENCE_FEATURE_COUNT);
};

// ================================================================
// Unit tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeSet;

    // ------------------------------------------------------------
    // Schema identity
    // ------------------------------------------------------------

    #[test]
    fn schema_identity_is_canonical() {
        assert_eq!(
            REPRESENTATION_SCHEMA_ID,
            "aivora-representation-2026-11-29",
        );

        assert_eq!(REPRESENTATION_SCHEMA_VERSION, 1);
    }

    #[test]
    fn schema_identity_is_not_empty() {
        let identity = REPRESENTATION_SCHEMA_ID;

        assert!(!identity.is_empty());
    }

    // ------------------------------------------------------------
    // Representation identities
    // ------------------------------------------------------------

    #[test]
    fn representations_preserve_canonical_order() {
        assert_eq!(
            RepresentationKind::ALL,
            [
                RepresentationKind::Lexical,
                RepresentationKind::Structural,
                RepresentationKind::Hybrid,
                RepresentationKind::SequencePair,
            ],
        );
    }

    #[test]
    fn representation_indices_are_contiguous() {
        for (index, kind) in RepresentationKind::iter().enumerate() {
            assert_eq!(kind.index(), index);
            assert_eq!(RepresentationKind::from_index(index), Some(kind),);
        }
    }

    #[test]
    fn invalid_representation_indices_are_rejected() {
        for index in
            [REPRESENTATION_COUNT, REPRESENTATION_COUNT + 1, usize::MAX]
        {
            assert_eq!(RepresentationKind::from_index(index), None,);
        }
    }

    #[test]
    fn representation_names_round_trip() {
        for representation in RepresentationKind::iter() {
            assert_eq!(
                RepresentationKind::from_name(representation.name(),),
                Some(representation),
            );
        }
    }

    #[test]
    fn representation_names_are_unique() {
        let names: BTreeSet<_> = RepresentationKind::iter()
            .map(RepresentationKind::name)
            .collect();

        assert_eq!(names.len(), REPRESENTATION_COUNT);
    }

    #[test]
    fn representation_lookup_is_strict() {
        for value in [
            "", "Lexical", "LEXICAL", " lexical", "lexical ", "sequence",
            "unknown",
        ] {
            assert_eq!(RepresentationKind::from_name(value), None,);
        }
    }

    #[test]
    fn representation_display_matches_name() {
        for representation in RepresentationKind::iter() {
            assert_eq!(representation.to_string(), representation.name(),);
        }
    }

    #[test]
    fn representation_descriptions_are_nonempty() {
        for representation in RepresentationKind::iter() {
            assert!(!representation.description().is_empty());
        }
    }

    #[test]
    fn representation_conversion_returns_index() {
        for representation in RepresentationKind::iter() {
            assert_eq!(usize::from(representation), representation.index(),);
        }
    }

    #[test]
    fn representation_iteration_supports_reverse_order() {
        assert_eq!(
            RepresentationKind::iter().next_back(),
            Some(RepresentationKind::SequencePair),
        );
    }

    #[test]
    fn representation_feature_counts_are_canonical() {
        let expected = [Some(11), Some(11), Some(22), None];

        for (representation, count) in RepresentationKind::iter().zip(expected)
        {
            assert_eq!(representation.feature_count(), count,);
        }
    }

    #[test]
    fn representation_payload_sizes_are_canonical() {
        let expected = [Some(88), Some(88), Some(176), None];

        for (representation, bytes) in RepresentationKind::iter().zip(expected)
        {
            assert_eq!(representation.feature_payload_bytes(), bytes,);
        }
    }

    #[test]
    fn representation_feature_ranges_are_canonical() {
        assert_eq!(RepresentationKind::Lexical.feature_range(), Some(0..11),);

        assert_eq!(
            RepresentationKind::Structural.feature_range(),
            Some(11..22),
        );

        assert_eq!(RepresentationKind::Hybrid.feature_range(), Some(0..22),);

        assert_eq!(RepresentationKind::SequencePair.feature_range(), None,);
    }

    #[test]
    fn representation_categories_are_exclusive() {
        for representation in RepresentationKind::iter() {
            assert_ne!(
                representation.is_handcrafted(),
                representation.is_sequence(),
            );
        }
    }

    // ------------------------------------------------------------
    // Compile-time route isolation
    // ------------------------------------------------------------

    #[test]
    fn lexical_route_requirements_are_exact() {
        let route = RepresentationKind::Lexical;

        assert!(route.requires_tokenization());
        assert!(route.requires_lexical_features());

        assert!(!route.requires_structural_features());
        assert!(!route.requires_sequence_encoding());
    }

    #[test]
    fn structural_route_requirements_are_exact() {
        let route = RepresentationKind::Structural;

        assert!(route.requires_structural_features());

        assert!(!route.requires_tokenization());
        assert!(!route.requires_lexical_features());
        assert!(!route.requires_sequence_encoding());
    }

    #[test]
    fn hybrid_route_requirements_are_exact() {
        let route = RepresentationKind::Hybrid;

        assert!(route.requires_tokenization());
        assert!(route.requires_lexical_features());
        assert!(route.requires_structural_features());

        assert!(!route.requires_sequence_encoding());
    }

    #[test]
    fn sequence_route_requirements_are_exact() {
        let route = RepresentationKind::SequencePair;

        assert!(route.requires_tokenization());
        assert!(route.requires_sequence_encoding());

        assert!(!route.requires_lexical_features());
        assert!(!route.requires_structural_features());
    }

    #[test]
    fn cargo_feature_names_are_canonical() {
        let expected = ["lexical", "structural", "hybrid", "sequence"];

        for (representation, name) in RepresentationKind::iter().zip(expected) {
            assert_eq!(representation.cargo_feature(), name);
        }
    }

    #[test]
    fn route_availability_matches_compile_time_features() {
        let expected = [
            cfg!(feature = "lexical"),
            cfg!(feature = "structural"),
            cfg!(feature = "hybrid"),
            cfg!(feature = "sequence"),
        ];

        for (representation, enabled) in
            RepresentationKind::iter().zip(expected)
        {
            assert_eq!(representation.is_enabled(), enabled);
        }
    }

    #[test]
    fn enabled_representation_iterator_filters_routes() {
        let expected: Vec<_> = RepresentationKind::iter()
            .filter(|kind| kind.is_enabled())
            .collect();

        let actual: Vec<_> = enabled_representations().collect();

        assert_eq!(actual, expected);
    }

    #[test]
    fn enabled_experiment_iterator_filters_routes() {
        let expected: Vec<_> = ExperimentId::iter()
            .filter(|experiment| experiment.representation().is_enabled())
            .collect();

        let actual: Vec<_> = enabled_experiments().collect();

        assert_eq!(actual, expected);
    }

    #[cfg(feature = "hybrid")]
    #[test]
    fn hybrid_feature_enables_required_extractors() {
        let lexical = RepresentationKind::Lexical;
        let structural = RepresentationKind::Structural;

        assert!(lexical.is_enabled());
        assert!(structural.is_enabled());
    }

    #[cfg(feature = "all")]
    #[test]
    fn all_feature_enables_all_representations() {
        assert_eq!(enabled_representations().count(), REPRESENTATION_COUNT,);

        assert_eq!(enabled_experiments().count(), EXPERIMENT_COUNT,);
    }

    #[cfg(not(any(
        feature = "lexical",
        feature = "structural",
        feature = "hybrid",
        feature = "sequence",
    )))]
    #[test]
    fn schema_only_build_preserves_all_identities() {
        assert_eq!(enabled_representations().count(), 0);
        assert_eq!(enabled_experiments().count(), 0);

        assert_eq!(RepresentationKind::iter().count(), REPRESENTATION_COUNT,);

        assert_eq!(ExperimentId::iter().count(), EXPERIMENT_COUNT,);

        assert_eq!(CanonicalFeature::iter().count(), CANONICAL_FEATURE_COUNT,);
    }

    // ------------------------------------------------------------
    // Model family identities
    // ------------------------------------------------------------

    #[test]
    fn model_family_indices_round_trip() {
        for (index, family) in ModelFamily::iter().enumerate() {
            assert_eq!(family.index(), index);

            assert_eq!(ModelFamily::from_index(index), Some(family),);
        }
    }

    #[test]
    fn invalid_model_family_indices_are_rejected() {
        assert_eq!(ModelFamily::from_index(MODEL_FAMILY_COUNT), None,);

        assert_eq!(ModelFamily::from_index(usize::MAX), None,);
    }

    #[test]
    fn model_family_names_round_trip() {
        for family in ModelFamily::iter() {
            assert_eq!(ModelFamily::from_name(family.name()), Some(family),);
        }
    }

    #[test]
    fn model_family_abbreviations_round_trip() {
        for family in ModelFamily::iter() {
            assert_eq!(
                ModelFamily::from_abbreviation(family.abbreviation(),),
                Some(family),
            );
        }
    }

    #[test]
    fn model_family_names_are_unique() {
        let names: BTreeSet<_> =
            ModelFamily::iter().map(ModelFamily::name).collect();

        assert_eq!(names.len(), MODEL_FAMILY_COUNT);
    }

    #[test]
    fn model_family_abbreviations_are_unique() {
        let abbreviations: BTreeSet<_> =
            ModelFamily::iter().map(ModelFamily::abbreviation).collect();

        assert_eq!(abbreviations.len(), MODEL_FAMILY_COUNT,);
    }

    #[test]
    fn model_family_lookup_rejects_noncanonical_names() {
        for name in [
            "",
            "LR",
            "cnn",
            "logistic",
            "LogisticRegression",
            "random_forest",
        ] {
            assert_eq!(ModelFamily::from_name(name), None);
        }
    }

    #[test]
    fn model_family_abbreviation_lookup_is_case_sensitive() {
        assert_eq!(ModelFamily::from_abbreviation("cnn"), None,);

        assert_eq!(ModelFamily::from_abbreviation(" CNN"), None,);
    }

    #[test]
    fn model_family_display_matches_name() {
        for family in ModelFamily::iter() {
            assert_eq!(family.to_string(), family.name());
        }
    }

    #[test]
    fn logistic_regression_is_linear() {
        let family = ModelFamily::LogisticRegression;

        assert!(family.is_linear());
        assert!(!family.is_neural());
        assert!(!family.is_tree_ensemble());
    }

    #[test]
    fn gradient_boosting_is_a_tree_ensemble() {
        let family = ModelFamily::GradientBoosting;

        assert!(family.is_tree_ensemble());
        assert!(!family.is_neural());
        assert!(!family.is_linear());
    }

    #[test]
    fn mlp_is_neural_and_handcrafted() {
        let family = ModelFamily::MultilayerPerceptron;

        assert!(family.is_neural());
        assert!(family.is_handcrafted());
        assert!(!family.is_sequence());
    }

    #[test]
    fn cnn_is_neural_and_sequence_based() {
        let family = ModelFamily::SiameseCnn;

        assert!(family.is_neural());
        assert!(family.is_sequence());
        assert!(!family.is_handcrafted());
    }

    #[test]
    fn model_family_parity_tolerances_are_exact() {
        let expected = [1e-8, 1e-8, 1e-5, 1e-5];

        for (family, tolerance) in ModelFamily::iter().zip(expected) {
            assert_eq!(family.parity_tolerance(), tolerance,);
        }
    }

    #[test]
    fn representation_compatibility_is_bidirectional() {
        for representation in RepresentationKind::iter() {
            for family in ModelFamily::iter() {
                assert_eq!(
                    representation.supports_model(family),
                    family.supports_representation(representation,),
                );
            }
        }
    }

    // ------------------------------------------------------------
    // Experiment identities and factorial mapping
    // ------------------------------------------------------------

    #[test]
    fn experiment_numbers_are_one_based() {
        for (index, experiment) in ExperimentId::iter().enumerate() {
            assert_eq!(experiment.number(), index + 1);
        }
    }

    #[test]
    fn experiment_indices_are_zero_based() {
        for (index, experiment) in ExperimentId::iter().enumerate() {
            assert_eq!(experiment.index(), index);
        }
    }

    #[test]
    fn experiment_numbers_round_trip() {
        for experiment in ExperimentId::iter() {
            assert_eq!(
                ExperimentId::from_number(experiment.number(),),
                Some(experiment),
            );
        }
    }

    #[test]
    fn experiment_indices_round_trip() {
        for experiment in ExperimentId::iter() {
            assert_eq!(
                ExperimentId::from_index(experiment.index()),
                Some(experiment),
            );
        }
    }

    #[test]
    fn experiment_identifiers_round_trip() {
        for experiment in ExperimentId::iter() {
            assert_eq!(
                ExperimentId::from_id(experiment.id()),
                Some(experiment),
            );
        }
    }

    #[test]
    fn experiment_names_round_trip() {
        for experiment in ExperimentId::iter() {
            assert_eq!(
                ExperimentId::from_name(experiment.name()),
                Some(experiment),
            );
        }
    }

    #[test]
    fn experiment_identifiers_are_canonical() {
        let expected = [
            "E01", "E02", "E03", "E04", "E05", "E06", "E07", "E08", "E09",
            "E10",
        ];

        for (experiment, id) in ExperimentId::iter().zip(expected) {
            assert_eq!(experiment.id(), id);
        }
    }

    #[test]
    fn experiment_names_are_unique() {
        let names: BTreeSet<_> =
            ExperimentId::iter().map(ExperimentId::name).collect();

        assert_eq!(names.len(), EXPERIMENT_COUNT);
    }

    #[test]
    fn experiment_identifier_lookup_is_strict() {
        for id in ["", "E00", "E11", "E1", "e01", " E01", "E01 ", "01", "1"] {
            assert_eq!(ExperimentId::from_id(id), None);
        }
    }

    #[test]
    fn invalid_experiment_numbers_are_rejected() {
        for number in [0, 11, 100, usize::MAX] {
            assert_eq!(ExperimentId::from_number(number), None,);
        }
    }

    #[test]
    fn invalid_experiment_indices_are_rejected() {
        for index in [10, 11, 100, usize::MAX] {
            assert_eq!(ExperimentId::from_index(index), None,);
        }
    }

    #[test]
    fn experiment_display_matches_identifier() {
        for experiment in ExperimentId::iter() {
            assert_eq!(experiment.to_string(), experiment.id(),);
        }
    }

    #[test]
    fn experiment_conversion_uses_zero_based_index() {
        for experiment in ExperimentId::iter() {
            assert_eq!(usize::from(experiment), experiment.index(),);
        }
    }

    #[test]
    fn factorial_matrix_matches_independent_fixture() {
        use ModelFamily::{
            GradientBoosting, LogisticRegression, MultilayerPerceptron,
            SiameseCnn,
        };

        use RepresentationKind::{Hybrid, Lexical, SequencePair, Structural};

        let expected = [
            (ExperimentId::E01, Lexical, LogisticRegression),
            (ExperimentId::E02, Lexical, GradientBoosting),
            (ExperimentId::E03, Lexical, MultilayerPerceptron),
            (ExperimentId::E04, Structural, LogisticRegression),
            (ExperimentId::E05, Structural, GradientBoosting),
            (ExperimentId::E06, Structural, MultilayerPerceptron),
            (ExperimentId::E07, Hybrid, LogisticRegression),
            (ExperimentId::E08, Hybrid, GradientBoosting),
            (ExperimentId::E09, Hybrid, MultilayerPerceptron),
            (ExperimentId::E10, SequencePair, SiameseCnn),
        ];

        for (experiment, representation, family) in expected {
            assert_eq!(experiment.representation(), representation,);

            assert_eq!(experiment.model_family(), family);

            assert_eq!(
                ExperimentId::from_configuration(representation, family,),
                Some(experiment),
            );
        }
    }

    #[test]
    fn all_experiments_round_trip_through_configuration() {
        for experiment in ExperimentId::iter() {
            assert_eq!(
                ExperimentId::from_configuration(
                    experiment.representation(),
                    experiment.model_family(),
                ),
                Some(experiment),
            );
        }
    }

    #[test]
    fn all_sixteen_possible_configurations_are_classified() {
        let mut supported = 0;
        let mut unsupported = 0;

        for representation in RepresentationKind::iter() {
            for family in ModelFamily::iter() {
                let experiment =
                    ExperimentId::from_configuration(representation, family);

                assert_eq!(
                    experiment.is_some(),
                    representation.supports_model(family),
                );

                if let Some(experiment) = experiment {
                    supported += 1;

                    assert_eq!(experiment.representation(), representation,);

                    assert_eq!(experiment.model_family(), family,);
                } else {
                    unsupported += 1;
                }
            }
        }

        assert_eq!(supported, 10);
        assert_eq!(unsupported, 6);
    }

    #[test]
    fn cnn_rejects_every_handcrafted_representation() {
        for representation in [
            RepresentationKind::Lexical,
            RepresentationKind::Structural,
            RepresentationKind::Hybrid,
        ] {
            assert_eq!(
                ExperimentId::from_configuration(
                    representation,
                    ModelFamily::SiameseCnn,
                ),
                None,
            );
        }
    }

    #[test]
    fn sequences_reject_handcrafted_model_families() {
        for family in [
            ModelFamily::LogisticRegression,
            ModelFamily::GradientBoosting,
            ModelFamily::MultilayerPerceptron,
        ] {
            assert_eq!(
                ExperimentId::from_configuration(
                    RepresentationKind::SequencePair,
                    family,
                ),
                None,
            );
        }
    }

    #[test]
    fn experiment_representation_counts_are_exact() {
        let expected = [3, 3, 3, 1];

        for (representation, count) in RepresentationKind::iter().zip(expected)
        {
            let actual = ExperimentId::iter()
                .filter(|experiment| {
                    experiment.representation() == representation
                })
                .count();

            assert_eq!(actual, count);
        }
    }

    #[test]
    fn experiment_model_family_counts_are_exact() {
        let expected = [3, 3, 3, 1];

        for (family, count) in ModelFamily::iter().zip(expected) {
            let actual = ExperimentId::iter()
                .filter(|experiment| experiment.model_family() == family)
                .count();

            assert_eq!(actual, count);
        }
    }

    #[test]
    fn handcrafted_experiment_count_is_exact() {
        assert_eq!(
            ExperimentId::iter()
                .filter(|experiment| experiment.is_handcrafted())
                .count(),
            HANDCRAFTED_EXPERIMENT_COUNT,
        );
    }

    #[test]
    fn learned_experiment_count_is_exact() {
        assert_eq!(
            ExperimentId::iter()
                .filter(|experiment| experiment.is_sequence())
                .count(),
            LEARNED_EXPERIMENT_COUNT,
        );
    }

    #[test]
    fn neural_experiment_count_is_exact() {
        assert_eq!(
            ExperimentId::iter()
                .filter(|experiment| experiment.is_neural())
                .count(),
            4,
        );
    }

    #[test]
    fn experimental_feature_dimensions_are_exact() {
        let expected = [
            Some(11),
            Some(11),
            Some(11),
            Some(11),
            Some(11),
            Some(11),
            Some(22),
            Some(22),
            Some(22),
            None,
        ];

        for (experiment, count) in ExperimentId::iter().zip(expected) {
            assert_eq!(experiment.feature_count(), count);
        }
    }

    #[test]
    fn experiment_metadata_matches_its_representation() {
        for experiment in ExperimentId::iter() {
            let representation = experiment.representation();

            assert_eq!(
                experiment.feature_count(),
                representation.feature_count(),
            );

            assert_eq!(
                experiment.feature_payload_bytes(),
                representation.feature_payload_bytes(),
            );

            assert_eq!(
                experiment.feature_range(),
                representation.feature_range(),
            );

            assert_eq!(
                experiment.is_representation_enabled(),
                representation.is_enabled(),
            );
        }
    }

    #[test]
    fn experiment_parity_matches_model_family() {
        for experiment in ExperimentId::iter() {
            assert_eq!(
                experiment.parity_tolerance(),
                experiment.model_family().parity_tolerance(),
            );
        }
    }

    // ------------------------------------------------------------
    // Mathematical feature identities
    // ------------------------------------------------------------

    #[test]
    fn feature_indices_are_contiguous() {
        for (index, feature) in CanonicalFeature::iter().enumerate() {
            assert_eq!(feature.index(), index);
            assert_eq!(feature.number(), index + 1);
        }
    }

    #[test]
    fn feature_indices_round_trip() {
        for feature in CanonicalFeature::iter() {
            assert_eq!(
                CanonicalFeature::from_index(feature.index()),
                Some(feature),
            );
        }
    }

    #[test]
    fn feature_numbers_round_trip() {
        for feature in CanonicalFeature::iter() {
            assert_eq!(
                CanonicalFeature::from_number(feature.number()),
                Some(feature),
            );
        }
    }

    #[test]
    fn feature_ids_round_trip() {
        for feature in CanonicalFeature::iter() {
            assert_eq!(CanonicalFeature::from_id(feature.id()), Some(feature),);
        }
    }

    #[test]
    fn feature_names_round_trip() {
        for feature in CanonicalFeature::iter() {
            assert_eq!(
                CanonicalFeature::from_name(feature.name()),
                Some(feature),
            );
        }
    }

    #[test]
    fn feature_ids_are_unique() {
        let ids: BTreeSet<_> =
            CanonicalFeature::iter().map(CanonicalFeature::id).collect();

        assert_eq!(ids.len(), CANONICAL_FEATURE_COUNT);
    }

    #[test]
    fn feature_names_are_unique() {
        let names: BTreeSet<_> = CanonicalFeature::iter()
            .map(CanonicalFeature::name)
            .collect();

        assert_eq!(names.len(), CANONICAL_FEATURE_COUNT);
    }

    #[test]
    fn invalid_global_feature_indices_are_rejected() {
        for index in [
            CANONICAL_FEATURE_COUNT,
            CANONICAL_FEATURE_COUNT + 1,
            usize::MAX,
        ] {
            assert_eq!(CanonicalFeature::from_index(index), None,);
        }
    }

    #[test]
    fn invalid_global_feature_numbers_are_rejected() {
        for number in [0, CANONICAL_FEATURE_COUNT + 1, usize::MAX] {
            assert_eq!(CanonicalFeature::from_number(number), None,);
        }
    }

    #[test]
    fn feature_identifier_lookup_is_strict() {
        for id in ["", "F00", "F23", "F1", "f01", " F01", "F01 "] {
            assert_eq!(CanonicalFeature::from_id(id), None,);
        }
    }

    #[test]
    fn feature_name_lookup_is_strict() {
        for name in [
            "",
            "TokenCosine",
            "TOKEN_COSINE",
            " token_cosine",
            "token_cosine ",
            "unknown_feature",
        ] {
            assert_eq!(CanonicalFeature::from_name(name), None,);
        }
    }

    #[test]
    fn feature_names_use_canonical_ascii_format() {
        for feature in CanonicalFeature::iter() {
            assert!(feature.name().bytes().all(|byte| {
                byte.is_ascii_lowercase()
                    || byte.is_ascii_digit()
                    || byte == b'_'
            }));
        }
    }

    #[test]
    fn feature_descriptions_are_nonempty() {
        for feature in CanonicalFeature::iter() {
            assert!(!feature.description().is_empty());
        }
    }

    #[test]
    fn feature_display_matches_column_name() {
        for feature in CanonicalFeature::iter() {
            assert_eq!(feature.to_string(), feature.name());
        }
    }

    #[test]
    fn feature_conversion_returns_global_index() {
        for feature in CanonicalFeature::iter() {
            assert_eq!(usize::from(feature), feature.index(),);
        }
    }

    #[test]
    fn canonical_column_names_match_independent_fixture() {
        let expected = [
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
            "ast_node_cosine",
            "ast_node_jaccard",
            "ast_edge_cosine",
            "ast_subtree_jaccard",
            "ast_path_cosine",
            "ast_depth_cosine",
            "ast_node_difference",
            "ast_max_depth_difference",
            "ast_branch_cosine",
            "ast_loop_cosine",
            "ast_operator_cosine",
        ];

        assert_eq!(FEATURE_NAMES, expected);
    }

    #[test]
    fn canonical_feature_ids_match_independent_fixture() {
        let expected = [
            "F01", "F02", "F03", "F04", "F05", "F06", "F07", "F08", "F09",
            "F10", "F11", "F12", "F13", "F14", "F15", "F16", "F17", "F18",
            "F19", "F20", "F21", "F22",
        ];

        assert_eq!(FEATURE_IDS, expected);
    }

    #[test]
    fn lexical_and_structural_feature_counts_are_exact() {
        assert_eq!(
            CanonicalFeature::iter()
                .filter(|feature| feature.is_lexical())
                .count(),
            LEXICAL_FEATURE_COUNT,
        );

        assert_eq!(
            CanonicalFeature::iter()
                .filter(|feature| feature.is_structural())
                .count(),
            STRUCTURAL_FEATURE_COUNT,
        );
    }

    #[test]
    fn feature_origins_are_exclusive() {
        for feature in CanonicalFeature::iter() {
            assert_ne!(feature.is_lexical(), feature.is_structural(),);
        }
    }

    #[test]
    fn lexical_local_indices_match_global_indices() {
        for feature in LEXICAL_FEATURES {
            assert_eq!(feature.origin(), RepresentationKind::Lexical,);

            assert_eq!(feature.local_index(), feature.index(),);
        }
    }

    #[test]
    fn structural_local_indices_subtract_global_offset() {
        for feature in STRUCTURAL_FEATURES {
            assert_eq!(feature.origin(), RepresentationKind::Structural,);

            assert_eq!(
                feature.local_index(),
                feature.index() - STRUCTURAL_FEATURE_OFFSET,
            );
        }
    }

    #[test]
    fn local_feature_resolution_round_trips() {
        for feature in CanonicalFeature::iter() {
            assert_eq!(
                CanonicalFeature::from_local_index(
                    feature.origin(),
                    feature.local_index(),
                ),
                Some(feature),
            );
        }
    }

    #[test]
    fn hybrid_feature_indices_preserve_global_order() {
        for feature in CanonicalFeature::iter() {
            assert_eq!(
                feature.index_in(RepresentationKind::Hybrid),
                Some(feature.index()),
            );

            assert_eq!(
                CanonicalFeature::from_local_index(
                    RepresentationKind::Hybrid,
                    feature.index(),
                ),
                Some(feature),
            );
        }
    }

    #[test]
    fn lexical_features_are_absent_from_structural_vectors() {
        for feature in LEXICAL_FEATURES {
            assert_eq!(feature.index_in(RepresentationKind::Structural,), None,);
        }
    }

    #[test]
    fn structural_features_are_absent_from_lexical_vectors() {
        for feature in STRUCTURAL_FEATURES {
            assert_eq!(feature.index_in(RepresentationKind::Lexical), None,);
        }
    }

    #[test]
    fn sequence_representations_have_no_handcrafted_features() {
        for feature in CanonicalFeature::iter() {
            assert_eq!(
                feature.index_in(RepresentationKind::SequencePair,),
                None,
            );

            assert!(!feature.belongs_to(RepresentationKind::SequencePair,));
        }
    }

    #[test]
    fn invalid_local_indices_are_rejected() {
        for representation in RepresentationKind::iter() {
            assert_eq!(
                CanonicalFeature::from_local_index(representation, usize::MAX,),
                None,
            );

            if let Some(count) = representation.feature_count() {
                assert_eq!(
                    CanonicalFeature::from_local_index(representation, count,),
                    None,
                );
            }
        }
    }

    #[test]
    fn sequence_local_index_resolution_is_always_absent() {
        for index in 0..=CANONICAL_FEATURE_COUNT {
            assert_eq!(
                CanonicalFeature::from_local_index(
                    RepresentationKind::SequencePair,
                    index,
                ),
                None,
            );
        }
    }

    #[test]
    fn all_feature_membership_relations_are_consistent() {
        for feature in CanonicalFeature::iter() {
            for representation in RepresentationKind::iter() {
                let index = feature.index_in(representation);

                assert_eq!(feature.belongs_to(representation), index.is_some(),);

                if let Some(index) = index {
                    assert_eq!(
                        CanonicalFeature::from_local_index(
                            representation,
                            index,
                        ),
                        Some(feature),
                    );
                }
            }
        }
    }

    // ------------------------------------------------------------
    // Feature mathematical operations
    // ------------------------------------------------------------

    #[test]
    fn feature_operation_order_matches_independent_fixture() {
        use FeatureOperation::{Cosine, Jaccard, NormalizedDifference};

        let expected = [
            Cosine,
            Cosine,
            Cosine,
            Jaccard,
            Jaccard,
            Cosine,
            Cosine,
            Cosine,
            NormalizedDifference,
            NormalizedDifference,
            NormalizedDifference,
            Cosine,
            Jaccard,
            Cosine,
            Jaccard,
            Cosine,
            Cosine,
            NormalizedDifference,
            NormalizedDifference,
            Cosine,
            Cosine,
            Cosine,
        ];

        for (feature, operation) in CanonicalFeature::iter().zip(expected) {
            assert_eq!(feature.operation(), operation);
        }
    }

    #[test]
    fn cosine_feature_count_is_exact() {
        assert_eq!(
            CanonicalFeature::iter()
                .filter(|feature| {
                    feature.operation() == FeatureOperation::Cosine
                })
                .count(),
            COSINE_FEATURE_COUNT,
        );
    }

    #[test]
    fn jaccard_feature_count_is_exact() {
        assert_eq!(
            CanonicalFeature::iter()
                .filter(|feature| {
                    feature.operation() == FeatureOperation::Jaccard
                })
                .count(),
            JACCARD_FEATURE_COUNT,
        );
    }

    #[test]
    fn normalized_difference_feature_count_is_exact() {
        assert_eq!(
            CanonicalFeature::iter()
                .filter(|feature| {
                    feature.operation()
                        == FeatureOperation::NormalizedDifference
                })
                .count(),
            DIFFERENCE_FEATURE_COUNT,
        );
    }

    #[test]
    fn feature_orientations_are_exclusive() {
        for feature in CanonicalFeature::iter() {
            assert_ne!(feature.is_similarity(), feature.is_distance(),);
        }
    }

    #[test]
    fn similarity_feature_count_is_exact() {
        assert_eq!(
            CanonicalFeature::iter()
                .filter(|feature| feature.is_similarity())
                .count(),
            SIMILARITY_FEATURE_COUNT,
        );
    }

    #[test]
    fn distance_feature_count_is_exact() {
        assert_eq!(
            CanonicalFeature::iter()
                .filter(|feature| feature.is_distance())
                .count(),
            DISTANCE_FEATURE_COUNT,
        );
    }

    #[test]
    fn operation_orientation_mapping_is_exact() {
        assert_eq!(
            FeatureOperation::Cosine.orientation(),
            FeatureOrientation::Similarity,
        );

        assert_eq!(
            FeatureOperation::Jaccard.orientation(),
            FeatureOrientation::Similarity,
        );

        assert_eq!(
            FeatureOperation::NormalizedDifference.orientation(),
            FeatureOrientation::Distance,
        );
    }

    #[test]
    fn operation_display_matches_name() {
        for operation in [
            FeatureOperation::Cosine,
            FeatureOperation::Jaccard,
            FeatureOperation::NormalizedDifference,
        ] {
            assert_eq!(operation.to_string(), operation.name(),);
        }
    }

    #[test]
    fn orientation_display_matches_name() {
        for orientation in
            [FeatureOrientation::Similarity, FeatureOrientation::Distance]
        {
            assert_eq!(orientation.to_string(), orientation.name(),);
        }
    }

    // ------------------------------------------------------------
    // Feature metadata collections
    // ------------------------------------------------------------

    #[test]
    fn lexical_metadata_is_the_hybrid_prefix() {
        assert_eq!(LEXICAL_FEATURES.as_slice(), &FEATURES[..11],);
    }

    #[test]
    fn structural_metadata_is_the_hybrid_suffix() {
        assert_eq!(STRUCTURAL_FEATURES.as_slice(), &FEATURES[11..],);
    }

    #[test]
    fn lexical_and_structural_metadata_cover_hybrid_schema() {
        assert!(
            LEXICAL_FEATURES
                .into_iter()
                .chain(STRUCTURAL_FEATURES)
                .eq(FEATURES)
        );
    }

    #[test]
    fn representation_metadata_lengths_are_consistent() {
        for representation in RepresentationKind::iter() {
            let expected = representation.feature_count().unwrap_or(0);

            assert_eq!(features_for(representation).len(), expected,);

            assert_eq!(feature_names_for(representation).len(), expected,);

            assert_eq!(feature_ids_for(representation).len(), expected,);
        }
    }

    #[test]
    fn representation_metadata_names_match_features() {
        for representation in RepresentationKind::iter() {
            assert!(
                features_for(representation)
                    .iter()
                    .map(|feature| feature.name())
                    .eq(feature_names_for(representation).iter().copied())
            );
        }
    }

    #[test]
    fn representation_metadata_ids_match_features() {
        for representation in RepresentationKind::iter() {
            assert!(
                features_for(representation)
                    .iter()
                    .map(|feature| feature.id())
                    .eq(feature_ids_for(representation).iter().copied())
            );
        }
    }

    #[test]
    fn structural_feature_metadata_starts_at_f12() {
        assert_eq!(
            feature_ids_for(RepresentationKind::Structural).first(),
            Some(&"F12"),
        );
    }

    #[test]
    fn structural_feature_metadata_ends_at_f22() {
        assert_eq!(
            feature_ids_for(RepresentationKind::Structural).last(),
            Some(&"F22"),
        );
    }

    // ------------------------------------------------------------
    // Numerical payload sizes
    // ------------------------------------------------------------

    #[test]
    fn lexical_vector_has_expected_payload_size() {
        assert_eq!(
            core::mem::size_of::<LexicalVector>(),
            LEXICAL_PAYLOAD_BYTES,
        );
    }

    #[test]
    fn structural_vector_has_expected_payload_size() {
        assert_eq!(
            core::mem::size_of::<StructuralVector>(),
            STRUCTURAL_PAYLOAD_BYTES,
        );
    }

    #[test]
    fn hybrid_vector_has_expected_payload_size() {
        assert_eq!(core::mem::size_of::<HybridVector>(), HYBRID_PAYLOAD_BYTES,);
    }

    #[test]
    fn token_sequence_has_expected_payload_size() {
        assert_eq!(
            core::mem::size_of::<TokenSequence>(),
            SEQUENCE_TOKEN_PAYLOAD_BYTES,
        );
    }

    #[test]
    fn token_pair_has_expected_payload_size() {
        assert_eq!(
            core::mem::size_of::<[TokenSequence; 2]>(),
            PAIR_TOKEN_PAYLOAD_BYTES,
        );
    }

    // ------------------------------------------------------------
    // Vocabulary identifier contract
    // ------------------------------------------------------------

    #[test]
    fn vocabulary_identifier_capacity_is_exact() {
        let valid = (u8::MIN..=u8::MAX)
            .filter(|id| is_valid_token_id(*id))
            .count();

        assert_eq!(valid, VOCABULARY_SIZE);
    }

    #[test]
    fn learned_identifier_capacity_is_exact() {
        let learned = (u8::MIN..=u8::MAX)
            .filter(|id| is_learned_token_id(*id))
            .count();

        assert_eq!(learned, MAX_LEARNED_TOKENS);
    }

    #[test]
    fn special_identifier_capacity_is_exact() {
        let special = (u8::MIN..=u8::MAX)
            .filter(|id| is_special_token_id(*id))
            .count();

        assert_eq!(special, SPECIAL_TOKEN_COUNT);
    }

    #[test]
    fn padding_is_not_a_real_token() {
        assert!(is_padding_id(PAD_TOKEN_ID));
        assert!(is_valid_token_id(PAD_TOKEN_ID));
        assert!(is_special_token_id(PAD_TOKEN_ID));

        assert!(!is_unknown_id(PAD_TOKEN_ID));
        assert!(!is_real_token_id(PAD_TOKEN_ID));
        assert!(!is_learned_token_id(PAD_TOKEN_ID));
    }

    #[test]
    fn unknown_is_a_real_token() {
        assert!(is_unknown_id(UNK_TOKEN_ID));
        assert!(is_real_token_id(UNK_TOKEN_ID));
        assert!(is_special_token_id(UNK_TOKEN_ID));

        assert!(!is_padding_id(UNK_TOKEN_ID));
        assert!(!is_learned_token_id(UNK_TOKEN_ID));
    }

    #[test]
    fn learned_identifier_boundaries_are_inclusive() {
        assert!(is_learned_token_id(2));
        assert!(is_learned_token_id(127));

        assert!(!is_learned_token_id(1));
        assert!(!is_learned_token_id(128));
    }

    #[test]
    fn invalid_identifiers_are_not_real_tokens() {
        for id in 128..=u8::MAX {
            assert!(!is_valid_token_id(id));
            assert!(!is_real_token_id(id));
            assert!(!is_learned_token_id(id));
            assert!(!is_special_token_id(id));
        }
    }

    #[test]
    fn exhaustive_identifier_classification_is_consistent() {
        for id in u8::MIN..=u8::MAX {
            assert_eq!(
                is_valid_token_id(id),
                is_special_token_id(id) || is_learned_token_id(id),
            );

            assert_eq!(
                is_real_token_id(id),
                is_unknown_id(id) || is_learned_token_id(id),
            );

            assert!(!(is_special_token_id(id) && is_learned_token_id(id)));
        }
    }

    // ------------------------------------------------------------
    // Sequence length and truncation
    // ------------------------------------------------------------

    #[test]
    fn empty_sequence_retains_no_tokens() {
        assert_eq!(retained_token_count(0), 0);
        assert_eq!(padding_token_count(0), SEQUENCE_LENGTH);
        assert_eq!(discarded_token_count(0), 0);
        assert_eq!(retained_segment_count(0), 0);
    }

    #[test]
    fn short_sequences_are_right_padded() {
        for count in 0..SEQUENCE_LENGTH {
            assert!(!requires_truncation(count));

            assert_eq!(retained_token_count(count), count);

            assert_eq!(padding_token_count(count), SEQUENCE_LENGTH - count,);

            assert_eq!(discarded_token_count(count), 0);
        }
    }

    #[test]
    fn exactly_full_sequence_is_not_truncated() {
        assert!(!requires_truncation(SEQUENCE_LENGTH));

        assert_eq!(retained_token_count(SEQUENCE_LENGTH), SEQUENCE_LENGTH,);

        assert_eq!(padding_token_count(SEQUENCE_LENGTH), 0);

        assert_eq!(retained_segment_count(SEQUENCE_LENGTH), 1,);
    }

    #[test]
    fn oversized_sequence_requires_truncation() {
        let count = SEQUENCE_LENGTH + 1;

        assert!(requires_truncation(count));

        assert_eq!(retained_token_count(count), SEQUENCE_LENGTH,);

        assert_eq!(discarded_token_count(count), 1);
        assert_eq!(padding_token_count(count), 0);
        assert_eq!(retained_segment_count(count), 2);
    }

    #[test]
    fn maximum_unsigned_length_does_not_overflow() {
        let count = usize::MAX;

        assert!(requires_truncation(count));

        assert_eq!(retained_token_count(count), SEQUENCE_LENGTH,);

        assert_eq!(discarded_token_count(count), usize::MAX - SEQUENCE_LENGTH,);

        assert_eq!(padding_token_count(count), 0);

        assert_eq!(valid_window_count(count), CNN_TRUNCATED_VALID_WINDOWS,);
    }

    #[test]
    fn retained_and_padding_positions_fill_sequence() {
        for count in 0..=65_536 {
            assert_eq!(
                retained_token_count(count) + padding_token_count(count),
                SEQUENCE_LENGTH,
            );
        }
    }

    #[test]
    fn retained_and_discarded_tokens_preserve_original_count() {
        for count in 0..=65_536 {
            assert_eq!(
                retained_token_count(count) + discarded_token_count(count),
                count,
            );
        }
    }

    // ------------------------------------------------------------
    // Convolution window contracts
    // ------------------------------------------------------------

    #[test]
    fn short_sequences_have_no_valid_windows() {
        assert_eq!(valid_window_count(0), 0);
        assert_eq!(valid_window_count(1), 0);
        assert_eq!(valid_window_count(2), 0);
    }

    #[test]
    fn three_tokens_produce_one_window() {
        assert_eq!(valid_window_count(3), 1);
    }

    #[test]
    fn window_counts_match_independent_boundary_fixture() {
        let expected = [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 1),
            (511, 509),
            (512, 510),
            (513, 511),
            (1023, 1021),
            (1024, 1022),
            (1025, 1020),
            (2048, 1020),
            (65_536, 1020),
        ];

        for (length, windows) in expected {
            assert_eq!(valid_window_count(length), windows);
        }
    }

    #[test]
    fn truncated_window_count_is_constant() {
        for length in (SEQUENCE_LENGTH + 1)..=65_536 {
            assert_eq!(valid_window_count(length), CNN_TRUNCATED_VALID_WINDOWS,);
        }
    }

    #[test]
    fn window_count_never_exceeds_maximum() {
        for length in 0..=65_536 {
            assert!(valid_window_count(length) <= CNN_WINDOW_COUNT);
        }
    }

    #[test]
    fn seam_invalidates_exactly_two_windows() {
        let invalid: Vec<_> = (0..CNN_WINDOW_COUNT)
            .filter(|&start| crosses_truncation_seam(start, true))
            .collect();

        assert_eq!(invalid, [510, 511]);
    }

    #[test]
    fn untruncated_sequences_have_no_artificial_seam() {
        for start in 0..CNN_WINDOW_COUNT {
            assert!(!crosses_truncation_seam(start, false));
        }
    }

    #[test]
    fn neighboring_seam_windows_remain_valid() {
        assert!(!crosses_truncation_seam(509, true));

        assert!(crosses_truncation_seam(510, true));
        assert!(crosses_truncation_seam(511, true));

        assert!(!crosses_truncation_seam(512, true));
    }

    #[test]
    fn out_of_range_windows_do_not_cross_seam() {
        for start in [CNN_WINDOW_COUNT, CNN_WINDOW_COUNT + 1, usize::MAX] {
            assert!(!crosses_truncation_seam(start, true));
            assert!(!crosses_truncation_seam(start, false));
        }
    }

    #[test]
    fn seam_detection_matches_independent_segment_reference() {
        for start in 0..CNN_WINDOW_COUNT {
            let first_segment = start / TRUNCATION_PREFIX_LENGTH;

            let last_segment =
                (start + CNN_KERNEL_WIDTH - 1) / TRUNCATION_PREFIX_LENGTH;

            let expected = first_segment != last_segment;

            assert_eq!(crosses_truncation_seam(start, true), expected,);
        }
    }

    #[test]
    fn analytical_window_counts_match_direct_enumeration() {
        for token_count in 0..=2048 {
            let truncated = token_count > SEQUENCE_LENGTH;

            let retained = token_count.min(SEQUENCE_LENGTH);

            let expected = (0..CNN_WINDOW_COUNT)
                .filter(|&start| {
                    let end = start + CNN_KERNEL_WIDTH;

                    if end > retained {
                        return false;
                    }

                    if !truncated {
                        return true;
                    }

                    let prefix = end <= TRUNCATION_PREFIX_LENGTH;

                    let suffix = start >= TRUNCATION_PREFIX_LENGTH;

                    prefix || suffix
                })
                .count();

            assert_eq!(valid_window_count(token_count), expected,);
        }
    }

    // ------------------------------------------------------------
    // Model parameter accounting
    // ------------------------------------------------------------

    #[test]
    fn logistic_parameter_counts_match_architecture() {
        assert_eq!(
            logistic_parameter_count(RepresentationKind::Lexical,),
            Some(12),
        );

        assert_eq!(
            logistic_parameter_count(RepresentationKind::Structural,),
            Some(12),
        );

        assert_eq!(
            logistic_parameter_count(RepresentationKind::Hybrid,),
            Some(23),
        );
    }

    #[test]
    fn mlp_parameter_counts_match_architecture() {
        assert_eq!(mlp_parameter_count(RepresentationKind::Lexical), Some(337),);

        assert_eq!(
            mlp_parameter_count(RepresentationKind::Structural),
            Some(337),
        );

        assert_eq!(mlp_parameter_count(RepresentationKind::Hybrid), Some(513),);
    }

    #[test]
    fn tabular_parameter_helpers_reject_sequence_inputs() {
        assert_eq!(
            logistic_parameter_count(RepresentationKind::SequencePair,),
            None,
        );

        assert_eq!(
            mlp_parameter_count(RepresentationKind::SequencePair,),
            None,
        );
    }

    #[test]
    fn all_experimental_parameter_counts_are_correct() {
        let expected = [
            Some(12),
            None,
            Some(337),
            Some(12),
            None,
            Some(337),
            Some(23),
            None,
            Some(513),
            Some(3649),
        ];

        for (experiment, parameters) in ExperimentId::iter().zip(expected) {
            assert_eq!(fixed_parameter_count(experiment), parameters,);
        }
    }

    #[test]
    fn parameter_payload_bytes_match_numeric_precision() {
        let expected = [
            Some(96),
            None,
            Some(1348),
            Some(96),
            None,
            Some(1348),
            Some(184),
            None,
            Some(2052),
            Some(14596),
        ];

        for (experiment, bytes) in ExperimentId::iter().zip(expected) {
            assert_eq!(fixed_parameter_payload_bytes(experiment), bytes,);
        }
    }

    #[test]
    fn cnn_parameters_are_counted_only_once() {
        assert_eq!(
            fixed_parameter_count(ExperimentId::E10),
            Some(CNN_PARAMETER_COUNT),
        );

        assert_eq!(
            fixed_parameter_payload_bytes(ExperimentId::E10),
            Some(CNN_PARAMETER_PAYLOAD_BYTES),
        );
    }

    #[test]
    fn boosting_parameter_size_is_not_fabricated() {
        for experiment in
            [ExperimentId::E02, ExperimentId::E05, ExperimentId::E08]
        {
            assert_eq!(fixed_parameter_count(experiment), None);

            assert_eq!(fixed_parameter_payload_bytes(experiment), None,);
        }
    }

    // ------------------------------------------------------------
    // Type properties and constant evaluation
    // ------------------------------------------------------------

    #[test]
    fn schema_identities_use_one_byte_discriminants() {
        assert_eq!(core::mem::size_of::<RepresentationKind>(), 1,);

        assert_eq!(core::mem::size_of::<ModelFamily>(), 1,);

        assert_eq!(core::mem::size_of::<ExperimentId>(), 1,);

        assert_eq!(core::mem::size_of::<CanonicalFeature>(), 1,);
    }

    #[test]
    fn schema_types_support_thread_safe_copy_semantics() {
        fn assert_traits<T: Send + Sync + Copy + Eq>() {}

        assert_traits::<RepresentationKind>();
        assert_traits::<ModelFamily>();
        assert_traits::<ExperimentId>();
        assert_traits::<CanonicalFeature>();
        assert_traits::<FeatureOperation>();
        assert_traits::<FeatureOrientation>();
    }

    #[test]
    fn schema_supports_compile_time_evaluation() {
        const EXPERIMENT: ExperimentId = ExperimentId::E07;

        const DIMENSIONS: Option<usize> = EXPERIMENT.feature_count();

        const WINDOWS: usize = valid_window_count(1025);

        const PARAMETER_COUNT: Option<usize> =
            fixed_parameter_count(ExperimentId::E10);

        assert_eq!(DIMENSIONS, Some(22));
        assert_eq!(WINDOWS, 1020);
        assert_eq!(PARAMETER_COUNT, Some(3649));
    }

    #[test]
    fn experiment_iteration_preserves_exact_cardinality() {
        let mut iterator = ExperimentId::iter();

        assert_eq!(iterator.len(), EXPERIMENT_COUNT);

        assert_eq!(iterator.next(), Some(ExperimentId::E01));
        assert_eq!(iterator.next_back(), Some(ExperimentId::E10));

        assert_eq!(iterator.len(), EXPERIMENT_COUNT - 2);
    }

    #[test]
    fn feature_iteration_preserves_exact_cardinality() {
        let mut iterator = CanonicalFeature::iter();

        assert_eq!(iterator.len(), CANONICAL_FEATURE_COUNT);

        assert_eq!(iterator.next(), Some(CanonicalFeature::TokenCosine),);

        assert_eq!(
            iterator.next_back(),
            Some(CanonicalFeature::AstOperatorCosine),
        );

        assert_eq!(iterator.len(), CANONICAL_FEATURE_COUNT - 2,);
    }
}
