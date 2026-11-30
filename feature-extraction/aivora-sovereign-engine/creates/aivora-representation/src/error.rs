//! Operational errors for canonical model representations.
//!
//! This module defines a unified error boundary for the
//! representation pipelines of the Aivora Sovereign Engine.
//!
//! # Architectural Responsibilities
//!
//! - Preserve upstream extraction failures.
//! - Validate numerical representation dimensions.
//! - Validate handcrafted feature values.
//! - Validate vocabulary capacity and token assignments.
//! - Validate encoded sequence invariants.
//! - Report artifact compatibility and integrity failures.
//! - Report unsupported experimental configurations.
//! - Report disabled compile-time representation routes.
//! - Propagate recoverable resource failures.
//! - Provide stable machine-readable error identifiers.
//!
//! # Conditional Compilation
//!
//! The core error contract remains available without any optional
//! representation dependencies.
//!
//! Upstream typed error variants are conditionally compiled where
//! their corresponding dependencies are available.
//!
//! Structural failures use a type-erased standard error boundary
//! until the canonical structural adapter establishes its concrete
//! upstream integration contract.
//!
//! # Numerical Validation
//!
//! Handcrafted feature representations must contain the expected
//! number of finite numerical values within the interval [0, 1].
//!
//! Validation does not silently clamp, repair or replace values.
//!
//! The feature parity tolerance does not expand the valid
//! numerical domain.
//!
//! # Error Ordering
//!
//! Numerical dimensionality is validated before numerical values.
//!
//! Individual feature values are validated in canonical order.
//!
//! Validation terminates at the first encountered failure.
//!
//! # Privacy
//!
//! Ordinary diagnostics avoid reproducing original source-code
//! contents, vocabulary token bytes and arbitrary upstream
//! diagnostic messages.
//!
//! The original upstream error remains available through the
//! standard error source interface.
//!
//! Explicit inspection of an upstream error may expose additional
//! information and must be handled according to the application's
//! diagnostic and privacy policies.
//!
//! # Allocation Policy
//!
//! Recoverable allocation failures are represented explicitly.
//!
//! This module does not guarantee recovery from every possible
//! process-level allocation failure.
//!
//! Structural error type erasure requires a boxed allocation.
//!
//! # Scientific Boundaries
//!
//! Representation failures are not negative-class predictions.
//!
//! Invalid or unsupported inputs must remain distinguishable
//! from successfully evaluated dissimilar source-code pairs.
//!
//! Experimental cohort eligibility is evaluated independently
//! from this module's operational validation functions.

use core::fmt;

use std::collections::TryReserveError;
use std::error::Error;

use crate::schema::{
    CNN_WINDOW_COUNT, CanonicalFeature, ExperimentId, FEATURE_MAX_VALUE,
    FEATURE_MIN_VALUE, MAX_LEARNED_TOKENS, RepresentationKind, SEQUENCE_LENGTH,
    TokenId, VOCABULARY_SIZE, is_learned_token_id, is_valid_token_id,
    requires_truncation, retained_token_count, valid_window_count,
};

// ================================================================
// Stable operational error identifiers
// ================================================================

/// Error identifier for upstream lexical analysis failures.
pub const LEXER_ERROR_CODE: &str = "lexer_error";

/// Error identifier for lexical feature extraction failures.
pub const LEXICAL_ERROR_CODE: &str = "lexical_error";

/// Error identifier for structural feature extraction failures.
pub const STRUCTURAL_ERROR_CODE: &str = "structural_error";

/// Error identifier for recoverable allocation failures.
pub const ALLOCATION_FAILED_CODE: &str = "allocation_failed";

/// Error identifier for unsupported experiment identities.
pub const INVALID_EXPERIMENT_CODE: &str = "invalid_experiment";

/// Error identifier for disabled representation routes.
pub const DISABLED_ROUTE_CODE: &str = "disabled_route";

/// Error identifier for incompatible representation kinds.
pub const REPRESENTATION_MISMATCH_CODE: &str = "representation_mismatch";

/// Error identifier for invalid numerical feature dimensions.
pub const INVALID_FEATURE_COUNT_CODE: &str = "invalid_feature_count";

/// Error identifier for invalid numerical feature values.
pub const INVALID_FEATURE_VALUE_CODE: &str = "invalid_feature_value";

/// Error identifier for features absent from a representation.
pub const FEATURE_NOT_IN_REPRESENTATION_CODE: &str =
    "feature_not_in_representation";

/// Error identifier for excessive vocabulary capacity.
pub const VOCABULARY_CAPACITY_CODE: &str = "vocabulary_capacity_exceeded";

/// Error identifier for empty vocabulary entries.
pub const EMPTY_VOCABULARY_TOKEN_CODE: &str = "empty_vocabulary_token";

/// Error identifier for duplicate vocabulary token contents.
pub const DUPLICATE_VOCABULARY_TOKEN_CODE: &str = "duplicate_vocabulary_token";

/// Error identifier for duplicate vocabulary identifiers.
pub const DUPLICATE_VOCABULARY_ID_CODE: &str = "duplicate_vocabulary_id";

/// Error identifier for invalid vocabulary token identifiers.
pub const INVALID_VOCABULARY_ID_CODE: &str = "invalid_vocabulary_id";

/// Error identifier for unassigned learned vocabulary identifiers.
pub const UNASSIGNED_VOCABULARY_ID_CODE: &str = "unassigned_vocabulary_id";

/// Error identifier for invalid vocabulary identifier ordering.
pub const INVALID_VOCABULARY_ORDER_CODE: &str = "invalid_vocabulary_order";

/// Error identifier for missing vocabulary configuration.
pub const MISSING_VOCABULARY_CODE: &str = "missing_vocabulary";

/// Error identifier for invalid encoded sequence lengths.
pub const INVALID_SEQUENCE_LENGTH_CODE: &str = "invalid_sequence_length";

/// Error identifier for invalid encoded token identifiers.
pub const INVALID_TOKEN_ID_CODE: &str = "invalid_token_id";

/// Error identifier for unexpected padding positions.
pub const UNEXPECTED_PADDING_CODE: &str = "unexpected_padding";

/// Error identifier for missing required padding.
pub const MISSING_PADDING_CODE: &str = "missing_padding";

/// Error identifier for inconsistent sequence metadata.
pub const INVALID_SEQUENCE_METADATA_CODE: &str = "invalid_sequence_metadata";

/// Error identifier for invalid convolution mask lengths.
pub const INVALID_MASK_LENGTH_CODE: &str = "invalid_mask_length";

/// Error identifier for inconsistent convolution mask values.
pub const INVALID_MASK_VALUE_CODE: &str = "invalid_mask_value";

/// Error identifier for invalid convolution window indices.
pub const INVALID_WINDOW_INDEX_CODE: &str = "invalid_window_index";

/// Error identifier for incompatible artifact specifications.
pub const SPECIFICATION_MISMATCH_CODE: &str = "specification_mismatch";

/// Error identifier for artifact integrity failures.
pub const INTEGRITY_MISMATCH_CODE: &str = "integrity_mismatch";

/// Error identifier for malformed representation artifacts.
pub const INVALID_ARTIFACT_CODE: &str = "invalid_artifact";

/// Error identifier for representation artifact I/O failures.
pub const ARTIFACT_IO_CODE: &str = "artifact_io";

// ================================================================
// Canonical result type
// ================================================================

/// Result type used by canonical representation operations.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::error::RepresentationResult;
///
/// fn example() -> RepresentationResult<usize> {
///     Ok(22)
/// }
///
/// assert_eq!(example().unwrap(), 22);
/// ```
pub type RepresentationResult<T> = Result<T, RepresentationError>;

// ================================================================
// Error metadata identities
// ================================================================

/// Operational classification of representation failures.
///
/// Categories describe the primary failure boundary rather than
/// its severity or whether a caller should retry the operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ErrorCategory {
    /// Failure during upstream source-code analysis.
    Extraction = 0,

    /// Invalid experiment or representation configuration.
    Configuration = 1,

    /// Invalid handcrafted numerical representation.
    Numerical = 2,

    /// Invalid vocabulary contents or token assignments.
    Vocabulary = 3,

    /// Invalid sequence contents or sequence metadata.
    Sequence = 4,

    /// Invalid convolution window mask or window index.
    Mask = 5,

    /// Incompatible, malformed or corrupted artifact.
    Artifact = 6,

    /// Recoverable resource allocation failure.
    Resource = 7,

    /// Artifact input or output failure.
    Io = 8,
}

impl ErrorCategory {
    /// Returns the canonical error category name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Extraction => "extraction",
            Self::Configuration => "configuration",
            Self::Numerical => "numerical",
            Self::Vocabulary => "vocabulary",
            Self::Sequence => "sequence",
            Self::Mask => "mask",
            Self::Artifact => "artifact",
            Self::Resource => "resource",
            Self::Io => "io",
        }
    }
}

impl fmt::Display for ErrorCategory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Sequence metadata field associated with a validation failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SequenceField {
    /// Number of tokens in the original lexical representation.
    OriginalTokenCount = 0,

    /// Number of retained real token positions.
    RetainedTokenCount = 1,

    /// Number of artificial padding positions.
    PaddingCount = 2,

    /// Number of discarded source tokens.
    DiscardedTokenCount = 3,

    /// Number of retained unknown-token positions.
    UnknownTokenCount = 4,

    /// Whether the original sequence required truncation.
    Truncated = 5,

    /// Number of retained nonempty lexical segments.
    SegmentCount = 6,

    /// Position of the artificial truncation seam.
    SeamIndex = 7,

    /// Number of valid convolution windows.
    ValidWindowCount = 8,
}

impl SequenceField {
    /// Returns the canonical sequence metadata field name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::OriginalTokenCount => "original_token_count",
            Self::RetainedTokenCount => "retained_token_count",
            Self::PaddingCount => "padding_count",
            Self::DiscardedTokenCount => "discarded_token_count",
            Self::UnknownTokenCount => "unknown_token_count",
            Self::Truncated => "truncated",
            Self::SegmentCount => "segment_count",
            Self::SeamIndex => "seam_index",
            Self::ValidWindowCount => "valid_window_count",
        }
    }
}

impl fmt::Display for SequenceField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Specification boundary associated with artifact compatibility.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum SpecificationKind {
    /// Canonical lexical analysis specification.
    Lexical = 0,

    /// Canonical structural analysis specification.
    Structural = 1,

    /// Canonical model representation specification.
    Representation = 2,

    /// Vocabulary artifact serialization specification.
    Vocabulary = 3,

    /// Encoded sequence serialization specification.
    Sequence = 4,
}

impl SpecificationKind {
    /// Returns the canonical specification boundary name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Lexical => "lexical",
            Self::Structural => "structural",
            Self::Representation => "representation",
            Self::Vocabulary => "vocabulary",
            Self::Sequence => "sequence",
        }
    }
}

impl fmt::Display for SpecificationKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// Representation artifact associated with an operational failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ArtifactKind {
    /// Canonical vocabulary artifact.
    Vocabulary = 0,

    /// Handcrafted numerical feature artifact.
    Features = 1,

    /// Encoded token sequence artifact.
    Sequence = 2,

    /// Representation metadata or manifest artifact.
    Manifest = 3,
}

impl ArtifactKind {
    /// Returns the canonical artifact kind name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Vocabulary => "vocabulary",
            Self::Features => "features",
            Self::Sequence => "sequence",
            Self::Manifest => "manifest",
        }
    }
}

impl fmt::Display for ArtifactKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

// ================================================================
// Canonical operational error
// ================================================================

/// Failure encountered during canonical representation processing.
///
/// The error contract distinguishes upstream extraction failures,
/// invalid numerical representations, vocabulary failures,
/// sequence inconsistencies, artifact failures and unavailable
/// representation routes.
///
/// Ordinary formatting avoids printing arbitrary source text.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::error::{
///     RepresentationError,
///     ErrorCategory,
/// };
///
/// let error = RepresentationError::InvalidSequenceLength {
///     actual: 512,
/// };
///
/// assert_eq!(error.code(), "invalid_sequence_length");
/// assert_eq!(error.category(), ErrorCategory::Sequence);
/// ```
#[non_exhaustive]
pub enum RepresentationError {
    /// Upstream canonical lexical analysis failed.
    #[cfg(feature = "sequence")]
    Lexer(aivora_lexer::LexerError),

    /// Upstream handcrafted lexical feature extraction failed.
    #[cfg(feature = "lexical")]
    Lexical(aivora_lexical::LexicalError),

    /// Upstream canonical structural extraction failed.
    #[cfg(feature = "structural")]
    Structural(Box<dyn Error + Send + Sync + 'static>),

    /// A recoverable allocation reservation failed.
    AllocationFailed(TryReserveError),

    /// An unsupported experimental configuration was requested.
    InvalidExperiment,

    /// The requested representation route is not compiled in.
    DisabledRoute {
        /// Requested representation route.
        representation: RepresentationKind,
    },

    /// The supplied representation does not match the expected kind.
    RepresentationMismatch {
        /// Required representation kind.
        expected: RepresentationKind,

        /// Supplied representation kind.
        actual: RepresentationKind,
    },

    /// A numerical representation has an invalid feature count.
    InvalidFeatureCount {
        /// Representation being validated.
        representation: RepresentationKind,

        /// Expected number of numerical values.
        expected: usize,

        /// Supplied number of numerical values.
        actual: usize,
    },

    /// A handcrafted numerical feature is non-finite or out of range.
    InvalidFeatureValue {
        /// Canonical feature associated with the invalid value.
        feature: CanonicalFeature,

        /// Supplied numerical value.
        value: f64,
    },

    /// A feature does not belong to the requested representation.
    FeatureNotInRepresentation {
        /// Requested representation.
        representation: RepresentationKind,

        /// Feature that is absent from the representation.
        feature: CanonicalFeature,
    },

    /// A vocabulary exceeds its maximum learned-token capacity.
    VocabularyCapacityExceeded {
        /// Supplied number of learned entries.
        actual: usize,
    },

    /// A learned vocabulary entry contains no token bytes.
    EmptyVocabularyToken {
        /// Vocabulary entry index.
        index: usize,
    },

    /// Two learned vocabulary entries contain identical token bytes.
    DuplicateVocabularyToken {
        /// First occurrence of the duplicate token.
        first_index: usize,

        /// Subsequent occurrence of the duplicate token.
        duplicate_index: usize,
    },

    /// A vocabulary identifier has been assigned more than once.
    DuplicateVocabularyId {
        /// Repeated identifier.
        id: TokenId,
    },

    /// A vocabulary entry uses an invalid learned-token identifier.
    InvalidVocabularyId {
        /// Supplied identifier.
        id: TokenId,
    },

    /// A learned identifier is not assigned in the supplied vocabulary.
    UnassignedVocabularyId {
        /// Unassigned identifier.
        id: TokenId,
    },

    /// Vocabulary entries do not follow the required ID order.
    InvalidVocabularyOrder {
        /// Vocabulary entry index.
        index: usize,

        /// Expected identifier.
        expected: TokenId,

        /// Supplied identifier.
        actual: TokenId,
    },

    /// Sequence encoding was requested without a vocabulary.
    MissingVocabulary,

    /// An encoded sequence has an invalid number of positions.
    InvalidSequenceLength {
        /// Supplied number of encoded positions.
        actual: usize,
    },

    /// An encoded sequence contains an out-of-range token identifier.
    InvalidTokenId {
        /// Position of the invalid identifier.
        position: usize,

        /// Invalid token identifier.
        id: TokenId,
    },

    /// Artificial padding appears inside a real token segment.
    UnexpectedPadding {
        /// Position containing unexpected padding.
        position: usize,
    },

    /// A required padding position contains a real token identifier.
    MissingPadding {
        /// Position requiring artificial padding.
        position: usize,

        /// Supplied token identifier.
        id: TokenId,
    },

    /// Encoded sequence metadata contains an inconsistent value.
    InvalidSequenceMetadata {
        /// Metadata field associated with the failure.
        field: SequenceField,

        /// Required metadata value.
        expected: usize,

        /// Supplied metadata value.
        actual: usize,
    },

    /// A convolution window mask has an invalid number of entries.
    InvalidMaskLength {
        /// Supplied number of mask entries.
        actual: usize,
    },

    /// A convolution mask contains an inconsistent window value.
    InvalidMaskValue {
        /// Convolution window index.
        window: usize,

        /// Required validity value.
        expected: bool,

        /// Supplied validity value.
        actual: bool,
    },

    /// A requested convolution window index is out of range.
    InvalidWindowIndex {
        /// Requested convolution window index.
        index: usize,
    },

    /// An artifact uses an incompatible canonical specification.
    SpecificationMismatch {
        /// Specification boundary that failed compatibility checking.
        specification: SpecificationKind,
    },

    /// An artifact failed an integrity verification operation.
    IntegrityMismatch {
        /// Artifact associated with the integrity failure.
        artifact: ArtifactKind,
    },

    /// An artifact has malformed or unsupported contents.
    InvalidArtifact {
        /// Artifact associated with the validation failure.
        artifact: ArtifactKind,
    },

    /// An artifact input or output operation failed.
    ArtifactIo(std::io::Error),
}

// ================================================================
// Operational error construction and classification
// ================================================================

impl RepresentationError {
    /// Wraps an upstream structural extraction error.
    ///
    /// The concrete upstream error remains available through the
    /// standard error source interface.
    ///
    /// Ordinary representation diagnostics do not reproduce its
    /// arbitrary error message.
    ///
    /// This operation requires a boxed allocation.
    #[cfg(feature = "structural")]
    #[must_use]
    pub fn structural<E>(error: E) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        Self::Structural(Box::new(error))
    }

    /// Returns a stable machine-readable error identifier.
    ///
    /// Identifiers are independent of human-readable formatting.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_representation::error::RepresentationError;
    ///
    /// let error = RepresentationError::MissingVocabulary;
    ///
    /// assert_eq!(error.code(), "missing_vocabulary");
    /// ```
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            #[cfg(feature = "sequence")]
            Self::Lexer(_) => LEXER_ERROR_CODE,

            #[cfg(feature = "lexical")]
            Self::Lexical(_) => LEXICAL_ERROR_CODE,

            #[cfg(feature = "structural")]
            Self::Structural(_) => STRUCTURAL_ERROR_CODE,

            Self::AllocationFailed(_) => ALLOCATION_FAILED_CODE,

            Self::InvalidExperiment => INVALID_EXPERIMENT_CODE,

            Self::DisabledRoute { .. } => DISABLED_ROUTE_CODE,

            Self::RepresentationMismatch { .. } => REPRESENTATION_MISMATCH_CODE,

            Self::InvalidFeatureCount { .. } => INVALID_FEATURE_COUNT_CODE,

            Self::InvalidFeatureValue { .. } => INVALID_FEATURE_VALUE_CODE,

            Self::FeatureNotInRepresentation { .. } => {
                FEATURE_NOT_IN_REPRESENTATION_CODE
            }

            Self::VocabularyCapacityExceeded { .. } => VOCABULARY_CAPACITY_CODE,

            Self::EmptyVocabularyToken { .. } => EMPTY_VOCABULARY_TOKEN_CODE,

            Self::DuplicateVocabularyToken { .. } => {
                DUPLICATE_VOCABULARY_TOKEN_CODE
            }

            Self::DuplicateVocabularyId { .. } => DUPLICATE_VOCABULARY_ID_CODE,

            Self::InvalidVocabularyId { .. } => INVALID_VOCABULARY_ID_CODE,

            Self::UnassignedVocabularyId { .. } => {
                UNASSIGNED_VOCABULARY_ID_CODE
            }

            Self::InvalidVocabularyOrder { .. } => {
                INVALID_VOCABULARY_ORDER_CODE
            }

            Self::MissingVocabulary => MISSING_VOCABULARY_CODE,

            Self::InvalidSequenceLength { .. } => INVALID_SEQUENCE_LENGTH_CODE,

            Self::InvalidTokenId { .. } => INVALID_TOKEN_ID_CODE,

            Self::UnexpectedPadding { .. } => UNEXPECTED_PADDING_CODE,

            Self::MissingPadding { .. } => MISSING_PADDING_CODE,

            Self::InvalidSequenceMetadata { .. } => {
                INVALID_SEQUENCE_METADATA_CODE
            }

            Self::InvalidMaskLength { .. } => INVALID_MASK_LENGTH_CODE,

            Self::InvalidMaskValue { .. } => INVALID_MASK_VALUE_CODE,

            Self::InvalidWindowIndex { .. } => INVALID_WINDOW_INDEX_CODE,

            Self::SpecificationMismatch { .. } => SPECIFICATION_MISMATCH_CODE,

            Self::IntegrityMismatch { .. } => INTEGRITY_MISMATCH_CODE,

            Self::InvalidArtifact { .. } => INVALID_ARTIFACT_CODE,

            Self::ArtifactIo(_) => ARTIFACT_IO_CODE,
        }
    }

    /// Returns the primary operational error category.
    ///
    /// Wrapped upstream errors retain the extraction category.
    ///
    /// The underlying error may contain additional operational
    /// classifications, including resource or input failures.
    #[must_use]
    pub const fn category(&self) -> ErrorCategory {
        match self {
            #[cfg(feature = "sequence")]
            Self::Lexer(_) => ErrorCategory::Extraction,

            #[cfg(feature = "lexical")]
            Self::Lexical(_) => ErrorCategory::Extraction,

            #[cfg(feature = "structural")]
            Self::Structural(_) => ErrorCategory::Extraction,

            Self::AllocationFailed(_) => ErrorCategory::Resource,

            Self::InvalidExperiment
            | Self::DisabledRoute { .. }
            | Self::RepresentationMismatch { .. } => {
                ErrorCategory::Configuration
            }

            Self::InvalidFeatureCount { .. }
            | Self::InvalidFeatureValue { .. }
            | Self::FeatureNotInRepresentation { .. } => {
                ErrorCategory::Numerical
            }

            Self::VocabularyCapacityExceeded { .. }
            | Self::EmptyVocabularyToken { .. }
            | Self::DuplicateVocabularyToken { .. }
            | Self::DuplicateVocabularyId { .. }
            | Self::InvalidVocabularyId { .. }
            | Self::UnassignedVocabularyId { .. }
            | Self::InvalidVocabularyOrder { .. }
            | Self::MissingVocabulary => ErrorCategory::Vocabulary,

            Self::InvalidSequenceLength { .. }
            | Self::InvalidTokenId { .. }
            | Self::UnexpectedPadding { .. }
            | Self::MissingPadding { .. }
            | Self::InvalidSequenceMetadata { .. } => ErrorCategory::Sequence,

            Self::InvalidMaskLength { .. }
            | Self::InvalidMaskValue { .. }
            | Self::InvalidWindowIndex { .. } => ErrorCategory::Mask,

            Self::SpecificationMismatch { .. }
            | Self::IntegrityMismatch { .. }
            | Self::InvalidArtifact { .. } => ErrorCategory::Artifact,

            Self::ArtifactIo(_) => ErrorCategory::Io,
        }
    }

    /// Returns whether the failure originated in an extractor.
    #[must_use]
    pub const fn is_extraction_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Extraction,)
    }

    /// Returns whether the failure concerns route configuration.
    #[must_use]
    pub const fn is_configuration_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Configuration,)
    }

    /// Returns whether the failure concerns numerical features.
    #[must_use]
    pub const fn is_numerical_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Numerical,)
    }

    /// Returns whether the failure concerns vocabulary data.
    #[must_use]
    pub const fn is_vocabulary_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Vocabulary,)
    }

    /// Returns whether the failure concerns an encoded sequence.
    #[must_use]
    pub const fn is_sequence_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Sequence,)
    }

    /// Returns whether the failure concerns convolution masks.
    #[must_use]
    pub const fn is_mask_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Mask)
    }

    /// Returns whether the failure concerns artifact validation.
    #[must_use]
    pub const fn is_artifact_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Artifact)
    }

    /// Returns whether the failure concerns artifact I/O.
    #[must_use]
    pub const fn is_io_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Io)
    }

    /// Returns whether a known recoverable resource failure occurred.
    ///
    /// Direct allocation failures and typed lexical resource
    /// failures are recognized.
    ///
    /// Type-erased structural failures cannot be classified more
    /// precisely without inspecting the concrete upstream error.
    #[must_use]
    pub fn is_resource_error(&self) -> bool {
        match self {
            Self::AllocationFailed(_) => true,

            #[cfg(feature = "sequence")]
            Self::Lexer(error) => error.is_resource_error(),

            #[cfg(feature = "lexical")]
            Self::Lexical(error) => error.is_resource_error(),

            _ => false,
        }
    }

    /// Returns whether a typed upstream source input error occurred.
    ///
    /// This predicate recognizes the typed lexical error contracts.
    ///
    /// It does not classify arbitrary structural errors or imply
    /// experimental dataset eligibility.
    #[must_use]
    pub fn is_input_error(&self) -> bool {
        match self {
            #[cfg(feature = "sequence")]
            Self::Lexer(error) => error.is_input_error(),

            #[cfg(feature = "lexical")]
            Self::Lexical(error) => error.is_input_error(),

            _ => false,
        }
    }

    /// Returns whether the requested representation route is disabled.
    #[must_use]
    pub const fn is_disabled_route(&self) -> bool {
        matches!(self, Self::DisabledRoute { .. })
    }

    /// Returns the canonical feature associated with the failure.
    #[must_use]
    pub const fn feature(&self) -> Option<CanonicalFeature> {
        match self {
            Self::InvalidFeatureValue { feature, .. }
            | Self::FeatureNotInRepresentation { feature, .. } => {
                Some(*feature)
            }

            _ => None,
        }
    }

    /// Returns the invalid numerical feature value, if available.
    #[must_use]
    pub const fn feature_value(&self) -> Option<f64> {
        match self {
            Self::InvalidFeatureValue { value, .. } => Some(*value),

            _ => None,
        }
    }

    /// Returns the associated representation kind, if available.
    ///
    /// For a representation mismatch, this returns the required
    /// representation rather than the supplied representation.
    #[must_use]
    pub const fn representation(&self) -> Option<RepresentationKind> {
        match self {
            Self::DisabledRoute { representation }
            | Self::InvalidFeatureCount { representation, .. }
            | Self::FeatureNotInRepresentation { representation, .. } => {
                Some(*representation)
            }

            Self::RepresentationMismatch { expected, .. } => Some(*expected),

            _ => None,
        }
    }

    /// Returns the expected and actual numerical feature counts.
    #[must_use]
    pub const fn feature_counts(&self) -> Option<(usize, usize)> {
        match self {
            Self::InvalidFeatureCount {
                expected, actual, ..
            } => Some((*expected, *actual)),

            _ => None,
        }
    }

    /// Returns the inconsistent sequence metadata field.
    #[must_use]
    pub const fn sequence_field(&self) -> Option<SequenceField> {
        match self {
            Self::InvalidSequenceMetadata { field, .. } => Some(*field),

            _ => None,
        }
    }

    /// Returns an associated sequence position or window index.
    #[must_use]
    pub const fn position(&self) -> Option<usize> {
        match self {
            Self::InvalidTokenId { position, .. }
            | Self::UnexpectedPadding { position }
            | Self::MissingPadding { position, .. } => Some(*position),

            Self::InvalidMaskValue { window, .. } => Some(*window),

            Self::InvalidWindowIndex { index } => Some(*index),

            _ => None,
        }
    }

    /// Returns the associated invalid or repeated token identifier.
    #[must_use]
    pub const fn token_id(&self) -> Option<TokenId> {
        match self {
            Self::DuplicateVocabularyId { id }
            | Self::InvalidVocabularyId { id }
            | Self::UnassignedVocabularyId { id }
            | Self::InvalidTokenId { id, .. }
            | Self::MissingPadding { id, .. } => Some(*id),

            Self::InvalidVocabularyOrder { actual, .. } => Some(*actual),

            _ => None,
        }
    }

    /// Returns the directly wrapped lexer error.
    #[cfg(feature = "sequence")]
    #[must_use]
    pub const fn lexer_error(&self) -> Option<&aivora_lexer::LexerError> {
        match self {
            Self::Lexer(error) => Some(error),
            _ => None,
        }
    }

    /// Returns the directly wrapped lexical feature extraction error.
    #[cfg(feature = "lexical")]
    #[must_use]
    pub const fn lexical_error(&self) -> Option<&aivora_lexical::LexicalError> {
        match self {
            Self::Lexical(error) => Some(error),
            _ => None,
        }
    }

    /// Returns the directly wrapped structural extraction error.
    #[cfg(feature = "structural")]
    #[must_use]
    pub fn structural_error(
        &self,
    ) -> Option<&(dyn Error + Send + Sync + 'static)> {
        match self {
            Self::Structural(error) => Some(error.as_ref()),
            _ => None,
        }
    }

    /// Returns a directly wrapped allocation reservation failure.
    #[must_use]
    pub const fn allocation_error(&self) -> Option<&TryReserveError> {
        match self {
            Self::AllocationFailed(error) => Some(error),
            _ => None,
        }
    }

    /// Returns a directly wrapped artifact I/O failure.
    #[must_use]
    pub const fn io_error(&self) -> Option<&std::io::Error> {
        match self {
            Self::ArtifactIo(error) => Some(error),
            _ => None,
        }
    }
}

// ================================================================
// Human-readable diagnostics
// ================================================================

impl fmt::Display for RepresentationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            #[cfg(feature = "sequence")]
            Self::Lexer(error) => {
                write!(
                    formatter,
                    "canonical lexical analysis failed ({})",
                    error.code(),
                )
            }

            #[cfg(feature = "lexical")]
            Self::Lexical(error) => {
                write!(
                    formatter,
                    "lexical feature extraction failed ({})",
                    error.code(),
                )
            }

            #[cfg(feature = "structural")]
            Self::Structural(_) => {
                formatter.write_str("structural feature extraction failed")
            }

            Self::AllocationFailed(_) => formatter
                .write_str("representation allocation reservation failed"),

            Self::InvalidExperiment => {
                formatter.write_str("unsupported experimental configuration")
            }

            Self::DisabledRoute { representation } => {
                write!(
                    formatter,
                    "representation route '{representation}' \
                     is disabled",
                )
            }

            Self::RepresentationMismatch { expected, actual } => {
                write!(
                    formatter,
                    "representation mismatch: expected \
                     '{expected}', received '{actual}'",
                )
            }

            Self::InvalidFeatureCount {
                representation,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "invalid {representation} feature count: \
                     expected {expected}, received {actual}",
                )
            }

            Self::InvalidFeatureValue { feature, value } => {
                write!(
                    formatter,
                    "invalid feature {} ({}): received {value}, \
                     expected a finite value within [0, 1]",
                    feature.id(),
                    feature.name(),
                )
            }

            Self::FeatureNotInRepresentation {
                representation,
                feature,
            } => {
                write!(
                    formatter,
                    "feature {} does not belong to \
                     representation '{representation}'",
                    feature.id(),
                )
            }

            Self::VocabularyCapacityExceeded { actual } => {
                write!(
                    formatter,
                    "vocabulary capacity exceeded: \
                     maximum {MAX_LEARNED_TOKENS} learned entries, \
                     received {actual}",
                )
            }

            Self::EmptyVocabularyToken { index } => {
                write!(formatter, "empty vocabulary token at entry {index}",)
            }

            Self::DuplicateVocabularyToken {
                first_index,
                duplicate_index,
            } => {
                write!(
                    formatter,
                    "duplicate vocabulary token at entry \
                     {duplicate_index}; first occurrence \
                     at entry {first_index}",
                )
            }

            Self::DuplicateVocabularyId { id } => {
                write!(formatter, "duplicate vocabulary identifier {id}",)
            }

            Self::InvalidVocabularyId { id } => {
                write!(
                    formatter,
                    "invalid learned vocabulary identifier {id}; \
                     expected an identifier from 2 through 127",
                )
            }

            Self::UnassignedVocabularyId { id } => {
                write!(formatter, "unassigned vocabulary identifier {id}",)
            }

            Self::InvalidVocabularyOrder {
                index,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "invalid vocabulary order at entry {index}: \
                     expected identifier {expected}, \
                     received {actual}",
                )
            }

            Self::MissingVocabulary => formatter
                .write_str("sequence representation requires a vocabulary"),

            Self::InvalidSequenceLength { actual } => {
                write!(
                    formatter,
                    "invalid encoded sequence length: \
                     expected {SEQUENCE_LENGTH}, received {actual}",
                )
            }

            Self::InvalidTokenId { position, id } => {
                write!(
                    formatter,
                    "invalid token identifier {id} at \
                     encoded position {position}; \
                     vocabulary capacity is {VOCABULARY_SIZE}",
                )
            }

            Self::UnexpectedPadding { position } => {
                write!(
                    formatter,
                    "unexpected padding at real token \
                     position {position}",
                )
            }

            Self::MissingPadding { position, id } => {
                write!(
                    formatter,
                    "missing padding at position {position}: \
                     received token identifier {id}",
                )
            }

            Self::InvalidSequenceMetadata {
                field,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "invalid sequence metadata '{field}': \
                     expected {expected}, received {actual}",
                )
            }

            Self::InvalidMaskLength { actual } => {
                write!(
                    formatter,
                    "invalid convolution mask length: \
                     expected {CNN_WINDOW_COUNT}, \
                     received {actual}",
                )
            }

            Self::InvalidMaskValue {
                window,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "invalid convolution mask at window {window}: \
                     expected {expected}, received {actual}",
                )
            }

            Self::InvalidWindowIndex { index } => {
                write!(
                    formatter,
                    "invalid convolution window index {index}; \
                     window count is {CNN_WINDOW_COUNT}",
                )
            }

            Self::SpecificationMismatch { specification } => {
                write!(formatter, "incompatible {specification} specification",)
            }

            Self::IntegrityMismatch { artifact } => {
                write!(
                    formatter,
                    "{artifact} artifact integrity \
                     verification failed",
                )
            }

            Self::InvalidArtifact { artifact } => {
                write!(
                    formatter,
                    "malformed or unsupported {artifact} artifact",
                )
            }

            Self::ArtifactIo(error) => {
                write!(
                    formatter,
                    "representation artifact I/O failed ({:?})",
                    error.kind(),
                )
            }
        }
    }
}

// ================================================================
// Privacy-conscious debug diagnostics
// ================================================================

impl fmt::Debug for RepresentationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("RepresentationError")
            .field("code", &self.code())
            .field("category", &self.category())
            .field("message", &format_args!("{self}"))
            .finish()
    }
}

// ================================================================
// Standard error integration
// ================================================================

impl Error for RepresentationError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            #[cfg(feature = "sequence")]
            Self::Lexer(error) => Some(error),

            #[cfg(feature = "lexical")]
            Self::Lexical(error) => Some(error),

            #[cfg(feature = "structural")]
            Self::Structural(error) => Some(error.as_ref()),

            Self::AllocationFailed(error) => Some(error),

            Self::ArtifactIo(error) => Some(error),

            _ => None,
        }
    }
}

#[cfg(feature = "sequence")]
impl From<aivora_lexer::LexerError> for RepresentationError {
    fn from(error: aivora_lexer::LexerError) -> Self {
        Self::Lexer(error)
    }
}

#[cfg(feature = "lexical")]
impl From<aivora_lexical::LexicalError> for RepresentationError {
    fn from(error: aivora_lexical::LexicalError) -> Self {
        Self::Lexical(error)
    }
}

impl From<TryReserveError> for RepresentationError {
    fn from(error: TryReserveError) -> Self {
        Self::AllocationFailed(error)
    }
}

impl From<std::io::Error> for RepresentationError {
    fn from(error: std::io::Error) -> Self {
        Self::ArtifactIo(error)
    }
}

// ================================================================
// Experiment and representation validation
// ================================================================

/// Resolves an exact canonical experiment identifier.
///
/// # Errors
///
/// Returns [`RepresentationError::InvalidExperiment`] when the
/// identifier does not correspond to a canonical experiment.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::error::validate_experiment_id;
/// use aivora_representation::ExperimentId;
///
/// assert_eq!(
///     validate_experiment_id("E10").unwrap(),
///     ExperimentId::E10,
/// );
///
/// assert!(validate_experiment_id("E11").is_err());
/// ```
pub fn validate_experiment_id(id: &str) -> RepresentationResult<ExperimentId> {
    ExperimentId::from_id(id).ok_or(RepresentationError::InvalidExperiment)
}

/// Validates that a representation route is compiled into the crate.
///
/// # Errors
///
/// Returns [`RepresentationError::DisabledRoute`] when the
/// corresponding Cargo feature is disabled.
pub const fn validate_route(
    representation: RepresentationKind,
) -> RepresentationResult<()> {
    if representation.is_enabled() {
        Ok(())
    } else {
        Err(RepresentationError::DisabledRoute { representation })
    }
}

/// Validates that an experiment's representation route is enabled.
///
/// # Errors
///
/// Returns a disabled-route error when the experiment's required
/// representation is unavailable in the current compilation.
pub const fn validate_experiment_route(
    experiment: ExperimentId,
) -> RepresentationResult<()> {
    validate_route(experiment.representation())
}

/// Validates agreement between two representation identities.
///
/// # Errors
///
/// Returns [`RepresentationError::RepresentationMismatch`] when
/// the supplied identity differs from the expected identity.
pub const fn validate_representation_kind(
    expected: RepresentationKind,
    actual: RepresentationKind,
) -> RepresentationResult<()> {
    if expected.index() == actual.index() {
        Ok(())
    } else {
        Err(RepresentationError::RepresentationMismatch { expected, actual })
    }
}

// ================================================================
// Numerical representation validation
// ================================================================

/// Validates the dimension of a handcrafted numerical representation.
///
/// Sequence representations do not support handcrafted numerical
/// feature arrays.
///
/// # Errors
///
/// Returns an invalid feature-count error for incorrect numerical
/// dimensions, or a representation mismatch for sequence inputs.
pub const fn validate_feature_count(
    representation: RepresentationKind,
    actual: usize,
) -> RepresentationResult<()> {
    match representation.feature_count() {
        Some(expected) if expected == actual => Ok(()),

        Some(expected) => Err(RepresentationError::InvalidFeatureCount {
            representation,
            expected,
            actual,
        }),

        None => Err(RepresentationError::RepresentationMismatch {
            expected: RepresentationKind::Hybrid,
            actual: representation,
        }),
    }
}

/// Validates one canonical numerical feature value.
///
/// Negative zero is accepted because it belongs to the inclusive
/// numerical interval.
///
/// # Errors
///
/// Returns an invalid feature-value error for non-finite or
/// out-of-domain values.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::CanonicalFeature;
/// use aivora_representation::error::validate_feature_value;
///
/// let feature = CanonicalFeature::TokenCosine;
///
/// assert!(validate_feature_value(feature, 0.5).is_ok());
/// assert!(validate_feature_value(feature, 0.0).is_ok());
/// assert!(validate_feature_value(feature, 1.0).is_ok());
/// assert!(validate_feature_value(feature, f64::NAN).is_err());
/// assert!(validate_feature_value(feature, 1.1).is_err());
/// ```
pub fn validate_feature_value(
    feature: CanonicalFeature,
    value: f64,
) -> RepresentationResult<()> {
    if value.is_finite()
        && (FEATURE_MIN_VALUE..=FEATURE_MAX_VALUE).contains(&value)
    {
        Ok(())
    } else {
        Err(RepresentationError::InvalidFeatureValue { feature, value })
    }
}

/// Validates membership of a feature in a representation.
///
/// Returns the representation-local numerical index.
///
/// # Errors
///
/// Returns a feature membership error if the representation does
/// not contain the requested canonical feature.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::{
///     CanonicalFeature,
///     RepresentationKind,
/// };
///
/// use aivora_representation::error::validate_feature_membership;
///
/// assert_eq!(
///     validate_feature_membership(
///         RepresentationKind::Structural,
///         CanonicalFeature::AstNodeCosine,
///     ).unwrap(),
///     0,
/// );
/// ```
pub const fn validate_feature_membership(
    representation: RepresentationKind,
    feature: CanonicalFeature,
) -> RepresentationResult<usize> {
    match feature.index_in(representation) {
        Some(index) => Ok(index),

        None => Err(RepresentationError::FeatureNotInRepresentation {
            representation,
            feature,
        }),
    }
}

/// Validates a complete handcrafted numerical representation.
///
/// Dimensionality is checked before individual values.
///
/// Feature validation follows the requested representation's
/// canonical local order.
///
/// # Errors
///
/// Returns the first dimensionality, representation or numerical
/// validation failure.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::RepresentationKind;
/// use aivora_representation::error::validate_feature_values;
///
/// assert!(
///     validate_feature_values(
///         RepresentationKind::Hybrid,
///         &[0.5; 22],
///     ).is_ok()
/// );
///
/// assert!(
///     validate_feature_values(
///         RepresentationKind::Hybrid,
///         &[0.5; 11],
///     ).is_err()
/// );
/// ```
pub fn validate_feature_values(
    representation: RepresentationKind,
    values: &[f64],
) -> RepresentationResult<()> {
    validate_feature_count(representation, values.len())?;

    for (&feature, &value) in crate::schema::features_for(representation)
        .iter()
        .zip(values)
    {
        validate_feature_value(feature, value)?;
    }

    Ok(())
}

// ================================================================
// Vocabulary validation
// ================================================================

/// Validates the number of learned vocabulary entries.
///
/// Empty vocabularies are permitted. Such vocabularies can map
/// every real token to UNK.
///
/// Experimental vocabulary fitting policies are defined
/// independently.
///
/// # Errors
///
/// Returns a vocabulary capacity error when the learned entry
/// count exceeds the canonical maximum.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::error::validate_vocabulary_capacity;
///
/// assert!(validate_vocabulary_capacity(0).is_ok());
/// assert!(validate_vocabulary_capacity(126).is_ok());
/// assert!(validate_vocabulary_capacity(127).is_err());
/// ```
pub const fn validate_vocabulary_capacity(
    actual: usize,
) -> RepresentationResult<()> {
    if actual <= MAX_LEARNED_TOKENS {
        Ok(())
    } else {
        Err(RepresentationError::VocabularyCapacityExceeded { actual })
    }
}

/// Validates that a learned vocabulary entry contains token bytes.
///
/// This operation does not independently validate UTF-8,
/// normalization provenance or vocabulary uniqueness.
///
/// # Errors
///
/// Returns an empty vocabulary token error for empty byte slices.
pub const fn validate_vocabulary_token(
    index: usize,
    token: &[u8],
) -> RepresentationResult<()> {
    if token.is_empty() {
        Err(RepresentationError::EmptyVocabularyToken { index })
    } else {
        Ok(())
    }
}

/// Validates that an identifier belongs to the learned-token range.
///
/// PAD and UNK cannot be assigned to learned vocabulary entries.
///
/// # Errors
///
/// Returns an invalid vocabulary identifier error for reserved
/// special identifiers or values outside the vocabulary capacity.
pub const fn validate_learned_token_id(
    id: TokenId,
) -> RepresentationResult<()> {
    if is_learned_token_id(id) {
        Ok(())
    } else {
        Err(RepresentationError::InvalidVocabularyId { id })
    }
}

// ================================================================
// Encoded sequence validation
// ================================================================

/// Validates the number of encoded token positions.
///
/// # Errors
///
/// Returns an invalid sequence-length error when the supplied
/// number of positions differs from the canonical sequence length.
pub const fn validate_sequence_length(
    actual: usize,
) -> RepresentationResult<()> {
    if actual == SEQUENCE_LENGTH {
        Ok(())
    } else {
        Err(RepresentationError::InvalidSequenceLength { actual })
    }
}

/// Validates the numerical capacity of one encoded token identifier.
///
/// This function does not establish whether the identifier is
/// assigned in a particular vocabulary.
///
/// # Errors
///
/// Returns an invalid token identifier error if the supplied
/// identifier exceeds the canonical vocabulary capacity.
pub const fn validate_token_id(
    position: usize,
    id: TokenId,
) -> RepresentationResult<()> {
    if is_valid_token_id(id) {
        Ok(())
    } else {
        Err(RepresentationError::InvalidTokenId { position, id })
    }
}

/// Validates an exact sequence metadata value.
///
/// # Errors
///
/// Returns an inconsistent sequence metadata error when the
/// supplied and required values differ.
pub const fn validate_sequence_metadata_value(
    field: SequenceField,
    expected: usize,
    actual: usize,
) -> RepresentationResult<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(RepresentationError::InvalidSequenceMetadata {
            field,
            expected,
            actual,
        })
    }
}

/// Validates canonical retained token cardinality.
///
/// # Errors
///
/// Returns inconsistent sequence metadata when the retained
/// count does not match the canonical truncation policy.
pub const fn validate_retained_count(
    original: usize,
    retained: usize,
) -> RepresentationResult<()> {
    validate_sequence_metadata_value(
        SequenceField::RetainedTokenCount,
        retained_token_count(original),
        retained,
    )
}

/// Validates canonical sequence truncation status.
///
/// # Errors
///
/// Returns inconsistent sequence metadata when the supplied
/// truncation status differs from the canonical policy.
pub const fn validate_truncation_status(
    original: usize,
    truncated: bool,
) -> RepresentationResult<()> {
    validate_sequence_metadata_value(
        SequenceField::Truncated,
        requires_truncation(original) as usize,
        truncated as usize,
    )
}

/// Validates canonical convolution window cardinality.
///
/// # Errors
///
/// Returns inconsistent sequence metadata when the supplied
/// valid window count differs from the canonical policy.
pub const fn validate_window_count(
    original: usize,
    actual: usize,
) -> RepresentationResult<()> {
    validate_sequence_metadata_value(
        SequenceField::ValidWindowCount,
        valid_window_count(original),
        actual,
    )
}

// ================================================================
// Convolution mask validation
// ================================================================

/// Validates the dimensionality of a convolution window mask.
///
/// # Errors
///
/// Returns an invalid mask-length error when the supplied
/// mask does not contain the canonical number of windows.
pub const fn validate_mask_length(actual: usize) -> RepresentationResult<()> {
    if actual == CNN_WINDOW_COUNT {
        Ok(())
    } else {
        Err(RepresentationError::InvalidMaskLength { actual })
    }
}

/// Validates a zero-based convolution window index.
///
/// # Errors
///
/// Returns an invalid window-index error when the supplied index
/// is outside the canonical convolution window range.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::error::validate_window_index;
///
/// assert!(validate_window_index(0).is_ok());
/// assert!(validate_window_index(1021).is_ok());
/// assert!(validate_window_index(1022).is_err());
/// ```
pub const fn validate_window_index(index: usize) -> RepresentationResult<()> {
    if index < CNN_WINDOW_COUNT {
        Ok(())
    } else {
        Err(RepresentationError::InvalidWindowIndex { index })
    }
}

/// Validates one convolution mask entry.
///
/// Window dimensionality is checked before the Boolean mask value.
///
/// # Errors
///
/// Returns an invalid window index or an inconsistent mask value.
pub const fn validate_mask_value(
    window: usize,
    expected: bool,
    actual: bool,
) -> RepresentationResult<()> {
    if window >= CNN_WINDOW_COUNT {
        return Err(RepresentationError::InvalidWindowIndex { index: window });
    }

    if expected == actual {
        Ok(())
    } else {
        Err(RepresentationError::InvalidMaskValue {
            window,
            expected,
            actual,
        })
    }
}

// ================================================================
// Artifact compatibility validation
// ================================================================

/// Validates exact canonical specification compatibility.
///
/// Neither whitespace normalization nor case folding is applied.
///
/// Supplied specification strings are not retained in the error.
///
/// # Errors
///
/// Returns a specification mismatch if the identifiers differ.
pub fn validate_specification(
    specification: SpecificationKind,
    expected: &str,
    actual: &str,
) -> RepresentationResult<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(RepresentationError::SpecificationMismatch { specification })
    }
}

/// Validates a supplied artifact integrity comparison.
///
/// This function compares already computed integrity bytes.
///
/// It does not compute a cryptographic digest, authenticate an
/// artifact or establish the trustworthiness of its producer.
///
/// This operation is intended for public artifact checksums,
/// not secret authentication material.
///
/// # Errors
///
/// Returns an integrity mismatch when the supplied byte
/// sequences differ.
pub fn validate_integrity(
    artifact: ArtifactKind,
    expected: &[u8],
    actual: &[u8],
) -> RepresentationResult<()> {
    if !expected.is_empty() && expected == actual {
        Ok(())
    } else {
        Err(RepresentationError::IntegrityMismatch { artifact })
    }
}

// ================================================================
// Unit tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeSet;

    // ------------------------------------------------------------
    // Error metadata
    // ------------------------------------------------------------

    #[test]
    fn error_category_names_are_unique() {
        let categories = [
            ErrorCategory::Extraction,
            ErrorCategory::Configuration,
            ErrorCategory::Numerical,
            ErrorCategory::Vocabulary,
            ErrorCategory::Sequence,
            ErrorCategory::Mask,
            ErrorCategory::Artifact,
            ErrorCategory::Resource,
            ErrorCategory::Io,
        ];

        let names: BTreeSet<_> =
            categories.into_iter().map(ErrorCategory::name).collect();

        assert_eq!(names.len(), categories.len());
    }

    #[test]
    fn category_display_matches_canonical_name() {
        for category in [
            ErrorCategory::Extraction,
            ErrorCategory::Configuration,
            ErrorCategory::Numerical,
            ErrorCategory::Vocabulary,
            ErrorCategory::Sequence,
            ErrorCategory::Mask,
            ErrorCategory::Artifact,
            ErrorCategory::Resource,
            ErrorCategory::Io,
        ] {
            assert_eq!(category.to_string(), category.name());
        }
    }

    #[test]
    fn sequence_field_names_are_unique() {
        let fields = [
            SequenceField::OriginalTokenCount,
            SequenceField::RetainedTokenCount,
            SequenceField::PaddingCount,
            SequenceField::DiscardedTokenCount,
            SequenceField::UnknownTokenCount,
            SequenceField::Truncated,
            SequenceField::SegmentCount,
            SequenceField::SeamIndex,
            SequenceField::ValidWindowCount,
        ];

        let names: BTreeSet<_> =
            fields.into_iter().map(SequenceField::name).collect();

        assert_eq!(names.len(), fields.len());
    }

    #[test]
    fn sequence_field_display_is_canonical() {
        assert_eq!(
            SequenceField::RetainedTokenCount.to_string(),
            "retained_token_count",
        );
    }

    #[test]
    fn specification_display_is_canonical() {
        assert_eq!(
            SpecificationKind::Representation.to_string(),
            "representation",
        );
    }

    #[test]
    fn artifact_display_is_canonical() {
        assert_eq!(ArtifactKind::Vocabulary.to_string(), "vocabulary",);
    }

    #[test]
    fn error_codes_are_unique_and_canonical() {
        let codes = [
            LEXER_ERROR_CODE,
            LEXICAL_ERROR_CODE,
            STRUCTURAL_ERROR_CODE,
            ALLOCATION_FAILED_CODE,
            INVALID_EXPERIMENT_CODE,
            DISABLED_ROUTE_CODE,
            REPRESENTATION_MISMATCH_CODE,
            INVALID_FEATURE_COUNT_CODE,
            INVALID_FEATURE_VALUE_CODE,
            FEATURE_NOT_IN_REPRESENTATION_CODE,
            VOCABULARY_CAPACITY_CODE,
            EMPTY_VOCABULARY_TOKEN_CODE,
            DUPLICATE_VOCABULARY_TOKEN_CODE,
            DUPLICATE_VOCABULARY_ID_CODE,
            INVALID_VOCABULARY_ID_CODE,
            UNASSIGNED_VOCABULARY_ID_CODE,
            INVALID_VOCABULARY_ORDER_CODE,
            MISSING_VOCABULARY_CODE,
            INVALID_SEQUENCE_LENGTH_CODE,
            INVALID_TOKEN_ID_CODE,
            UNEXPECTED_PADDING_CODE,
            MISSING_PADDING_CODE,
            INVALID_SEQUENCE_METADATA_CODE,
            INVALID_MASK_LENGTH_CODE,
            INVALID_MASK_VALUE_CODE,
            INVALID_WINDOW_INDEX_CODE,
            SPECIFICATION_MISMATCH_CODE,
            INTEGRITY_MISMATCH_CODE,
            INVALID_ARTIFACT_CODE,
            ARTIFACT_IO_CODE,
        ];

        let unique: BTreeSet<_> = codes.into_iter().collect();

        assert_eq!(unique.len(), codes.len());

        for code in codes {
            assert!(!code.is_empty());

            assert!(
                code.bytes()
                    .all(|byte| { byte.is_ascii_lowercase() || byte == b'_' })
            );
        }
    }

    // ------------------------------------------------------------
    // Experiment validation
    // ------------------------------------------------------------

    #[test]
    fn every_canonical_experiment_is_accepted() {
        for experiment in ExperimentId::iter() {
            assert_eq!(
                validate_experiment_id(experiment.id()).unwrap(),
                experiment,
            );
        }
    }

    #[test]
    fn invalid_experiment_identifiers_are_rejected() {
        for id in ["", "E00", "E11", "E1", "e01", " E01", "E01 "] {
            let error = validate_experiment_id(id).unwrap_err();

            assert_eq!(error.code(), INVALID_EXPERIMENT_CODE);
            assert!(error.is_configuration_error());
        }
    }

    #[test]
    fn route_validation_matches_compile_time_configuration() {
        for representation in RepresentationKind::iter() {
            let result = validate_route(representation);

            assert_eq!(result.is_ok(), representation.is_enabled(),);
        }
    }

    #[test]
    fn experiment_route_validation_matches_schema() {
        for experiment in ExperimentId::iter() {
            assert_eq!(
                validate_experiment_route(experiment).is_ok(),
                experiment.is_representation_enabled(),
            );
        }
    }

    #[test]
    fn all_representation_identity_pairs_are_validated() {
        for expected in RepresentationKind::iter() {
            for actual in RepresentationKind::iter() {
                assert_eq!(
                    validate_representation_kind(expected, actual,).is_ok(),
                    expected == actual,
                );
            }
        }
    }

    #[test]
    fn representation_mismatch_preserves_expected_kind() {
        let error = validate_representation_kind(
            RepresentationKind::Hybrid,
            RepresentationKind::Lexical,
        )
        .unwrap_err();

        assert_eq!(error.representation(), Some(RepresentationKind::Hybrid),);

        assert_eq!(error.code(), REPRESENTATION_MISMATCH_CODE,);
    }

    // ------------------------------------------------------------
    // Numerical dimensions
    // ------------------------------------------------------------

    #[test]
    fn canonical_lexical_dimension_is_accepted() {
        assert!(
            validate_feature_count(RepresentationKind::Lexical, 11,).is_ok()
        );
    }

    #[test]
    fn canonical_structural_dimension_is_accepted() {
        assert!(
            validate_feature_count(RepresentationKind::Structural, 11,).is_ok()
        );
    }

    #[test]
    fn canonical_hybrid_dimension_is_accepted() {
        assert!(
            validate_feature_count(RepresentationKind::Hybrid, 22,).is_ok()
        );
    }

    #[test]
    fn invalid_hybrid_dimension_preserves_counts() {
        let error =
            validate_feature_count(RepresentationKind::Hybrid, 11).unwrap_err();

        assert_eq!(error.feature_counts(), Some((22, 11)),);

        assert!(error.is_numerical_error());
    }

    #[test]
    fn numerical_dimensions_are_exhaustively_checked() {
        for representation in RepresentationKind::iter() {
            for count in 0..=64 {
                let expected = representation.feature_count() == Some(count);

                assert_eq!(
                    validate_feature_count(representation, count,).is_ok(),
                    expected,
                );
            }
        }
    }

    #[test]
    fn maximum_unsigned_dimension_is_rejected() {
        for representation in RepresentationKind::iter() {
            assert!(
                validate_feature_count(representation, usize::MAX,).is_err()
            );
        }
    }

    #[test]
    fn sequence_pair_rejects_handcrafted_dimensions() {
        assert!(
            validate_feature_count(RepresentationKind::SequencePair, 0,)
                .is_err()
        );
    }

    // ------------------------------------------------------------
    // Numerical value validation
    // ------------------------------------------------------------

    #[test]
    fn every_feature_accepts_valid_domain_values() {
        for feature in CanonicalFeature::iter() {
            for value in [0.0, -0.0, 0.25, 0.5, 0.75, 1.0] {
                assert!(validate_feature_value(feature, value,).is_ok());
            }
        }
    }

    #[test]
    fn every_feature_rejects_nonfinite_values() {
        for feature in CanonicalFeature::iter() {
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let error = validate_feature_value(feature, value).unwrap_err();

                assert_eq!(error.feature(), Some(feature),);

                assert!(error.is_numerical_error());
            }
        }
    }

    #[test]
    fn every_feature_rejects_out_of_domain_values() {
        for feature in CanonicalFeature::iter() {
            for value in [-1.0, -0.1, 1.1, 2.0] {
                assert!(validate_feature_value(feature, value,).is_err());
            }
        }
    }

    #[test]
    fn parity_tolerance_does_not_expand_the_domain() {
        let feature = CanonicalFeature::TokenCosine;

        assert!(validate_feature_value(feature, -1e-13,).is_err());

        assert!(validate_feature_value(feature, 1.0 + 1e-13,).is_err());
    }

    #[test]
    fn invalid_feature_values_preserve_numeric_bits() {
        let error =
            validate_feature_value(CanonicalFeature::TokenCosine, f64::NAN)
                .unwrap_err();

        assert_eq!(
            error.feature_value().map(f64::to_bits),
            Some(f64::NAN.to_bits()),
        );
    }

    #[test]
    fn all_feature_membership_relations_are_validated() {
        for feature in CanonicalFeature::iter() {
            for representation in RepresentationKind::iter() {
                assert_eq!(
                    validate_feature_membership(representation, feature,).ok(),
                    feature.index_in(representation),
                );
            }
        }
    }

    #[test]
    fn structural_feature_membership_uses_local_indices() {
        assert_eq!(
            validate_feature_membership(
                RepresentationKind::Structural,
                CanonicalFeature::AstNodeCosine,
            )
            .unwrap(),
            0,
        );
    }

    #[test]
    fn hybrid_feature_membership_uses_global_indices() {
        assert_eq!(
            validate_feature_membership(
                RepresentationKind::Hybrid,
                CanonicalFeature::AstNodeCosine,
            )
            .unwrap(),
            11,
        );
    }

    #[test]
    fn absent_feature_error_preserves_identity() {
        let error = validate_feature_membership(
            RepresentationKind::Lexical,
            CanonicalFeature::AstNodeCosine,
        )
        .unwrap_err();

        assert_eq!(error.feature(), Some(CanonicalFeature::AstNodeCosine),);

        assert_eq!(error.representation(), Some(RepresentationKind::Lexical),);
    }

    // ------------------------------------------------------------
    // Complete numerical representation validation
    // ------------------------------------------------------------

    #[test]
    fn valid_lexical_features_are_accepted() {
        assert!(
            validate_feature_values(RepresentationKind::Lexical, &[0.5; 11],)
                .is_ok()
        );
    }

    #[test]
    fn valid_structural_features_are_accepted() {
        assert!(
            validate_feature_values(
                RepresentationKind::Structural,
                &[0.5; 11],
            ).is_ok()
        );
    }

    #[test]
    fn valid_hybrid_features_are_accepted() {
        assert!(
            validate_feature_values(RepresentationKind::Hybrid, &[0.5; 22],)
                .is_ok()
        );
    }

    #[test]
    fn dimensions_are_validated_before_values() {
        let error =
            validate_feature_values(RepresentationKind::Hybrid, &[f64::NAN])
                .unwrap_err();

        assert_eq!(error.code(), INVALID_FEATURE_COUNT_CODE,);
    }

    #[test]
    fn invalid_lexical_values_report_global_feature_identity() {
        let mut values = [0.0; 11];

        values[10] = f64::INFINITY;

        let error =
            validate_feature_values(RepresentationKind::Lexical, &values)
                .unwrap_err();

        assert_eq!(error.feature(), Some(CanonicalFeature::LineDifference),);
    }

    #[test]
    fn invalid_structural_values_report_global_feature_identity() {
        let mut values = [0.0; 11];

        values[0] = f64::NAN;

        let error =
            validate_feature_values(RepresentationKind::Structural, &values)
                .unwrap_err();

        assert_eq!(error.feature(), Some(CanonicalFeature::AstNodeCosine),);
    }

    #[test]
    fn every_hybrid_column_is_validated() {
        for feature in CanonicalFeature::iter() {
            let mut values = [0.5; 22];

            values[feature.index()] = -1.0;

            let error =
                validate_feature_values(RepresentationKind::Hybrid, &values)
                    .unwrap_err();

            assert_eq!(error.feature(), Some(feature));
        }
    }

    #[test]
    fn first_invalid_feature_is_reported() {
        let mut values = [0.5; 22];

        values[4] = -1.0;
        values[20] = f64::NAN;

        let error =
            validate_feature_values(RepresentationKind::Hybrid, &values)
                .unwrap_err();

        assert_eq!(error.feature(), Some(CanonicalFeature::BigramJaccard),);
    }

    #[test]
    fn sequence_representation_rejects_numerical_vectors() {
        assert!(
            validate_feature_values(RepresentationKind::SequencePair, &[],)
                .is_err()
        );
    }

    // ------------------------------------------------------------
    // Vocabulary validation
    // ------------------------------------------------------------

    #[test]
    fn empty_vocabulary_is_accepted() {
        assert!(validate_vocabulary_capacity(0).is_ok());
    }

    #[test]
    fn maximum_vocabulary_capacity_is_accepted() {
        assert!(validate_vocabulary_capacity(MAX_LEARNED_TOKENS,).is_ok());
    }

    #[test]
    fn excessive_vocabulary_capacity_is_rejected() {
        let error = validate_vocabulary_capacity(127).unwrap_err();

        assert_eq!(error.code(), VOCABULARY_CAPACITY_CODE,);

        assert!(error.is_vocabulary_error());
    }

    #[test]
    fn vocabulary_capacity_validation_is_exhaustive() {
        for count in 0..=256 {
            assert_eq!(
                validate_vocabulary_capacity(count).is_ok(),
                count <= MAX_LEARNED_TOKENS,
            );
        }
    }

    #[test]
    fn maximum_unsigned_vocabulary_capacity_is_rejected() {
        assert!(validate_vocabulary_capacity(usize::MAX).is_err());
    }

    #[test]
    fn nonempty_token_bytes_are_accepted() {
        assert!(validate_vocabulary_token(0, b"IDENT").is_ok());

        assert!(validate_vocabulary_token(1, "π".as_bytes(),).is_ok());
    }

    #[test]
    fn empty_token_bytes_are_rejected() {
        let error = validate_vocabulary_token(7, b"").unwrap_err();

        assert!(matches!(
            error,
            RepresentationError::EmptyVocabularyToken { index: 7 },
        ));
    }

    #[test]
    fn vocabulary_token_validation_does_not_claim_utf8_validation() {
        assert!(validate_vocabulary_token(0, &[0xFF]).is_ok());
    }

    #[test]
    fn learned_identifier_range_is_exhaustively_validated() {
        for id in u8::MIN..=u8::MAX {
            assert_eq!(
                validate_learned_token_id(id).is_ok(),
                (2..=127).contains(&id),
            );
        }
    }

    #[test]
    fn padding_cannot_be_assigned_as_a_learned_identifier() {
        let error = validate_learned_token_id(0).unwrap_err();

        assert_eq!(error.token_id(), Some(0));
        assert!(error.is_vocabulary_error());
    }

    #[test]
    fn unknown_cannot_be_assigned_as_a_learned_identifier() {
        assert!(validate_learned_token_id(1).is_err());
    }

    #[test]
    fn duplicate_token_diagnostic_preserves_indices() {
        let error = RepresentationError::DuplicateVocabularyToken {
            first_index: 2,
            duplicate_index: 7,
        };

        assert_eq!(error.code(), DUPLICATE_VOCABULARY_TOKEN_CODE,);

        assert!(error.to_string().contains("2"));
        assert!(error.to_string().contains("7"));
    }

    #[test]
    fn duplicate_identifier_preserves_token_id() {
        let error = RepresentationError::DuplicateVocabularyId { id: 42 };

        assert_eq!(error.token_id(), Some(42));
        assert!(error.is_vocabulary_error());
    }

    #[test]
    fn unassigned_identifier_has_distinct_error_code() {
        let error = RepresentationError::UnassignedVocabularyId { id: 42 };

        assert_eq!(error.code(), UNASSIGNED_VOCABULARY_ID_CODE,);

        assert_eq!(error.token_id(), Some(42));
    }

    #[test]
    fn vocabulary_order_error_preserves_actual_identifier() {
        let error = RepresentationError::InvalidVocabularyOrder {
            index: 1,
            expected: 3,
            actual: 4,
        };

        assert_eq!(error.token_id(), Some(4));

        assert_eq!(error.code(), INVALID_VOCABULARY_ORDER_CODE,);
    }

    #[test]
    fn missing_vocabulary_has_canonical_classification() {
        let error = RepresentationError::MissingVocabulary;

        assert!(error.is_vocabulary_error());

        assert_eq!(error.code(), MISSING_VOCABULARY_CODE,);
    }

    // ------------------------------------------------------------
    // Encoded sequence validation
    // ------------------------------------------------------------

    #[test]
    fn canonical_encoded_length_is_accepted() {
        assert!(validate_sequence_length(SEQUENCE_LENGTH).is_ok());
    }

    #[test]
    fn encoded_sequence_length_is_exhaustively_validated() {
        for length in 0..=2048 {
            assert_eq!(
                validate_sequence_length(length).is_ok(),
                length == SEQUENCE_LENGTH,
            );
        }
    }

    #[test]
    fn maximum_unsigned_sequence_length_is_rejected() {
        assert!(validate_sequence_length(usize::MAX).is_err());
    }

    #[test]
    fn all_token_identifiers_are_validated() {
        for id in u8::MIN..=u8::MAX {
            assert_eq!(validate_token_id(0, id).is_ok(), id <= 127,);
        }
    }

    #[test]
    fn invalid_token_identifier_preserves_position() {
        let error = validate_token_id(127, 255).unwrap_err();

        assert_eq!(error.position(), Some(127));
        assert_eq!(error.token_id(), Some(255));
        assert!(error.is_sequence_error());
    }

    #[test]
    fn unexpected_padding_preserves_position() {
        let error = RepresentationError::UnexpectedPadding { position: 12 };

        assert_eq!(error.position(), Some(12));
        assert!(error.is_sequence_error());

        assert_eq!(error.code(), UNEXPECTED_PADDING_CODE,);
    }

    #[test]
    fn missing_padding_preserves_position_and_identifier() {
        let error = RepresentationError::MissingPadding {
            position: 512,
            id: 42,
        };

        assert_eq!(error.position(), Some(512));
        assert_eq!(error.token_id(), Some(42));
        assert!(error.is_sequence_error());
    }

    #[test]
    fn equal_sequence_metadata_values_are_accepted() {
        assert!(
            validate_sequence_metadata_value(
                SequenceField::RetainedTokenCount,
                512,
                512,
            )
            .is_ok()
        );
    }

    #[test]
    fn inconsistent_sequence_metadata_is_rejected() {
        let error = validate_sequence_metadata_value(
            SequenceField::PaddingCount,
            512,
            511,
        )
        .unwrap_err();

        assert_eq!(error.sequence_field(), Some(SequenceField::PaddingCount),);

        assert!(error.is_sequence_error());
    }

    #[test]
    fn retained_cardinality_matches_truncation_policy() {
        for original in 0..=2048 {
            assert!(
                validate_retained_count(
                    original,
                    original.min(SEQUENCE_LENGTH),
                )
                .is_ok()
            );
        }
    }

    #[test]
    fn invalid_retained_count_is_rejected() {
        assert!(validate_retained_count(1025, 1023).is_err());
        assert!(validate_retained_count(10, 11).is_err());
        assert!(validate_retained_count(0, 1).is_err());
    }

    #[test]
    fn truncation_status_is_exhaustively_validated() {
        for original in 0..=2048 {
            for truncated in [false, true] {
                assert_eq!(
                    validate_truncation_status(original, truncated,).is_ok(),
                    truncated == (original > SEQUENCE_LENGTH),
                );
            }
        }
    }

    #[test]
    fn maximum_unsigned_original_count_is_supported() {
        assert!(validate_retained_count(usize::MAX, SEQUENCE_LENGTH,).is_ok());

        assert!(validate_truncation_status(usize::MAX, true,).is_ok());
    }

    #[test]
    fn canonical_window_counts_are_accepted() {
        let fixtures = [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 1),
            (512, 510),
            (1024, 1022),
            (1025, 1020),
            (2048, 1020),
        ];

        for (original, windows) in fixtures {
            assert!(validate_window_count(original, windows,).is_ok());
        }
    }

    #[test]
    fn seam_inconsistent_window_count_is_rejected() {
        let error = validate_window_count(1025, 1022).unwrap_err();

        assert_eq!(
            error.sequence_field(),
            Some(SequenceField::ValidWindowCount),
        );
    }

    // ------------------------------------------------------------
    // Convolution mask validation
    // ------------------------------------------------------------

    #[test]
    fn canonical_mask_length_is_accepted() {
        assert!(validate_mask_length(CNN_WINDOW_COUNT).is_ok());
    }

    #[test]
    fn invalid_mask_lengths_are_rejected() {
        for length in [0, 1, 1021, 1023, usize::MAX] {
            assert!(validate_mask_length(length).is_err());
        }
    }

    #[test]
    fn convolution_window_indices_are_exhaustively_validated() {
        for index in 0..=2048 {
            assert_eq!(
                validate_window_index(index).is_ok(),
                index < CNN_WINDOW_COUNT,
            );
        }
    }

    #[test]
    fn invalid_window_index_preserves_index() {
        let error = validate_window_index(1022).unwrap_err();

        assert_eq!(error.position(), Some(1022));
        assert!(error.is_mask_error());
    }

    #[test]
    fn maximum_unsigned_window_index_is_rejected() {
        assert!(validate_window_index(usize::MAX).is_err());
    }

    #[test]
    fn all_boolean_mask_combinations_are_validated() {
        for expected in [false, true] {
            for actual in [false, true] {
                assert_eq!(
                    validate_mask_value(0, expected, actual,).is_ok(),
                    expected == actual,
                );
            }
        }
    }

    #[test]
    fn invalid_mask_index_precedes_value_validation() {
        let error =
            validate_mask_value(CNN_WINDOW_COUNT, false, true).unwrap_err();

        assert_eq!(error.code(), INVALID_WINDOW_INDEX_CODE,);
    }

    #[test]
    fn invalid_mask_value_preserves_window_position() {
        let error = validate_mask_value(510, false, true).unwrap_err();

        assert_eq!(error.position(), Some(510));

        assert_eq!(error.code(), INVALID_MASK_VALUE_CODE,);
    }

    // ------------------------------------------------------------
    // Artifact compatibility and integrity
    // ------------------------------------------------------------

    #[test]
    fn equal_specification_identifiers_are_accepted() {
        assert!(
            validate_specification(
                SpecificationKind::Representation,
                "schema-1",
                "schema-1",
            )
            .is_ok()
        );
    }

    #[test]
    fn incompatible_specification_is_rejected() {
        let error = validate_specification(
            SpecificationKind::Lexical,
            "lexical-1",
            "lexical-2",
        )
        .unwrap_err();

        assert!(error.is_artifact_error());

        assert_eq!(error.code(), SPECIFICATION_MISMATCH_CODE,);
    }

    #[test]
    fn specification_validation_is_case_sensitive() {
        assert!(
            validate_specification(
                SpecificationKind::Vocabulary,
                "schema-1",
                "SCHEMA-1",
            )
            .is_err()
        );
    }

    #[test]
    fn specification_validation_does_not_trim_values() {
        assert!(
            validate_specification(
                SpecificationKind::Vocabulary,
                "schema-1",
                "schema-1 ",
            )
            .is_err()
        );
    }

    #[test]
    fn matching_integrity_bytes_are_accepted() {
        assert!(
            validate_integrity(ArtifactKind::Vocabulary, &[42; 32], &[42; 32],)
                .is_ok()
        );
    }

    #[test]
    fn mismatched_integrity_bytes_are_rejected() {
        let error =
            validate_integrity(ArtifactKind::Vocabulary, &[42; 32], &[43; 32])
                .unwrap_err();

        assert_eq!(error.code(), INTEGRITY_MISMATCH_CODE,);
    }

    #[test]
    fn different_integrity_lengths_are_rejected() {
        assert!(
            validate_integrity(ArtifactKind::Vocabulary, &[42; 32], &[42; 31],)
                .is_err()
        );
    }

    #[test]
    fn empty_integrity_comparisons_are_rejected() {
        assert!(
            validate_integrity(ArtifactKind::Vocabulary, &[], &[],).is_err()
        );
    }

    #[test]
    fn malformed_artifact_has_distinct_error_code() {
        let error = RepresentationError::InvalidArtifact {
            artifact: ArtifactKind::Sequence,
        };

        assert_eq!(error.code(), INVALID_ARTIFACT_CODE);
        assert!(error.is_artifact_error());
    }

    // ------------------------------------------------------------
    // Recoverable resource failures
    // ------------------------------------------------------------

    #[test]
    fn allocation_error_conversion_preserves_failure() {
        let mut buffer = Vec::<u8>::new();

        let allocation_error = buffer.try_reserve(usize::MAX).unwrap_err();

        let error = RepresentationError::from(allocation_error);

        assert_eq!(error.code(), ALLOCATION_FAILED_CODE);
        assert!(error.is_resource_error());
        assert!(error.allocation_error().is_some());
        assert!(error.source().is_some());
    }

    #[test]
    fn allocation_failure_has_resource_category() {
        let mut buffer = Vec::<u8>::new();

        let error = RepresentationError::from(
            buffer.try_reserve(usize::MAX).unwrap_err(),
        );

        assert_eq!(error.category(), ErrorCategory::Resource,);
    }

    // ------------------------------------------------------------
    // Artifact I/O failures
    // ------------------------------------------------------------

    #[test]
    fn io_conversion_preserves_original_error_kind() {
        let original = std::io::Error::from(std::io::ErrorKind::NotFound);

        let error = RepresentationError::from(original);

        assert!(error.is_io_error());

        assert_eq!(
            error.io_error().map(std::io::Error::kind),
            Some(std::io::ErrorKind::NotFound),
        );

        assert!(error.source().is_some());
    }

    #[test]
    fn io_diagnostics_do_not_expose_arbitrary_messages() {
        let original = std::io::Error::other("private_source_path_example");

        let error = RepresentationError::from(original);

        assert!(!error.to_string().contains("private_source_path_example",));

        assert!(!format!("{error:?}").contains("private_source_path_example",));
    }

    // ------------------------------------------------------------
    // Optional lexer integration
    // ------------------------------------------------------------

    #[cfg(feature = "sequence")]
    #[test]
    fn lexer_errors_convert_automatically() {
        let original =
            aivora_lexer::validate_source_bytes(&[0xFF]).unwrap_err();

        let error = RepresentationError::from(original);

        assert_eq!(error.code(), LEXER_ERROR_CODE);
        assert!(error.is_extraction_error());
        assert!(error.is_input_error());
        assert!(error.lexer_error().is_some());
        assert!(error.source().is_some());
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn upstream_lexer_error_identifier_is_preserved() {
        let original =
            aivora_lexer::validate_source_bytes(&[0xFF]).unwrap_err();

        let error = RepresentationError::from(original);

        assert_eq!(
            error.lexer_error().map(aivora_lexer::LexerError::code,),
            Some("invalid_utf8"),
        );
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn upstream_lexer_resource_failure_is_preserved() {
        let mut buffer = Vec::<u8>::new();

        let allocation_error = buffer.try_reserve(usize::MAX).unwrap_err();

        let original = aivora_lexer::LexerError::from(allocation_error);

        let error = RepresentationError::from(original);

        assert!(error.is_resource_error());
        assert!(error.is_extraction_error());
        assert!(!error.is_input_error());
    }

    // ------------------------------------------------------------
    // Optional lexical feature extraction integration
    // ------------------------------------------------------------

    #[cfg(feature = "lexical")]
    #[test]
    fn lexical_errors_convert_automatically() {
        let original =
            aivora_lexical::extract_features_bytes(&[0xFF], b"x").unwrap_err();

        let error = RepresentationError::from(original);

        assert_eq!(error.code(), LEXICAL_ERROR_CODE);
        assert!(error.is_extraction_error());
        assert!(error.is_input_error());
        assert!(error.lexical_error().is_some());
        assert!(error.source().is_some());
    }

    #[cfg(feature = "lexical")]
    #[test]
    fn upstream_lexical_resource_failure_is_preserved() {
        let mut buffer = Vec::<u8>::new();

        let allocation_error = buffer.try_reserve(usize::MAX).unwrap_err();

        let original = aivora_lexical::LexicalError::from(allocation_error);

        let error = RepresentationError::from(original);

        assert!(error.is_resource_error());
        assert!(error.is_extraction_error());
    }

    // ------------------------------------------------------------
    // Optional structural error integration
    // ------------------------------------------------------------

    #[cfg(feature = "structural")]
    #[test]
    fn structural_error_boundary_preserves_original_source() {
        let original = std::io::Error::other("structural test fixture");

        let error = RepresentationError::structural(original);

        assert_eq!(error.code(), STRUCTURAL_ERROR_CODE,);

        assert!(error.is_extraction_error());
        assert!(error.structural_error().is_some());

        let source = error.source().unwrap();

        assert!(source.downcast_ref::<std::io::Error>().is_some());
    }

    #[cfg(feature = "structural")]
    #[test]
    fn structural_error_diagnostics_do_not_expose_source_text() {
        let original =
            std::io::Error::other("private_structural_source_example");

        let error = RepresentationError::structural(original);

        assert!(
            !error
                .to_string()
                .contains("private_structural_source_example",)
        );

        assert!(
            !format!("{error:?}")
                .contains("private_structural_source_example",)
        );
    }

    // ------------------------------------------------------------
    // Operational classification
    // ------------------------------------------------------------

    #[test]
    fn local_errors_have_no_upstream_error_source() {
        let errors = [
            RepresentationError::InvalidExperiment,
            RepresentationError::MissingVocabulary,
            RepresentationError::InvalidSequenceLength { actual: 1 },
            RepresentationError::InvalidWindowIndex { index: 1022 },
        ];

        for error in errors {
            assert!(error.source().is_none());
        }
    }

    #[test]
    fn unrelated_error_metadata_is_absent() {
        let error = RepresentationError::InvalidExperiment;

        assert_eq!(error.feature(), None);
        assert_eq!(error.feature_value(), None);
        assert_eq!(error.feature_counts(), None);
        assert_eq!(error.representation(), None);
        assert_eq!(error.sequence_field(), None);
        assert_eq!(error.position(), None);
        assert_eq!(error.token_id(), None);

        assert!(error.allocation_error().is_none());
        assert!(error.io_error().is_none());
    }

    #[test]
    fn disabled_route_is_distinct_from_invalid_experiment() {
        let error = RepresentationError::DisabledRoute {
            representation: RepresentationKind::Hybrid,
        };

        assert!(error.is_disabled_route());
        assert!(error.is_configuration_error());

        assert_ne!(error.code(), INVALID_EXPERIMENT_CODE,);
    }

    #[test]
    fn numerical_failures_are_not_extraction_failures() {
        let error = RepresentationError::InvalidFeatureValue {
            feature: CanonicalFeature::TokenCosine,
            value: -1.0,
        };

        assert!(error.is_numerical_error());
        assert!(!error.is_extraction_error());
        assert!(!error.is_resource_error());
        assert!(!error.is_input_error());
    }

    #[test]
    fn artifact_failures_are_not_io_failures() {
        let error = RepresentationError::IntegrityMismatch {
            artifact: ArtifactKind::Vocabulary,
        };

        assert!(error.is_artifact_error());
        assert!(!error.is_io_error());
    }

    // ------------------------------------------------------------
    // Diagnostic behavior
    // ------------------------------------------------------------

    #[test]
    fn numerical_diagnostic_reports_canonical_feature_identity() {
        let error = RepresentationError::InvalidFeatureValue {
            feature: CanonicalFeature::AstNodeCosine,
            value: -1.0,
        };

        let message = error.to_string();

        assert!(message.contains("F12"));
        assert!(message.contains("ast_node_cosine"));
    }

    #[test]
    fn debug_diagnostic_reports_stable_error_metadata() {
        let error = RepresentationError::MissingVocabulary;

        let diagnostic = format!("{error:?}");

        assert!(diagnostic.contains("RepresentationError"));
        assert!(diagnostic.contains("missing_vocabulary"));
        assert!(diagnostic.contains("Vocabulary"));
    }

    #[test]
    fn alternate_debug_preserves_error_identity() {
        let error = RepresentationError::InvalidExperiment;

        assert!(format!("{error:#?}").contains(INVALID_EXPERIMENT_CODE,));
    }

    #[test]
    fn arbitrary_specification_contents_are_not_retained() {
        let error = validate_specification(
            SpecificationKind::Representation,
            "expected-schema",
            "private_untrusted_specification",
        )
        .unwrap_err();

        assert!(
            !error
                .to_string()
                .contains("private_untrusted_specification",)
        );
    }

    // ------------------------------------------------------------
    // Standard type properties
    // ------------------------------------------------------------

    #[test]
    fn error_type_implements_standard_error() {
        fn assert_error<T: Error>() {}

        assert_error::<RepresentationError>();
    }

    #[test]
    fn error_type_is_send_and_sync() {
        fn assert_traits<T: Send + Sync>() {}

        assert_traits::<RepresentationError>();
    }

    #[test]
    fn error_metadata_types_are_copyable() {
        fn assert_traits<T: Copy + Eq + Send + Sync>() {}

        assert_traits::<ErrorCategory>();
        assert_traits::<SequenceField>();
        assert_traits::<SpecificationKind>();
        assert_traits::<ArtifactKind>();
    }

    #[test]
    fn result_alias_supports_question_mark_propagation() {
        fn operation() -> RepresentationResult<()> {
            validate_sequence_length(1)?;

            Ok(())
        }

        let error = operation().unwrap_err();

        assert_eq!(error.code(), INVALID_SEQUENCE_LENGTH_CODE,);
    }
}
