//! Unified operational error contract for Aivora Engine.
//!
//! This module provides typed errors across configuration, source
//! validation, model initialization, representation construction,
//! and native predictive execution.
//!
//! Upstream errors retain their original types through the
//! standard error-source mechanism.
//!
//! Stable diagnostic identifiers allow application interfaces
//! and scientific tools to classify failures independently of
//! human-readable formatting.
//!
//! # Diagnostic Privacy
//!
//! Engine diagnostics do not include submitted source contents,
//! arbitrary filesystem error messages, or learned parameters.
//!
//! Callers explicitly inspecting upstream error sources must
//! apply their own diagnostic disclosure policies.
//!
//! # Failure Semantics
//!
//! Operational failures are never interpreted as successful
//! negative predictions.

use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;
use std::io;

use aivora_inference::{ExperimentId, InferenceError};
use aivora_lexer::LexerError;
use aivora_representation::RepresentationError;

#[cfg(feature = "sequence")]
use aivora_representation::vocabulary::VocabularyError;

use crate::config::ConfigError;

// ================================================================
// Engine Result
// ================================================================

/// Result of a native engine operation.
pub type EngineResult<T> = Result<T, EngineError>;

// ================================================================
// Source Identity
// ================================================================

/// Identifies one fragment within a source-code pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SourceSide {
    /// First source fragment.
    First,

    /// Second source fragment.
    Second,
}

impl SourceSide {
    /// Returns the stable textual identity of the source fragment.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Second => "second",
        }
    }

    /// Returns the zero-based position within the source pair.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::First => 0,
            Self::Second => 1,
        }
    }

    /// Returns the opposite source fragment.
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::First => Self::Second,
            Self::Second => Self::First,
        }
    }
}

impl fmt::Display for SourceSide {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

// ================================================================
// Stable Error Categories
// ================================================================

/// Broad operational category of an engine failure.
///
/// Categories are intended for application-level error handling.
/// More detailed classification is available through diagnostic
/// identifiers and upstream error sources.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum EngineErrorCategory {
    /// Invalid initialization configuration.
    Configuration,

    /// Invalid source-code input.
    Input,

    /// Model artifact loading or compatibility failure.
    Artifact,

    /// Vocabulary loading or compatibility failure.
    Vocabulary,

    /// Canonical representation construction failure.
    Representation,

    /// Native predictive execution failure.
    Inference,

    /// Recoverable resource-management failure.
    Resource,
}

impl EngineErrorCategory {
    /// Returns the stable textual category identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Configuration => "configuration",
            Self::Input => "input",
            Self::Artifact => "artifact",
            Self::Vocabulary => "vocabulary",
            Self::Representation => "representation",
            Self::Inference => "inference",
            Self::Resource => "resource",
        }
    }
}

impl fmt::Display for EngineErrorCategory {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

// ================================================================
// Unified Engine Error
// ================================================================

/// Typed failure produced by a native engine operation.
///
/// Engine errors preserve relevant operational context without
/// retaining original source-code buffers.
///
/// Upstream failures remain accessible through [`Error::source`].
///
/// The enumeration is non-exhaustive to allow future extension
/// without requiring consumers to handle every internal variant.
#[non_exhaustive]
pub enum EngineError {
    /// Invalid engine configuration.
    Configuration(ConfigError),

    /// Source validation failed for one fragment of the pair.
    SourceValidation {
        /// Fragment responsible for the validation failure.
        side: SourceSide,

        /// Original canonical source-validation error.
        source: LexerError,
    },

    /// Model artifact loading or validation failed.
    Artifact(InferenceError),

    /// Loaded model identity differs from the configured identity.
    ExperimentMismatch {
        /// Expected experiment specified by the configuration.
        expected: ExperimentId,

        /// Actual experiment encoded by the loaded artifact.
        actual: ExperimentId,
    },

    /// Required vocabulary was not available during initialization.
    MissingVocabulary,

    /// Vocabulary was provided to an incompatible native model.
    UnexpectedVocabulary,

    /// An operation on the vocabulary artifact failed.
    VocabularyIo(io::Error),

    /// Serialized vocabulary exceeds the configured size limit.
    VocabularyTooLarge {
        /// Maximum permitted serialized vocabulary size.
        maximum_bytes: usize,
    },

    /// Vocabulary decoding or internal validation failed.
    #[cfg(feature = "sequence")]
    Vocabulary(VocabularyError),

    /// Vocabulary identity differs from the model requirement.
    VocabularyMismatch,

    /// Canonical representation construction failed.
    Representation(RepresentationError),

    /// Native predictive execution failed.
    Inference(InferenceError),

    /// A fallible collection reservation operation failed.
    Allocation(TryReserveError),
}

// ================================================================
// Error Metadata
// ================================================================

impl EngineError {
    /// Returns the stable engine-level diagnostic identifier.
    ///
    /// Diagnostic identifiers are independent of human-readable
    /// error messages and may be included in benchmark records.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Configuration(_) => "ENGINE_CONFIGURATION",

            Self::SourceValidation { .. } => "ENGINE_SOURCE_VALIDATION",

            Self::Artifact(_) => "ENGINE_ARTIFACT",

            Self::ExperimentMismatch { .. } => "ENGINE_EXPERIMENT_MISMATCH",

            Self::MissingVocabulary => "ENGINE_MISSING_VOCABULARY",

            Self::UnexpectedVocabulary => "ENGINE_UNEXPECTED_VOCABULARY",

            Self::VocabularyIo(_) => "ENGINE_VOCABULARY_IO",

            Self::VocabularyTooLarge { .. } => "ENGINE_VOCABULARY_TOO_LARGE",

            #[cfg(feature = "sequence")]
            Self::Vocabulary(_) => "ENGINE_VOCABULARY",

            Self::VocabularyMismatch => "ENGINE_VOCABULARY_MISMATCH",

            Self::Representation(_) => "ENGINE_REPRESENTATION",

            Self::Inference(_) => "ENGINE_INFERENCE",

            Self::Allocation(_) => "ENGINE_ALLOCATION",
        }
    }

    /// Returns the operational category of the failure.
    ///
    /// The category identifies the boundary at which the error
    /// was observed. It does not replace upstream classification.
    #[must_use]
    pub const fn category(&self) -> EngineErrorCategory {
        match self {
            Self::Configuration(_) => EngineErrorCategory::Configuration,

            Self::SourceValidation { .. } => EngineErrorCategory::Input,

            Self::Artifact(_) | Self::ExperimentMismatch { .. } => {
                EngineErrorCategory::Artifact
            }

            Self::MissingVocabulary
            | Self::UnexpectedVocabulary
            | Self::VocabularyIo(_)
            | Self::VocabularyTooLarge { .. }
            | Self::VocabularyMismatch => EngineErrorCategory::Vocabulary,

            #[cfg(feature = "sequence")]
            Self::Vocabulary(_) => EngineErrorCategory::Vocabulary,

            Self::Representation(_) => EngineErrorCategory::Representation,

            Self::Inference(_) => EngineErrorCategory::Inference,

            Self::Allocation(_) => EngineErrorCategory::Resource,
        }
    }

    /// Returns an upstream diagnostic identifier when available.
    ///
    /// Only upstream types with an established diagnostic-code
    /// interface participate in this operation.
    #[must_use]
    pub fn upstream_code(&self) -> Option<&'static str> {
        match self {
            Self::Configuration(error) => Some(error.code()),

            Self::SourceValidation { source, .. } => Some(source.code()),

            Self::Artifact(error) | Self::Inference(error) => {
                Some(error.code())
            }

            Self::Representation(error) => Some(error.code()),

            _ => None,
        }
    }

    /// Returns the source fragment associated with an input error.
    #[must_use]
    pub const fn source_side(&self) -> Option<SourceSide> {
        match self {
            Self::SourceValidation { side, .. } => Some(*side),
            _ => None,
        }
    }

    /// Returns the expected experiment for an identity mismatch.
    #[must_use]
    pub const fn expected_experiment(&self) -> Option<ExperimentId> {
        match self {
            Self::ExperimentMismatch { expected, .. } => Some(*expected),

            _ => None,
        }
    }

    /// Returns the actual experiment for an identity mismatch.
    #[must_use]
    pub const fn actual_experiment(&self) -> Option<ExperimentId> {
        match self {
            Self::ExperimentMismatch { actual, .. } => Some(*actual),
            _ => None,
        }
    }
}

// ================================================================
// Safe Diagnostic Formatting
// ================================================================

impl fmt::Display for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: ", self.code())?;

        match self {
            Self::Configuration(error) => {
                write!(formatter, "configuration rejected ({})", error.code())
            }

            Self::SourceValidation { side, source } => {
                write!(formatter, "{side} source rejected ({})", source.code())
            }

            Self::Artifact(error) => {
                write!(formatter, "model artifact rejected ({})", error.code())
            }

            Self::ExperimentMismatch { expected, actual } => {
                write!(
                    formatter,
                    "expected experiment {expected:?}, \
                     received {actual:?}"
                )
            }

            Self::MissingVocabulary => {
                formatter.write_str("required vocabulary is missing")
            }

            Self::UnexpectedVocabulary => {
                formatter.write_str("model does not accept a vocabulary")
            }

            Self::VocabularyIo(error) => {
                write!(formatter, "vocabulary I/O failure ({:?})", error.kind())
            }

            Self::VocabularyTooLarge { maximum_bytes } => {
                write!(formatter, "vocabulary exceeds {maximum_bytes} bytes")
            }

            #[cfg(feature = "sequence")]
            Self::Vocabulary(_) => {
                formatter.write_str("vocabulary validation failed")
            }

            Self::VocabularyMismatch => formatter
                .write_str("vocabulary identity does not match the model"),

            Self::Representation(error) => {
                write!(
                    formatter,
                    "representation construction failed ({})",
                    error.code()
                )
            }

            Self::Inference(error) => {
                write!(formatter, "native inference failed ({})", error.code())
            }

            Self::Allocation(_) => {
                formatter.write_str("memory reservation failed")
            }
        }
    }
}

impl fmt::Debug for EngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EngineError")
            .field("code", &self.code())
            .field("category", &self.category())
            .field("diagnostic", &format_args!("{self}"))
            .finish()
    }
}

// ================================================================
// Standard Error Integration
// ================================================================

impl Error for EngineError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Configuration(error) => Some(error),

            Self::SourceValidation { source, .. } => Some(source),

            Self::Artifact(error) | Self::Inference(error) => Some(error),

            Self::VocabularyIo(error) => Some(error),

            #[cfg(feature = "sequence")]
            Self::Vocabulary(error) => Some(error),

            Self::Representation(error) => Some(error),

            Self::Allocation(error) => Some(error),

            _ => None,
        }
    }
}

// ================================================================
// Automatic Error Conversion
// ================================================================

impl From<ConfigError> for EngineError {
    fn from(error: ConfigError) -> Self {
        Self::Configuration(error)
    }
}

impl From<RepresentationError> for EngineError {
    fn from(error: RepresentationError) -> Self {
        Self::Representation(error)
    }
}

impl From<InferenceError> for EngineError {
    fn from(error: InferenceError) -> Self {
        Self::Inference(error)
    }
}

impl From<TryReserveError> for EngineError {
    fn from(error: TryReserveError) -> Self {
        Self::Allocation(error)
    }
}

#[cfg(feature = "sequence")]
impl From<VocabularyError> for EngineError {
    fn from(error: VocabularyError) -> Self {
        Self::Vocabulary(error)
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn source_sides_preserve_identity() {
        assert_eq!(SourceSide::First.index(), 0);
        assert_eq!(SourceSide::Second.index(), 1);

        assert_eq!(SourceSide::First.as_str(), "first");
        assert_eq!(SourceSide::Second.as_str(), "second");
    }

    #[test]
    fn opposite_source_is_reversible() {
        for side in [SourceSide::First, SourceSide::Second] {
            assert_eq!(side.opposite().opposite(), side);
        }
    }

    #[test]
    fn configuration_conversion_preserves_source() {
        let error: EngineError = ConfigError::EmptyArtifactPath.into();

        assert_eq!(error.category(), EngineErrorCategory::Configuration,);

        assert_eq!(error.code(), "ENGINE_CONFIGURATION");

        assert_eq!(
            error.upstream_code(),
            Some("ENGINE_CONFIG_EMPTY_ARTIFACT_PATH"),
        );

        assert!(error.source().unwrap().is::<ConfigError>());
    }

    #[test]
    fn source_validation_preserves_fragment_identity() {
        let source = LexerError::SourceTooLarge {
            actual_bytes: 65_537,
            max_bytes: 65_536,
        };

        let upstream_code = source.code();

        let error = EngineError::SourceValidation {
            side: SourceSide::Second,
            source,
        };

        assert_eq!(error.source_side(), Some(SourceSide::Second),);

        assert_eq!(error.category(), EngineErrorCategory::Input,);

        assert_eq!(error.upstream_code(), Some(upstream_code),);

        assert!(error.source().unwrap().is::<LexerError>());
    }

    #[test]
    fn experiment_mismatch_preserves_both_identities() {
        let error = EngineError::ExperimentMismatch {
            expected: ExperimentId::E01,
            actual: ExperimentId::E04,
        };

        assert_eq!(error.expected_experiment(), Some(ExperimentId::E01),);

        assert_eq!(error.actual_experiment(), Some(ExperimentId::E04),);

        assert_eq!(error.category(), EngineErrorCategory::Artifact,);

        assert!(error.source().is_none());
    }

    #[test]
    fn representation_conversion_preserves_original_type() {
        let original = RepresentationError::InvalidExperiment;

        let expected_code = original.code();

        let error: EngineError = original.into();

        assert_eq!(error.category(), EngineErrorCategory::Representation,);

        assert_eq!(error.upstream_code(), Some(expected_code),);

        assert!(error.source().unwrap().is::<RepresentationError>());
    }

    #[test]
    fn artifact_and_inference_errors_are_distinct() {
        let artifact = EngineError::Artifact(InferenceError::from(
            RepresentationError::InvalidExperiment,
        ));

        let inference = EngineError::Inference(InferenceError::from(
            RepresentationError::InvalidExperiment,
        ));

        assert_ne!(artifact.code(), inference.code());
        assert_ne!(artifact.category(), inference.category());

        assert_eq!(artifact.upstream_code(), inference.upstream_code(),);
    }

    #[test]
    fn vocabulary_errors_preserve_category() {
        let errors = [
            EngineError::MissingVocabulary,
            EngineError::UnexpectedVocabulary,
            EngineError::VocabularyTooLarge {
                maximum_bytes: 4096,
            },
            EngineError::VocabularyMismatch,
        ];

        for error in errors {
            assert_eq!(error.category(), EngineErrorCategory::Vocabulary,);
        }
    }

    #[test]
    fn io_diagnostics_redact_arbitrary_messages() {
        let error = EngineError::VocabularyIo(io::Error::new(
            io::ErrorKind::NotFound,
            "private filesystem location",
        ));

        assert!(!error.to_string().contains("private filesystem"));
        assert!(!format!("{error:?}").contains("private filesystem"));

        let upstream =
            error.source().unwrap().downcast_ref::<io::Error>().unwrap();

        assert_eq!(upstream.kind(), io::ErrorKind::NotFound);
    }

    #[test]
    fn allocation_conversion_preserves_original_error() {
        let mut values = Vec::<u8>::new();

        let error: EngineError =
            values.try_reserve(usize::MAX).unwrap_err().into();

        assert_eq!(error.category(), EngineErrorCategory::Resource,);

        assert!(error.source().unwrap().is::<TryReserveError>());
    }

    #[test]
    fn local_errors_do_not_invent_upstream_sources() {
        let error = EngineError::VocabularyMismatch;

        assert!(error.source().is_none());
        assert!(error.upstream_code().is_none());
        assert!(error.source_side().is_none());
    }

    #[test]
    fn diagnostic_formatting_preserves_stable_code() {
        let error = EngineError::MissingVocabulary;

        assert!(error.to_string().contains(error.code()));
        assert!(format!("{error:?}").contains(error.code()));
    }

    #[test]
    fn configuration_errors_support_question_mark() {
        fn operation() -> EngineResult<()> {
            Err(ConfigError::EmptyArtifactPath)?;
            Ok(())
        }

        assert!(matches!(
            operation(),
            Err(EngineError::Configuration(ConfigError::EmptyArtifactPath)),
        ));
    }

    #[test]
    fn engine_error_supports_thread_safe_transfer() {
        fn assert_traits<T: Error + Send + Sync>() {}

        assert_traits::<EngineError>();
    }
}
