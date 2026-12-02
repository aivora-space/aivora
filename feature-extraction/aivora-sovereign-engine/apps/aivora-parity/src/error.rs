//! Typed errors and diagnostics for the parity application.
//!
//! Protocol, vocabulary and mathematical inference failures
//! remain distinct throughout the application.
//!
//! Upstream errors are preserved through the standard Rust
//! error chain, allowing callers to inspect the original
//! failure without losing application-level context.
//!
//! Every error exposes a stable machine-readable diagnostic
//! code. Row-level failures additionally preserve the
//! zero-based position of the affected request record.

use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;
use std::io;

use aivora_inference::{ExperimentId, InferenceError};
use aivora_representation::vocabulary::VocabularyError;

/// Result returned by parity application operations.
pub type ParityResult<T> = Result<T, ParityError>;

/// Failure encountered during native parity verification.
///
/// Application errors distinguish transport failures,
/// invalid experimental configurations, vocabulary failures,
/// numerical inference errors and resource violations.
///
/// Upstream errors are preserved through [`Error::source`].
#[derive(Debug)]
#[non_exhaustive]
pub enum ParityError {
    /// Invalid command-line arguments.
    Usage(&'static str),

    /// Input or output operation failed.
    Io(io::Error),

    /// Required memory could not be reserved.
    Allocation(TryReserveError),

    /// Invalid hexadecimal SHA-256 digest.
    InvalidDigest,

    /// Invalid experimental identifier.
    InvalidExperiment(u8),

    /// Invalid or unsupported binary frame.
    InvalidHeader(&'static str),

    /// Request exceeds the supported row population.
    InvalidRowCount(u32),

    /// Input ended before the requested field was decoded.
    Truncated(&'static str),

    /// Unexpected bytes remain after the final request record.
    TrailingData,

    /// Invalid numerical feature cardinality.
    InvalidFeatureCount(usize),

    /// Requested experiment does not match the loaded model.
    ExperimentMismatch {
        /// Expected experimental identity.
        expected: ExperimentId,

        /// Actual experimental identity.
        actual: ExperimentId,
    },

    /// Required vocabulary was not provided.
    MissingVocabulary,

    /// A handcrafted model received an unnecessary vocabulary.
    UnexpectedVocabulary,

    /// Canonical vocabulary decoding or validation failed.
    ///
    /// The original vocabulary error remains available through
    /// the standard error chain.
    Vocabulary(VocabularyError),

    /// Vocabulary exceeds the application resource limit.
    VocabularyTooLarge,

    /// Vocabulary identity does not match the model artifact.
    VocabularyMismatch,

    /// Original token count exceeds the source resource policy.
    InvalidTokenCount(u32),

    /// Reference mask differs from canonical sequence semantics.
    MaskMismatch {
        /// Sequence identifier, either A or B.
        sequence: char,

        /// Zero-based convolution window position.
        window: usize,

        /// Canonically expected mask value.
        expected: u8,

        /// Reference mask value received from the caller.
        actual: u8,
    },

    /// Native output violates the response contract.
    InvalidPrediction(&'static str),

    /// Canonical inference or representation validation failed.
    Inference(InferenceError),

    /// A specific request row failed.
    Row {
        /// Zero-based request row position.
        index: usize,

        /// Original failure associated with this row.
        source: Box<ParityError>,
    },
}

impl ParityError {
    /// Returns a stable machine-readable diagnostic identifier.
    ///
    /// Diagnostic identifiers are independent of human-readable
    /// messages and are intended for automated evaluation,
    /// logging and reproducibility reports.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Usage(_) => "PARITY_USAGE",

            Self::Io(_) => "PARITY_IO",

            Self::Allocation(_) => "PARITY_ALLOCATION",

            Self::InvalidDigest => "PARITY_INVALID_DIGEST",

            Self::InvalidExperiment(_) => "PARITY_INVALID_EXPERIMENT",

            Self::InvalidHeader(_) => "PARITY_INVALID_HEADER",

            Self::InvalidRowCount(_) => "PARITY_INVALID_ROW_COUNT",

            Self::Truncated(_) => "PARITY_TRUNCATED",

            Self::TrailingData => "PARITY_TRAILING_DATA",

            Self::InvalidFeatureCount(_) => "PARITY_INVALID_FEATURE_COUNT",

            Self::ExperimentMismatch { .. } => "PARITY_EXPERIMENT_MISMATCH",

            Self::MissingVocabulary => "PARITY_MISSING_VOCABULARY",

            Self::UnexpectedVocabulary => "PARITY_UNEXPECTED_VOCABULARY",

            Self::Vocabulary(_) => "PARITY_VOCABULARY",

            Self::VocabularyTooLarge => "PARITY_VOCABULARY_TOO_LARGE",

            Self::VocabularyMismatch => "PARITY_VOCABULARY_MISMATCH",

            Self::InvalidTokenCount(_) => "PARITY_INVALID_TOKEN_COUNT",

            Self::MaskMismatch { .. } => "PARITY_MASK_MISMATCH",

            Self::InvalidPrediction(_) => "PARITY_INVALID_PREDICTION",

            Self::Inference(_) => "PARITY_INFERENCE",

            Self::Row { .. } => "PARITY_ROW_FAILED",
        }
    }

    /// Associates this error with a request row.
    ///
    /// The original error is preserved rather than replaced
    /// with a formatted message.
    ///
    /// The row index is zero-based and corresponds to the
    /// original request ordering.
    #[must_use]
    pub fn at_row(self, index: usize) -> Self {
        Self::Row {
            index,
            source: Box::new(self),
        }
    }
}

impl fmt::Display for ParityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.code())?;

        match self {
            Self::Usage(message) => {
                write!(f, "{message}")
            }

            Self::Io(error) => {
                write!(f, "I/O operation failed: {error}")
            }

            Self::Allocation(error) => {
                write!(f, "Allocation failed: {error}")
            }

            Self::InvalidDigest => {
                write!(f, "Expected 64 hexadecimal SHA-256 digits")
            }

            Self::InvalidExperiment(value) => {
                write!(f, "Unsupported experiment number: {value}")
            }

            Self::InvalidHeader(field) => {
                write!(f, "Invalid header field: {field}")
            }

            Self::InvalidRowCount(count) => {
                write!(f, "Unsupported row count: {count}")
            }

            Self::Truncated(field) => {
                write!(f, "Truncated input while reading {field}")
            }

            Self::TrailingData => {
                write!(f, "Unexpected trailing request bytes")
            }

            Self::InvalidFeatureCount(count) => {
                write!(f, "Invalid feature cardinality: {count}")
            }

            Self::ExperimentMismatch { expected, actual } => {
                write!(
                    f,
                    "Expected experiment {expected:?}, \
                     received {actual:?}"
                )
            }

            Self::MissingVocabulary => {
                write!(f, "CNN inference requires a vocabulary")
            }

            Self::UnexpectedVocabulary => {
                write!(f, "Vocabulary supplied for a handcrafted model")
            }

            Self::Vocabulary(error) => {
                write!(f, "{error}")
            }

            Self::VocabularyTooLarge => {
                write!(f, "Vocabulary exceeds the resource limit")
            }

            Self::VocabularyMismatch => {
                write!(f, "Vocabulary digest does not match the model")
            }

            Self::InvalidTokenCount(count) => {
                write!(f, "Invalid original token count: {count}")
            }

            Self::MaskMismatch {
                sequence,
                window,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "Sequence {sequence}, window {window}: \
                     expected {expected}, received {actual}"
                )
            }

            Self::InvalidPrediction(field) => {
                write!(f, "Invalid prediction field: {field}")
            }

            Self::Inference(error) => {
                write!(f, "{error}")
            }

            Self::Row { index, source } => {
                write!(f, "Row {index}: {source}")
            }
        }
    }
}

impl Error for ParityError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),

            Self::Allocation(error) => Some(error),

            Self::Vocabulary(error) => Some(error),

            Self::Inference(error) => Some(error),

            Self::Row { source, .. } => Some(source.as_ref()),

            _ => None,
        }
    }
}

impl From<io::Error> for ParityError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<TryReserveError> for ParityError {
    fn from(error: TryReserveError) -> Self {
        Self::Allocation(error)
    }
}

impl From<VocabularyError> for ParityError {
    fn from(error: VocabularyError) -> Self {
        Self::Vocabulary(error)
    }
}

impl From<InferenceError> for ParityError {
    fn from(error: InferenceError) -> Self {
        Self::Inference(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use aivora_representation::vocabulary::Vocabulary;

    fn invalid_vocabulary_error() -> VocabularyError {
        match Vocabulary::from_json_bytes(b"invalid JSON") {
            Ok(_) => {
                panic!("Malformed vocabulary was accepted");
            }

            Err(error) => error,
        }
    }

    #[test]
    fn invalid_digest_has_stable_code() {
        let error = ParityError::InvalidDigest;

        assert_eq!(error.code(), "PARITY_INVALID_DIGEST",);
    }

    #[test]
    fn row_error_preserves_original_failure() {
        let error = ParityError::InvalidDigest.at_row(7);

        assert_eq!(error.code(), "PARITY_ROW_FAILED",);

        match error {
            ParityError::Row { index, source } => {
                assert_eq!(index, 7);

                assert_eq!(source.code(), "PARITY_INVALID_DIGEST",);
            }

            _ => panic!("Expected row error"),
        }
    }

    #[test]
    fn io_error_preserves_original_kind() {
        let original = io::Error::new(io::ErrorKind::UnexpectedEof, "fixture");

        let error = ParityError::from(original);

        match error {
            ParityError::Io(source) => {
                assert_eq!(source.kind(), io::ErrorKind::UnexpectedEof,);
            }

            _ => panic!("Expected I/O error"),
        }
    }

    #[test]
    fn row_error_exposes_standard_error_source() {
        let error = ParityError::TrailingData.at_row(2);

        assert!(error.source().is_some());
    }

    #[test]
    fn display_contains_stable_diagnostic_code() {
        let error = ParityError::VocabularyMismatch;

        assert!(error.to_string().contains("PARITY_VOCABULARY_MISMATCH",),);
    }

    #[test]
    fn vocabulary_error_converts_automatically() {
        let original = invalid_vocabulary_error();

        let error: ParityError = original.into();

        assert!(matches!(error, ParityError::Vocabulary(_),),);
    }

    #[test]
    fn vocabulary_error_has_stable_code() {
        let error = ParityError::from(invalid_vocabulary_error());

        assert_eq!(error.code(), "PARITY_VOCABULARY",);
    }

    #[test]
    fn vocabulary_error_preserves_original_message() {
        let original = invalid_vocabulary_error();

        let expected = original.to_string();

        let error = ParityError::from(original);

        assert_eq!(error.to_string(), format!("PARITY_VOCABULARY: {expected}"),);
    }

    #[test]
    fn vocabulary_error_exposes_upstream_source() {
        let original = invalid_vocabulary_error();

        let expected = original.to_string();

        let error = ParityError::from(original);

        let source = error
            .source()
            .expect("Vocabulary error must preserve its source");

        assert_eq!(source.to_string(), expected,);
    }

    #[test]
    fn vocabulary_error_supports_question_mark_propagation() {
        fn decode() -> ParityResult<Vocabulary> {
            let vocabulary = Vocabulary::from_json_bytes(b"invalid JSON")?;

            Ok(vocabulary)
        }

        assert!(matches!(decode(), Err(ParityError::Vocabulary(_)),),);
    }

    #[test]
    fn vocabulary_error_is_distinct_from_identity_mismatch() {
        let decoding = ParityError::from(invalid_vocabulary_error());

        let mismatch = ParityError::VocabularyMismatch;

        assert_ne!(decoding.code(), mismatch.code(),);
    }

    #[test]
    fn vocabulary_error_is_distinct_from_resource_violation() {
        let decoding = ParityError::from(invalid_vocabulary_error());

        let resource = ParityError::VocabularyTooLarge;

        assert_ne!(decoding.code(), resource.code(),);
    }

    #[test]
    fn vocabulary_error_survives_row_context() {
        let error = ParityError::from(invalid_vocabulary_error()).at_row(12);

        match error {
            ParityError::Row { index, source } => {
                assert_eq!(index, 12);

                assert_eq!(source.code(), "PARITY_VOCABULARY",);

                assert!(source.source().is_some());
            }

            _ => panic!("Expected contextual vocabulary error"),
        }
    }
}
