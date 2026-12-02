//! Typed failures for the native benchmark application.
//!
//! Recoverable request failures preserve their correlation identity
//! and are represented in structured NDJSON responses.
//!
//! Fatal application failures terminate the native worker and are
//! reported through the process diagnostic stream.
//!
//! # Diagnostic Privacy
//!
//! Public diagnostic formatting does not reproduce submitted source
//! fragments, arbitrary JSON field names, filesystem paths, or
//! learned model parameters.
//!
//! Original upstream errors remain accessible through the standard
//! error-source interface for controlled diagnostic inspection.
//!
//! # Scientific Accounting
//!
//! An operational failure must never become a successful negative
//! prediction. Failed observations retain their original identity.

use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;
use std::io;

use aivora_engine::{ConfigError, EngineError};

// ================================================================
// Application Result
// ================================================================

/// Result of a benchmark application operation.
pub type BenchmarkResult<T> = Result<T, BenchmarkError>;

// ================================================================
// Recoverable Request Failures
// ================================================================

/// Stable diagnostic identity of a recoverable request failure.
///
/// Every variant represents a failure that can be associated with
/// a valid request correlation identity.
///
/// Process-level transport failures are deliberately excluded.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum RequestError {
    /// Request violates the supported protocol contract.
    InvalidRequest,

    /// At least one source fragment is empty.
    EmptySource,

    /// Request refers to an unauthorized dataset partition.
    ForbiddenSplit,

    /// Experimental identity does not match the initialized worker.
    ///
    /// Reserved for explicit experiment-identity validation.
    ExperimentMismatch,

    /// Run identity is incompatible with the requested partition.
    InvalidRunId,

    /// Canonical source validation failed.
    SourceValidation,

    /// Canonical representation construction failed.
    Representation,

    /// Native mathematical inference failed.
    Inference,

    /// A recoverable allocation operation failed.
    Allocation,
}

impl RequestError {
    /// Returns the stable wire-level diagnostic identifier.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::InvalidRequest => "BENCHMARK_INVALID_REQUEST",
            Self::EmptySource => "BENCHMARK_EMPTY_SOURCE",
            Self::ForbiddenSplit => "BENCHMARK_FORBIDDEN_SPLIT",
            Self::ExperimentMismatch => "BENCHMARK_EXPERIMENT_MISMATCH",
            Self::InvalidRunId => "BENCHMARK_INVALID_RUN_ID",
            Self::SourceValidation => "ENGINE_SOURCE_VALIDATION",
            Self::Representation => "ENGINE_REPRESENTATION",
            Self::Inference => "ENGINE_INFERENCE",
            Self::Allocation => "ENGINE_ALLOCATION",
        }
    }

    /// Maps an engine failure to its approved request-level code.
    ///
    /// Initialization and other unexpected engine failures are not
    /// silently converted into recoverable prediction errors.
    #[must_use]
    pub fn from_engine(error: &EngineError) -> Option<Self> {
        match error {
            EngineError::SourceValidation { .. } => {
                Some(Self::SourceValidation)
            }
            EngineError::Representation(_) => Some(Self::Representation),
            EngineError::Inference(_) => Some(Self::Inference),
            EngineError::Allocation(_) => Some(Self::Allocation),
            _ => None,
        }
    }
}

impl fmt::Display for RequestError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.code())
    }
}

impl Error for RequestError {}

// ================================================================
// Fatal Application Failures
// ================================================================

/// Fatal failure of the native benchmark application.
///
/// These failures prevent the worker from safely completing its
/// process-level operation.
///
/// Request-level errors must instead use [`RequestError`] when a
/// valid correlation identity is available.
#[non_exhaustive]
pub enum BenchmarkError {
    /// Invalid command-line invocation.
    Usage(&'static str),

    /// Invalid engine configuration supplied by the caller.
    Configuration(ConfigError),

    /// Verified native worker initialization failed.
    Initialization(EngineError),

    /// An unexpected engine failure occurred during execution.
    Execution(EngineError),

    /// Standard-input reading failed.
    InputIo(io::Error),

    /// Standard-output writing or flushing failed.
    OutputIo(io::Error),

    /// A serialized frame exceeds the canonical size limit.
    FrameTooLarge {
        /// Maximum permitted encoded record size in bytes.
        maximum_bytes: usize,
    },

    /// NDJSON framing or correlation identity is invalid.
    InvalidFrame(&'static str),

    /// JSON request decoding failed.
    JsonDecode(serde_json::Error),

    /// JSON response serialization failed.
    JsonEncode(serde_json::Error),

    /// An internally constructed response violates the protocol.
    InvalidResponse(&'static str),

    /// Native timing measurements violate the wire contract.
    InvalidTiming(&'static str),

    /// A fallible collection reservation failed.
    Allocation(TryReserveError),
}

// ================================================================
// Stable Process Diagnostic Metadata
// ================================================================

impl BenchmarkError {
    /// Returns the stable process-level diagnostic identifier.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Usage(_) => "BENCHMARK_USAGE",
            Self::Configuration(_) => "BENCHMARK_CONFIGURATION",
            Self::Initialization(_) => "BENCHMARK_INITIALIZATION",
            Self::Execution(_) => "BENCHMARK_EXECUTION",
            Self::InputIo(_) => "BENCHMARK_INPUT_IO",
            Self::OutputIo(_) => "BENCHMARK_OUTPUT_IO",
            Self::FrameTooLarge { .. } => "BENCHMARK_FRAME_TOO_LARGE",
            Self::InvalidFrame(_) => "BENCHMARK_INVALID_FRAME",
            Self::JsonDecode(_) => "BENCHMARK_JSON_DECODE",
            Self::JsonEncode(_) => "BENCHMARK_JSON_ENCODE",
            Self::InvalidResponse(_) => "BENCHMARK_INVALID_RESPONSE",
            Self::InvalidTiming(_) => "BENCHMARK_INVALID_TIMING",
            Self::Allocation(_) => "BENCHMARK_ALLOCATION",
        }
    }

    /// Returns whether the failure represents invalid invocation.
    ///
    /// The executable maps invocation failures to exit status two.
    #[must_use]
    pub const fn is_usage(&self) -> bool {
        matches!(self, Self::Usage(_) | Self::Configuration(_))
    }

    /// Returns the upstream engine diagnostic identity, if present.
    #[must_use]
    pub fn upstream_code(&self) -> Option<&'static str> {
        match self {
            Self::Configuration(error) => Some(error.code()),

            Self::Initialization(error) | Self::Execution(error) => {
                Some(error.code())
            }

            _ => None,
        }
    }
}

// ================================================================
// Controlled Diagnostic Formatting
// ================================================================

impl fmt::Display for BenchmarkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: ", self.code())?;

        match self {
            Self::Usage(message)
            | Self::InvalidFrame(message)
            | Self::InvalidResponse(message)
            | Self::InvalidTiming(message) => formatter.write_str(message),

            Self::Configuration(error) => {
                write!(formatter, "configuration rejected ({})", error.code(),)
            }

            Self::Initialization(error) => {
                write!(
                    formatter,
                    "worker initialization failed ({})",
                    error.code(),
                )
            }

            Self::Execution(error) => {
                write!(
                    formatter,
                    "unexpected engine failure ({})",
                    error.code(),
                )
            }

            Self::InputIo(error) => {
                write!(formatter, "input failure ({:?})", error.kind(),)
            }

            Self::OutputIo(error) => {
                write!(formatter, "output failure ({:?})", error.kind(),)
            }

            Self::FrameTooLarge { maximum_bytes } => {
                write!(formatter, "record exceeds {maximum_bytes} bytes",)
            }

            Self::JsonDecode(error) => {
                write!(
                    formatter,
                    "JSON decoding failed at line {}, column {}",
                    error.line(),
                    error.column(),
                )
            }

            Self::JsonEncode(_) => {
                formatter.write_str("JSON serialization failed")
            }

            Self::Allocation(_) => {
                formatter.write_str("memory reservation failed")
            }
        }
    }
}

impl fmt::Debug for BenchmarkError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("BenchmarkError")
            .field("code", &self.code())
            .field("diagnostic", &format_args!("{self}"))
            .finish()
    }
}

// ================================================================
// Standard Error Integration
// ================================================================

impl Error for BenchmarkError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Configuration(error) => Some(error),

            Self::Initialization(error) | Self::Execution(error) => Some(error),

            Self::InputIo(error) | Self::OutputIo(error) => Some(error),

            Self::JsonDecode(error) | Self::JsonEncode(error) => Some(error),

            Self::Allocation(error) => Some(error),

            _ => None,
        }
    }
}

// ================================================================
// Explicit Upstream Conversion
// ================================================================

impl From<ConfigError> for BenchmarkError {
    fn from(error: ConfigError) -> Self {
        Self::Configuration(error)
    }
}

impl From<TryReserveError> for BenchmarkError {
    fn from(error: TryReserveError) -> Self {
        Self::Allocation(error)
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn request_codes_match_the_wire_contract() {
        let cases = [
            (RequestError::InvalidRequest, "BENCHMARK_INVALID_REQUEST"),
            (RequestError::EmptySource, "BENCHMARK_EMPTY_SOURCE"),
            (RequestError::ForbiddenSplit, "BENCHMARK_FORBIDDEN_SPLIT"),
            (
                RequestError::ExperimentMismatch,
                "BENCHMARK_EXPERIMENT_MISMATCH",
            ),
            (RequestError::InvalidRunId, "BENCHMARK_INVALID_RUN_ID"),
            (RequestError::SourceValidation, "ENGINE_SOURCE_VALIDATION"),
            (RequestError::Representation, "ENGINE_REPRESENTATION"),
            (RequestError::Inference, "ENGINE_INFERENCE"),
            (RequestError::Allocation, "ENGINE_ALLOCATION"),
        ];

        let mut unique = std::collections::BTreeSet::new();

        for (error, expected) in cases {
            assert_eq!(error.code(), expected);
            assert_eq!(error.to_string(), expected);
            assert!(unique.insert(error.code()));
        }
    }

    #[test]
    fn usage_failures_are_distinguished() {
        let error = BenchmarkError::Usage("missing required argument");

        assert!(error.is_usage());
        assert_eq!(error.code(), "BENCHMARK_USAGE");
    }

    #[test]
    fn configuration_conversion_preserves_original_type() {
        let error: BenchmarkError = ConfigError::EmptyArtifactPath.into();

        assert!(error.is_usage());

        assert_eq!(
            error.upstream_code(),
            Some("ENGINE_CONFIG_EMPTY_ARTIFACT_PATH"),
        );

        assert!(error.source().unwrap().is::<ConfigError>());
    }

    #[test]
    fn initialization_failure_is_not_a_usage_failure() {
        let error =
            BenchmarkError::Initialization(EngineError::MissingVocabulary);

        assert!(!error.is_usage());

        assert_eq!(error.upstream_code(), Some("ENGINE_MISSING_VOCABULARY"),);
    }

    #[test]
    fn initialization_failure_is_not_a_request_error() {
        assert_eq!(
            RequestError::from_engine(&EngineError::MissingVocabulary,),
            None,
        );
    }

    #[test]
    fn prediction_allocation_failure_is_recoverable() {
        let mut values = Vec::<u8>::new();

        let error = EngineError::Allocation(
            values.try_reserve(usize::MAX).unwrap_err(),
        );

        assert_eq!(
            RequestError::from_engine(&error),
            Some(RequestError::Allocation),
        );
    }

    #[test]
    fn io_diagnostics_do_not_expose_private_messages() {
        let error = BenchmarkError::OutputIo(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "private filesystem location",
        ));

        assert!(!error.to_string().contains("private"));
        assert!(!format!("{error:?}").contains("private"));

        let original =
            error.source().unwrap().downcast_ref::<io::Error>().unwrap();

        assert_eq!(original.kind(), io::ErrorKind::BrokenPipe,);
    }

    #[test]
    fn json_diagnostics_do_not_expose_payload_contents() {
        #[derive(serde::Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Fixture {}

        let error = match serde_json::from_str::<Fixture>(
            r#"{"private_source_fragment":true}"#,
        ) {
            Ok(_) => panic!("unexpected successful decoding"),
            Err(error) => BenchmarkError::JsonDecode(error),
        };

        assert!(!error.to_string().contains("private_source"));
        assert!(!format!("{error:?}").contains("private_source"));
    }

    #[test]
    fn allocation_conversion_preserves_upstream_error() {
        let mut values = Vec::<u8>::new();

        let error: BenchmarkError =
            values.try_reserve(usize::MAX).unwrap_err().into();

        assert_eq!(error.code(), "BENCHMARK_ALLOCATION",);

        assert!(error.source().unwrap().is::<TryReserveError>());
    }

    #[test]
    fn error_types_support_thread_safe_transfer() {
        fn assert_traits<T: Error + Send + Sync>() {}

        assert_traits::<BenchmarkError>();
        assert_traits::<RequestError>();
    }
}
