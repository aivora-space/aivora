//! Unified operational errors for the Aivora CLI.
//!
//! This module establishes the application-level failure
//! contract shared by argument parsing, deployment resolution,
//! source ingestion, native execution, and output presentation.
//!
//! # Process Semantics
//!
//! Invalid caller-provided configuration is an invocation error.
//!
//! Failures involving an installed deployment, source files,
//! native execution, or output operations are operational errors.
//!
//! Successful negative predictions are not errors.
//!
//! # Diagnostic Privacy
//!
//! Default diagnostic formatting does not expose source-code
//! contents, filesystem paths, or arbitrary upstream messages.
//!
//! Original upstream errors remain available through the standard
//! error-source interface for controlled diagnostic inspection.
//!
//! Static diagnostic messages must originate from trusted
//! application code rather than submitted source contents.

use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;
use std::io;

use aivora_engine::{ConfigError, EngineError, ExperimentId, SourceSide};

use crate::{EXIT_FAILURE, EXIT_USAGE, experiment_name};

// ================================================================
// Application Result
// ================================================================

/// Result of an Aivora CLI operation.
pub type CliResult<T> = Result<T, CliError>;

// ================================================================
// Application Error
// ================================================================

/// Typed failure of the Aivora command-line application.
///
/// Diagnostic identities remain independent of human-readable
/// formatting.
///
/// Upstream configuration and engine failures are preserved
/// without exposing their complete diagnostic contents by default.
#[non_exhaustive]
pub enum CliError {
    /// Invalid command-line invocation.
    Usage(&'static str),

    /// Explicit model configuration is incomplete.
    IncompleteModelOptions,

    /// Requested experiment is not enabled in this executable.
    UnsupportedExperiment {
        /// Requested canonical experimental identity.
        experiment: ExperimentId,
    },

    /// No production deployment is configured in this build.
    ///
    /// The caller must provide complete explicit model options.
    BundleUnavailable,

    /// Compiled production deployment configuration is invalid.
    InvalidBundle(&'static str),

    /// Current executable location could not be resolved.
    ExecutableIo(io::Error),

    /// Caller-provided engine configuration was rejected.
    Configuration(ConfigError),

    /// Installed production configuration was rejected.
    BundledConfiguration(ConfigError),

    /// Source-file acquisition or reading failed.
    SourceIo {
        /// Identity of the affected source fragment.
        side: SourceSide,

        /// Original filesystem or input error.
        source: io::Error,
    },

    /// A source path does not identify a regular file.
    SourceNotRegular {
        /// Identity of the affected source fragment.
        side: SourceSide,
    },

    /// Source contents exceed the canonical input-size limit.
    SourceTooLarge {
        /// Identity of the affected source fragment.
        side: SourceSide,

        /// Maximum permitted source size in encoded bytes.
        maximum_bytes: usize,
    },

    /// Verified native engine initialization failed.
    Initialization(EngineError),

    /// Native source-to-prediction execution failed.
    Prediction(EngineError),

    /// Internally constructed output violates its schema.
    InvalidOutput(&'static str),

    /// Structured JSON output could not be serialized.
    JsonEncode(serde_json::Error),

    /// Standard-output writing or flushing failed.
    OutputIo(io::Error),

    /// A fallible memory reservation failed.
    Allocation(TryReserveError),
}

// ================================================================
// Stable Diagnostic Identity
// ================================================================

impl CliError {
    /// Returns the stable application-level diagnostic code.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Usage(_) => "CLI_USAGE",

            Self::IncompleteModelOptions => "CLI_INCOMPLETE_MODEL_OPTIONS",

            Self::UnsupportedExperiment { .. } => "CLI_UNSUPPORTED_EXPERIMENT",

            Self::BundleUnavailable => "CLI_BUNDLE_UNAVAILABLE",

            Self::InvalidBundle(_) => "CLI_INVALID_BUNDLE",

            Self::ExecutableIo(_) => "CLI_EXECUTABLE_IO",

            Self::Configuration(_) => "CLI_CONFIGURATION",

            Self::BundledConfiguration(_) => "CLI_BUNDLED_CONFIGURATION",

            Self::SourceIo { .. } => "CLI_SOURCE_IO",

            Self::SourceNotRegular { .. } => "CLI_SOURCE_NOT_REGULAR",

            Self::SourceTooLarge { .. } => "CLI_SOURCE_TOO_LARGE",

            Self::Initialization(_) => "CLI_INITIALIZATION",

            Self::Prediction(_) => "CLI_PREDICTION",

            Self::InvalidOutput(_) => "CLI_INVALID_OUTPUT",

            Self::JsonEncode(_) => "CLI_JSON_ENCODE",

            Self::OutputIo(_) => "CLI_OUTPUT_IO",

            Self::Allocation(_) => "CLI_ALLOCATION",
        }
    }

    /// Returns the process exit status associated with this error.
    ///
    /// Caller-provided invocation errors return status two.
    ///
    /// Operational failures return status one.
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        match self {
            Self::Usage(_)
            | Self::IncompleteModelOptions
            | Self::UnsupportedExperiment { .. }
            | Self::BundleUnavailable
            | Self::Configuration(_) => EXIT_USAGE,

            _ => EXIT_FAILURE,
        }
    }

    /// Returns whether this failure represents invalid invocation.
    #[must_use]
    pub const fn is_usage(&self) -> bool {
        self.exit_code() == EXIT_USAGE
    }

    /// Returns the original engine or configuration diagnostic code.
    ///
    /// Non-engine failures do not have an upstream engine code.
    #[must_use]
    pub fn upstream_code(&self) -> Option<&'static str> {
        match self {
            Self::Configuration(error) | Self::BundledConfiguration(error) => {
                Some(error.code())
            }

            Self::Initialization(error) | Self::Prediction(error) => {
                Some(error.code())
            }

            _ => None,
        }
    }

    /// Returns the affected source identity when available.
    ///
    /// Native source validation failures preserve their original
    /// source-side metadata through the canonical engine error.
    #[must_use]
    pub fn source_side(&self) -> Option<SourceSide> {
        match self {
            Self::SourceIo { side, .. }
            | Self::SourceNotRegular { side }
            | Self::SourceTooLarge { side, .. } => Some(*side),

            Self::Prediction(error) => error.source_side(),

            _ => None,
        }
    }
}

// ================================================================
// Controlled Diagnostic Formatting
// ================================================================

impl fmt::Display for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: ", self.code())?;

        match self {
            Self::Usage(message)
            | Self::InvalidBundle(message)
            | Self::InvalidOutput(message) => formatter.write_str(message),

            Self::IncompleteModelOptions => formatter.write_str(concat!(
                "explicit deployment requires --experiment, ",
                "--model, and --model-sha256; ",
                "E10 additionally requires --vocabulary",
            )),

            Self::UnsupportedExperiment { experiment } => {
                write!(
                    formatter,
                    "experiment {} is not enabled in this build",
                    experiment_name(*experiment),
                )
            }

            Self::BundleUnavailable => formatter.write_str(concat!(
                "no production model is bundled in this build; ",
                "provide explicit model options",
            )),

            Self::ExecutableIo(error) => {
                write!(
                    formatter,
                    "cannot resolve executable location ({:?})",
                    error.kind(),
                )
            }

            Self::Configuration(error) => {
                write!(
                    formatter,
                    "explicit configuration rejected ({})",
                    error.code(),
                )
            }

            Self::BundledConfiguration(error) => {
                write!(
                    formatter,
                    "bundled configuration rejected ({})",
                    error.code(),
                )
            }

            Self::SourceIo { side, source } => {
                write!(
                    formatter,
                    "{side:?} source read failed ({:?})",
                    source.kind(),
                )
            }

            Self::SourceNotRegular { side } => {
                write!(formatter, "{side:?} source is not a regular file",)
            }

            Self::SourceTooLarge {
                side,
                maximum_bytes,
            } => {
                write!(
                    formatter,
                    "{side:?} source exceeds {maximum_bytes} bytes",
                )
            }

            Self::Initialization(error) => {
                write!(
                    formatter,
                    "native initialization failed ({})",
                    error.code(),
                )
            }

            Self::Prediction(error) => {
                write!(formatter, "native prediction failed ({})", error.code(),)
            }

            Self::JsonEncode(_) => {
                formatter.write_str("structured output serialization failed")
            }

            Self::OutputIo(error) => {
                write!(
                    formatter,
                    "output operation failed ({:?})",
                    error.kind(),
                )
            }

            Self::Allocation(_) => {
                formatter.write_str("memory reservation failed")
            }
        }
    }
}

impl fmt::Debug for CliError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("CliError")
            .field("code", &self.code())
            .field("exit_code", &self.exit_code())
            .field("diagnostic", &format_args!("{self}"))
            .finish()
    }
}

// ================================================================
// Standard Error Integration
// ================================================================

impl Error for CliError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Configuration(error) | Self::BundledConfiguration(error) => {
                Some(error)
            }

            Self::Initialization(error) | Self::Prediction(error) => {
                Some(error)
            }

            Self::ExecutableIo(error) | Self::OutputIo(error) => Some(error),

            Self::SourceIo { source, .. } => Some(source),

            Self::JsonEncode(error) => Some(error),

            Self::Allocation(error) => Some(error),

            _ => None,
        }
    }
}

// ================================================================
// Unambiguous Error Conversion
// ================================================================

impl From<TryReserveError> for CliError {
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

    use std::collections::BTreeSet;
    use std::io::ErrorKind;

    // ============================================================
    // Invocation Failures
    // ============================================================

    #[test]
    fn invalid_arguments_return_usage_status() {
        let error = CliError::Usage("missing required argument");

        assert_eq!(error.code(), "CLI_USAGE");
        assert_eq!(error.exit_code(), EXIT_USAGE);
        assert!(error.is_usage());
    }

    #[test]
    fn incomplete_model_configuration_is_a_usage_error() {
        let error = CliError::IncompleteModelOptions;

        assert_eq!(error.code(), "CLI_INCOMPLETE_MODEL_OPTIONS",);

        assert!(error.is_usage());
    }

    #[test]
    fn unsupported_experiment_preserves_identity() {
        let error = CliError::UnsupportedExperiment {
            experiment: ExperimentId::E07,
        };

        assert_eq!(error.exit_code(), EXIT_USAGE);
        assert!(error.to_string().contains("E07"));
    }

    #[test]
    fn absent_bundle_requires_explicit_configuration() {
        let error = CliError::BundleUnavailable;

        assert!(error.is_usage());

        assert!(error.to_string().contains("explicit model options"),);
    }

    // ============================================================
    // Configuration Error Context
    // ============================================================

    #[test]
    fn explicit_configuration_failure_is_a_usage_error() {
        let error = CliError::Configuration(ConfigError::EmptyArtifactPath);

        assert_eq!(error.exit_code(), EXIT_USAGE);

        assert_eq!(
            error.upstream_code(),
            Some("ENGINE_CONFIG_EMPTY_ARTIFACT_PATH"),
        );

        assert!(error.source().unwrap().is::<ConfigError>(),);
    }

    #[test]
    fn bundled_configuration_failure_is_operational() {
        let error =
            CliError::BundledConfiguration(ConfigError::EmptyArtifactPath);

        assert_eq!(error.exit_code(), EXIT_FAILURE);
        assert!(!error.is_usage());
    }

    #[test]
    fn invalid_bundle_is_an_operational_error() {
        let error =
            CliError::InvalidBundle("compiled deployment identity is invalid");

        assert_eq!(error.exit_code(), EXIT_FAILURE);
    }

    // ============================================================
    // Native Execution Failures
    // ============================================================

    #[test]
    fn initialization_error_preserves_engine_identity() {
        let error = CliError::Initialization(EngineError::MissingVocabulary);

        assert_eq!(error.exit_code(), EXIT_FAILURE);

        assert_eq!(error.upstream_code(), Some("ENGINE_MISSING_VOCABULARY"),);

        assert!(error.source().unwrap().is::<EngineError>(),);
    }

    #[test]
    fn prediction_failure_is_not_a_negative_classification() {
        let mut values = Vec::<u8>::new();

        let reservation = values.try_reserve(usize::MAX).unwrap_err();

        let error = CliError::Prediction(EngineError::Allocation(reservation));

        assert_eq!(error.code(), "CLI_PREDICTION");

        assert_eq!(error.exit_code(), EXIT_FAILURE);

        assert_eq!(error.upstream_code(), Some("ENGINE_ALLOCATION"),);
    }

    // ============================================================
    // Source Identity
    // ============================================================

    #[test]
    fn source_io_failure_preserves_first_source_identity() {
        let error = CliError::SourceIo {
            side: SourceSide::First,
            source: io::Error::from(ErrorKind::NotFound),
        };

        assert_eq!(error.source_side(), Some(SourceSide::First),);

        assert_eq!(error.exit_code(), EXIT_FAILURE);
    }

    #[test]
    fn source_size_failure_preserves_second_source_identity() {
        let error = CliError::SourceTooLarge {
            side: SourceSide::Second,
            maximum_bytes: 65_536,
        };

        assert_eq!(error.source_side(), Some(SourceSide::Second),);

        assert!(error.to_string().contains("65536"));
        assert_eq!(error.exit_code(), EXIT_FAILURE);
    }

    #[test]
    fn nonregular_source_is_rejected() {
        let error = CliError::SourceNotRegular {
            side: SourceSide::First,
        };

        assert_eq!(error.code(), "CLI_SOURCE_NOT_REGULAR",);

        assert_eq!(error.exit_code(), EXIT_FAILURE);
    }

    // ============================================================
    // Diagnostic Privacy
    // ============================================================

    #[test]
    fn source_diagnostics_do_not_expose_private_paths() {
        let error = CliError::SourceIo {
            side: SourceSide::Second,
            source: io::Error::new(
                ErrorKind::NotFound,
                "/private/project/confidential.py",
            ),
        };

        assert!(!error.to_string().contains("confidential"),);

        assert!(!format!("{error:?}").contains("confidential"),);

        let upstream =
            error.source().unwrap().downcast_ref::<io::Error>().unwrap();

        assert_eq!(upstream.kind(), ErrorKind::NotFound);
    }

    #[test]
    fn output_diagnostics_do_not_expose_upstream_messages() {
        let error = CliError::OutputIo(io::Error::new(
            ErrorKind::BrokenPipe,
            "private output payload",
        ));

        assert!(!error.to_string().contains("private"));
        assert!(!format!("{error:?}").contains("private"));
    }

    #[test]
    fn executable_diagnostics_do_not_expose_local_paths() {
        let error = CliError::ExecutableIo(io::Error::new(
            ErrorKind::PermissionDenied,
            "/private/application/aivora",
        ));

        assert!(!error.to_string().contains("/private"));
        assert!(!format!("{error:?}").contains("/private"));
    }

    // ============================================================
    // Output and Resource Failures
    // ============================================================

    #[test]
    fn broken_output_pipe_is_operational() {
        let error = CliError::OutputIo(io::Error::from(ErrorKind::BrokenPipe));

        assert_eq!(error.code(), "CLI_OUTPUT_IO");
        assert_eq!(error.exit_code(), EXIT_FAILURE);
    }

    #[test]
    fn invalid_internal_output_is_operational() {
        let error = CliError::InvalidOutput("prediction is not finite");

        assert_eq!(error.code(), "CLI_INVALID_OUTPUT");
        assert_eq!(error.exit_code(), EXIT_FAILURE);
    }

    #[test]
    fn allocation_failure_preserves_original_error() {
        let mut values = Vec::<u8>::new();

        let error: CliError =
            values.try_reserve(usize::MAX).unwrap_err().into();

        assert_eq!(error.code(), "CLI_ALLOCATION");
        assert_eq!(error.exit_code(), EXIT_FAILURE);

        assert!(error.source().unwrap().is::<TryReserveError>(),);
    }

    #[test]
    fn diagnostic_codes_are_distinct() {
        let errors = [
            CliError::Usage("fixture"),
            CliError::IncompleteModelOptions,
            CliError::UnsupportedExperiment {
                experiment: ExperimentId::E01,
            },
            CliError::BundleUnavailable,
            CliError::InvalidBundle("fixture"),
            CliError::ExecutableIo(io::Error::from(ErrorKind::NotFound)),
            CliError::Configuration(ConfigError::EmptyArtifactPath),
            CliError::BundledConfiguration(ConfigError::EmptyArtifactPath),
            CliError::SourceIo {
                side: SourceSide::First,
                source: io::Error::from(ErrorKind::NotFound),
            },
            CliError::SourceNotRegular {
                side: SourceSide::First,
            },
            CliError::SourceTooLarge {
                side: SourceSide::First,
                maximum_bytes: 65_536,
            },
            CliError::Initialization(EngineError::MissingVocabulary),
            CliError::InvalidOutput("fixture"),
            CliError::OutputIo(io::Error::from(ErrorKind::BrokenPipe)),
        ];

        let mut codes = BTreeSet::new();

        for error in errors {
            assert!(codes.insert(error.code()));
        }
    }

    #[test]
    fn application_error_supports_thread_safe_transfer() {
        fn assert_traits<T: Error + Send + Sync>() {}

        assert_traits::<CliError>();
    }
}
