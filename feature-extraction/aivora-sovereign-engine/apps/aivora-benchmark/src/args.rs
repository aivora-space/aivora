//! Strict command-line configuration for the native benchmark.
//!
//! Argument parsing is independent of filesystem state.
//!
//! Model and vocabulary paths retain their operating-system
//! representation. Experiment identifiers, mode names, and
//! hexadecimal digests require valid textual encodings.
//!
//! # Experimental Isolation
//!
//! The benchmark accepts only experimental configurations
//! explicitly enabled through its own candidate features.
//!
//! This restriction is intentionally narrower than the additive
//! representation availability of the underlying engine.
//!
//! # Initialization
//!
//! Successful argument parsing establishes a validated engine
//! configuration. Artifact loading and verification are
//! performed separately by the native worker.

use std::ffi::OsString;
use std::path::PathBuf;

use aivora_engine::{EngineConfig, ExperimentId};

use crate::error::{BenchmarkError, BenchmarkResult};
use crate::protocol::experiment_name;

// ================================================================
// Execution Mode
// ================================================================

/// Supported native benchmark execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExecutionMode {
    /// Persistent newline-delimited JSON worker.
    Ndjson,

    /// Verified initialization followed by immediate termination.
    Probe,
}

impl ExecutionMode {
    /// Returns the canonical command-line mode identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ndjson => "ndjson",
            Self::Probe => "probe",
        }
    }
}

// ================================================================
// Validated Execution Options
// ================================================================

/// Validated options for a native benchmark invocation.
///
/// Construction through [`parse_args`] establishes experiment
/// availability, artifact identity, and vocabulary requirements.
///
/// The options do not establish that the referenced artifacts
/// exist or match their expected integrity metadata.
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// Validated native engine initialization configuration.
    pub engine_config: EngineConfig,

    /// Requested benchmark execution mode.
    pub mode: ExecutionMode,

    /// Whether persistent execution emits a readiness record.
    ///
    /// Probe mode always emits readiness independently of this
    /// flag.
    pub ready_handshake: bool,
}

// ================================================================
// Application Command
// ================================================================

/// Validated command selected by the caller.
#[derive(Debug, Clone)]
pub enum Command {
    /// Display command-line documentation.
    Help,

    /// Display executable identity and package version.
    Version,

    /// Initialize and execute a native benchmark worker.
    Run(RunOptions),
}

// ================================================================
// Experimental Availability
// ================================================================

/// Returns whether an experiment is explicitly enabled.
///
/// Unlike engine-level availability, this operation is based on
/// benchmark candidate features rather than the additive
/// representation and model-family combinations.
///
/// An isolated hybrid benchmark therefore rejects its constituent
/// numerical experiment identities unless their candidate features
/// are explicitly enabled.
#[must_use]
pub const fn experiment_enabled(experiment: ExperimentId) -> bool {
    match experiment {
        ExperimentId::E01 => cfg!(feature = "e01"),
        ExperimentId::E02 => cfg!(feature = "e02"),
        ExperimentId::E03 => cfg!(feature = "e03"),
        ExperimentId::E04 => cfg!(feature = "e04"),
        ExperimentId::E05 => cfg!(feature = "e05"),
        ExperimentId::E06 => cfg!(feature = "e06"),
        ExperimentId::E07 => cfg!(feature = "e07"),
        ExperimentId::E08 => cfg!(feature = "e08"),
        ExperimentId::E09 => cfg!(feature = "e09"),
        ExperimentId::E10 => cfg!(feature = "e10"),
    }
}

/// Iterates over explicitly enabled benchmark experiments.
///
/// Canonical experiment ordering is preserved.
pub fn enabled_experiments() -> impl DoubleEndedIterator<Item = ExperimentId> {
    ExperimentId::ALL
        .into_iter()
        .filter(|&experiment| experiment_enabled(experiment))
}

// ================================================================
// Argument Parsing
// ================================================================

/// Parses operating-system arguments into a validated command.
///
/// The supplied iterator must exclude the executable path.
///
/// The informational commands `--help` and `--version` must be
/// supplied independently of execution arguments.
///
/// Execution requires exactly one occurrence of:
///
/// - `--experiment`
/// - `--model`
/// - `--model-sha256`
/// - `--mode`
///
/// The sequence experiment additionally requires `--vocabulary`.
///
/// The optional `--ready-handshake` flag applies only to NDJSON
/// execution. Probe mode emits readiness unconditionally.
///
/// # Errors
///
/// Returns a typed application error when arguments are missing,
/// duplicated, unknown, incompatible, or otherwise invalid.
///
/// This operation performs no artifact loading or filesystem
/// canonicalization.
pub fn parse_args<I>(arguments: I) -> BenchmarkResult<Command>
where
    I: IntoIterator<Item = OsString>,
{
    let mut arguments = arguments.into_iter();

    let first = arguments
        .next()
        .ok_or(BenchmarkError::Usage("no arguments supplied; use --help"))?;

    match first.to_str() {
        Some("--help") => {
            require_no_remaining(arguments)?;

            return Ok(Command::Help);
        }

        Some("--version") => {
            require_no_remaining(arguments)?;

            return Ok(Command::Version);
        }

        _ => {}
    }

    let mut arguments = std::iter::once(first).chain(arguments);

    let mut experiment = None;
    let mut model = None;
    let mut model_sha256 = None;
    let mut vocabulary = None;
    let mut mode = None;

    let mut ready_handshake = false;

    while let Some(argument) = arguments.next() {
        match argument.to_str() {
            Some("--experiment") => {
                let value =
                    next_value(&mut arguments, "missing --experiment value")?;

                set_once(&mut experiment, value, "duplicate --experiment")?;
            }

            Some("--model") => {
                let value =
                    next_value(&mut arguments, "missing --model value")?;

                set_once(&mut model, value, "duplicate --model")?;
            }

            Some("--model-sha256") => {
                let value =
                    next_value(&mut arguments, "missing --model-sha256 value")?;

                set_once(&mut model_sha256, value, "duplicate --model-sha256")?;
            }

            Some("--vocabulary") => {
                let value =
                    next_value(&mut arguments, "missing --vocabulary value")?;

                set_once(&mut vocabulary, value, "duplicate --vocabulary")?;
            }

            Some("--mode") => {
                let value = next_value(&mut arguments, "missing --mode value")?;

                set_once(&mut mode, value, "duplicate --mode")?;
            }

            Some("--ready-handshake") => {
                if ready_handshake {
                    return Err(BenchmarkError::Usage(
                        "duplicate --ready-handshake",
                    ));
                }

                ready_handshake = true;
            }

            Some("--help" | "--version") => {
                return Err(BenchmarkError::Usage(
                    "informational commands must be used alone",
                ));
            }

            _ => {
                return Err(BenchmarkError::Usage(
                    "unknown command-line argument",
                ));
            }
        }
    }

    let experiment = required(experiment, "--experiment is required")?;

    let experiment = parse_experiment(&experiment)?;

    if !experiment_enabled(experiment) {
        return Err(BenchmarkError::Usage(
            "experiment is not enabled in this benchmark build",
        ));
    }

    let model = required(model, "--model is required")?;

    let digest = required(model_sha256, "--model-sha256 is required")?;

    let digest = digest.to_str().ok_or(BenchmarkError::Usage(
        "model SHA-256 must be valid ASCII hexadecimal",
    ))?;

    let mode = required(mode, "--mode is required")?;

    let mode = parse_mode(&mode)?;

    if mode == ExecutionMode::Probe && ready_handshake {
        return Err(BenchmarkError::Usage(
            "--ready-handshake applies only to ndjson mode",
        ));
    }

    let engine_config = EngineConfig::from_hex(
        experiment,
        PathBuf::from(model),
        digest,
        vocabulary.map(PathBuf::from),
    )?;

    Ok(Command::Run(RunOptions {
        engine_config,
        mode,
        ready_handshake,
    }))
}

// ================================================================
// Argument Validation Helpers
// ================================================================

/// Ensures that an informational command is used independently.
fn require_no_remaining<I>(mut arguments: I) -> BenchmarkResult<()>
where
    I: Iterator<Item = OsString>,
{
    if arguments.next().is_some() {
        return Err(BenchmarkError::Usage(
            "informational commands must be used alone",
        ));
    }

    Ok(())
}

/// Reads the next required argument value.
///
/// Values beginning with two hyphens are rejected to avoid
/// interpreting another option as a missing value.
///
/// A filesystem path beginning with two hyphens can instead be
/// supplied using an explicit relative or absolute path.
fn next_value<I>(
    arguments: &mut I,
    message: &'static str,
) -> BenchmarkResult<OsString>
where
    I: Iterator<Item = OsString>,
{
    let value = arguments.next().ok_or(BenchmarkError::Usage(message))?;

    if value.is_empty()
        || value.to_str().is_some_and(|text| text.starts_with("--"))
    {
        return Err(BenchmarkError::Usage(message));
    }

    Ok(value)
}

/// Assigns an option while rejecting duplicate occurrences.
fn set_once<T>(
    destination: &mut Option<T>,
    value: T,
    message: &'static str,
) -> BenchmarkResult<()> {
    if destination.is_some() {
        return Err(BenchmarkError::Usage(message));
    }

    *destination = Some(value);

    Ok(())
}

/// Extracts a mandatory argument.
fn required<T>(value: Option<T>, message: &'static str) -> BenchmarkResult<T> {
    value.ok_or(BenchmarkError::Usage(message))
}

/// Parses an exact canonical experiment identifier.
fn parse_experiment(value: &OsString) -> BenchmarkResult<ExperimentId> {
    let value = value.to_str().ok_or(BenchmarkError::Usage(
        "experiment identifier must be valid UTF-8",
    ))?;

    ExperimentId::ALL
        .into_iter()
        .find(|&experiment| experiment_name(experiment) == value)
        .ok_or(BenchmarkError::Usage("experiment must be E01 through E10"))
}

/// Parses an exact supported execution mode.
fn parse_mode(value: &OsString) -> BenchmarkResult<ExecutionMode> {
    match value.to_str() {
        Some("ndjson") => Ok(ExecutionMode::Ndjson),
        Some("probe") => Ok(ExecutionMode::Probe),

        _ => Err(BenchmarkError::Usage("mode must be ndjson or probe")),
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(values: &[&str]) -> BenchmarkResult<Command> {
        parse_args(values.iter().copied().map(OsString::from))
    }

    #[test]
    fn help_is_available_without_model_configuration() {
        assert!(matches!(parse(&["--help"]), Ok(Command::Help),));
    }

    #[test]
    fn version_is_available_without_model_configuration() {
        assert!(matches!(parse(&["--version"]), Ok(Command::Version),));
    }

    #[test]
    fn empty_invocation_is_rejected() {
        assert!(parse(&[]).unwrap_err().is_usage());
    }

    #[test]
    fn unknown_arguments_are_rejected() {
        assert!(parse(&["--unknown"]).unwrap_err().is_usage());
    }

    #[test]
    fn informational_commands_must_be_used_alone() {
        for values in [
            ["--help", "--version"],
            ["--version", "--help"],
            ["--help", "--model"],
        ] {
            assert!(parse(&values).is_err());
        }
    }

    #[test]
    fn missing_option_values_are_rejected() {
        for option in [
            "--experiment",
            "--model",
            "--model-sha256",
            "--vocabulary",
            "--mode",
        ] {
            assert!(parse(&[option]).unwrap_err().is_usage(),);
        }
    }

    #[test]
    fn another_option_cannot_replace_a_missing_value() {
        assert!(parse(&["--model", "--mode", "ndjson"]).is_err(),);
    }

    #[test]
    fn empty_option_values_are_rejected() {
        assert!(parse(&["--model", ""]).is_err());
    }

    #[test]
    fn duplicate_value_options_are_rejected() {
        for option in [
            "--experiment",
            "--model",
            "--model-sha256",
            "--vocabulary",
            "--mode",
        ] {
            let result = parse(&[option, "first", option, "second"]);

            assert!(matches!(result, Err(BenchmarkError::Usage(_)),));
        }
    }

    #[test]
    fn duplicate_handshake_is_rejected() {
        assert!(parse(&["--ready-handshake", "--ready-handshake",]).is_err());
    }

    #[test]
    fn canonical_experiment_identifiers_round_trip() {
        for experiment in ExperimentId::ALL {
            let value = OsString::from(experiment_name(experiment));

            assert_eq!(parse_experiment(&value).unwrap(), experiment,);
        }
    }

    #[test]
    fn noncanonical_experiment_identifiers_are_rejected() {
        for value in ["E00", "E11", "E1", "e01", "01", " E01", "E01 "] {
            assert!(parse_experiment(&OsString::from(value),).is_err(),);
        }
    }

    #[test]
    fn execution_modes_have_stable_names() {
        assert_eq!(ExecutionMode::Ndjson.as_str(), "ndjson",);

        assert_eq!(ExecutionMode::Probe.as_str(), "probe",);
    }

    #[test]
    fn invalid_modes_are_rejected() {
        for value in ["NDJSON", "json", "test", ""] {
            assert!(parse_mode(&OsString::from(value)).is_err(),);
        }
    }

    #[test]
    fn enabled_experiments_preserve_canonical_order() {
        let expected: Vec<_> = ExperimentId::ALL
            .into_iter()
            .filter(|&id| experiment_enabled(id))
            .collect();

        assert_eq!(enabled_experiments().collect::<Vec<_>>(), expected,);
    }

    #[cfg(feature = "all")]
    #[test]
    fn complete_build_enables_all_ten_candidates() {
        assert_eq!(enabled_experiments().count(), 10);
    }

    #[cfg(feature = "e01")]
    fn e01_arguments() -> Vec<OsString> {
        [
            "--experiment",
            "E01",
            "--model",
            "fixtures/model.bin",
            "--model-sha256",
            concat!(
                "abababababababababababababababab",
                "abababababababababababababababab",
            ),
            "--mode",
            "ndjson",
        ]
        .into_iter()
        .map(OsString::from)
        .collect()
    }

    #[cfg(feature = "e01")]
    #[test]
    fn numerical_configuration_is_constructed_without_io() {
        let command = parse_args(e01_arguments()).unwrap();

        let Command::Run(options) = command else {
            panic!("expected execution command");
        };

        assert_eq!(options.engine_config.experiment(), ExperimentId::E01,);

        assert_eq!(options.engine_config.artifact_digest(), &[0xab; 32],);

        assert_eq!(options.mode, ExecutionMode::Ndjson,);

        assert!(!options.ready_handshake);

        assert!(options.engine_config.vocabulary_path().is_none(),);
    }

    #[cfg(feature = "e01")]
    #[test]
    fn optional_handshake_is_preserved() {
        let mut arguments = e01_arguments();

        arguments.push(OsString::from("--ready-handshake"));

        let Command::Run(options) = parse_args(arguments).unwrap() else {
            panic!("expected execution command");
        };

        assert!(options.ready_handshake);
    }

    #[cfg(feature = "e01")]
    #[test]
    fn probe_mode_requires_no_handshake_flag() {
        let mut arguments = e01_arguments();

        arguments[7] = OsString::from("probe");

        let Command::Run(options) = parse_args(arguments).unwrap() else {
            panic!("expected execution command");
        };

        assert_eq!(options.mode, ExecutionMode::Probe,);

        assert!(!options.ready_handshake);
    }

    #[cfg(feature = "e01")]
    #[test]
    fn probe_rejects_redundant_handshake_flag() {
        let mut arguments = e01_arguments();

        arguments[7] = OsString::from("probe");

        arguments.push(OsString::from("--ready-handshake"));

        assert!(parse_args(arguments).is_err());
    }

    #[cfg(feature = "e01")]
    #[test]
    fn invalid_model_digest_is_rejected() {
        let mut arguments = e01_arguments();

        arguments[5] = OsString::from("invalid");

        assert!(matches!(
            parse_args(arguments),
            Err(BenchmarkError::Configuration(_)),
        ));
    }

    #[cfg(feature = "e01")]
    #[test]
    fn numerical_model_rejects_vocabulary() {
        let mut arguments = e01_arguments();

        arguments.extend(
            ["--vocabulary", "fixtures/vocabulary.json"]
                .into_iter()
                .map(OsString::from),
        );

        assert!(parse_args(arguments).is_err());
    }

    #[cfg(all(unix, feature = "e01"))]
    #[test]
    fn non_utf8_model_paths_are_preserved() {
        use std::os::unix::ffi::OsStringExt;

        let mut arguments = e01_arguments();

        let path = OsString::from_vec(vec![b'm', b'o', b'd', b'e', b'l', 0xff]);

        arguments[3] = path.clone();

        let Command::Run(options) = parse_args(arguments).unwrap() else {
            panic!("expected execution command");
        };

        assert_eq!(
            options.engine_config.artifact_path(),
            std::path::Path::new(&path),
        );
    }

    #[cfg(feature = "e10")]
    #[test]
    fn cnn_requires_a_vocabulary_path() {
        let digest = "ab".repeat(32);

        let result = parse(&[
            "--experiment",
            "E10",
            "--model",
            "model.bin",
            "--model-sha256",
            &digest,
            "--mode",
            "ndjson",
        ]);

        assert!(matches!(result, Err(BenchmarkError::Configuration(_)),));
    }

    #[cfg(feature = "e10")]
    #[test]
    fn cnn_preserves_vocabulary_configuration() {
        let digest = "ab".repeat(32);

        let Command::Run(options) = parse(&[
            "--experiment",
            "E10",
            "--model",
            "model.bin",
            "--model-sha256",
            &digest,
            "--vocabulary",
            "vocabulary.json",
            "--mode",
            "ndjson",
        ])
        .unwrap() else {
            panic!("expected execution command");
        };

        assert_eq!(
            options.engine_config.vocabulary_path(),
            Some(std::path::Path::new("vocabulary.json")),
        );
    }

    #[cfg(all(feature = "e07", not(feature = "e01")))]
    #[test]
    fn isolated_hybrid_rejects_constituent_experiment() {
        assert!(experiment_enabled(ExperimentId::E07));
        assert!(!experiment_enabled(ExperimentId::E01));

        let digest = "ab".repeat(32);

        assert!(
            parse(&[
                "--experiment",
                "E01",
                "--model",
                "model.bin",
                "--model-sha256",
                &digest,
                "--mode",
                "ndjson",
            ])
            .is_err()
        );
    }
}
