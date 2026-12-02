//! Native command orchestration for the Aivora CLI.
//!
//! This module connects command-line configuration, local
//! source ingestion, verified native execution, and public
//! output presentation.
//!
//! # Execution Boundaries
//!
//! Comparison commands resolve deployment configuration,
//! acquire bounded source files, initialize a verified engine,
//! execute native inference, and publish the resulting report.
//!
//! Inspection commands initialize a verified engine without
//! performing source-pair prediction.
//!
//! Capability enumeration and informational commands require
//! neither artifact initialization nor source-file acquisition.
//!
//! # Numerical Integrity
//!
//! Mathematical representation extraction, inference, score
//! calculation, and classification remain the responsibility
//! of the canonical Aivora Engine.
//!
//! This module does not modify learned parameters, classification
//! thresholds, native scores, or binary decisions.
//!
//! # Output Ownership
//!
//! The caller supplies the output stream and terminal environment.
//! Command execution does not access global standard streams.
//!
//! This separation permits deterministic testing with in-memory
//! writers and controlled output environments.

use std::io::{self, Write};

use aivora_engine::Engine;

use crate::args::{Command, CompareOptions, InspectOptions, OutputOptions};
use crate::error::{CliError, CliResult};
use crate::input::SourceFiles;
use crate::output::{write_comparison, write_inspection, write_models};
use crate::{PROGRAM_NAME, PROGRAM_VERSION};

// ================================================================
// Application Documentation
// ================================================================

/// Public command-line documentation.
///
/// Informational output is deliberately independent of model
/// initialization, production deployment availability, and
/// terminal color capabilities.
pub const HELP: &str = "\
AIVORA
Sovereign code intelligence

USAGE:
    aivora <COMMAND> [OPTIONS]

COMMANDS:
    compare <FIRST> <SECOND>
        Compare two local Python source files.

    inspect
        Initialize and verify a model, then display its metadata.

    models
        List explicitly compiled experimental candidates.

    help
        Display this documentation.

    version
        Display the executable version.

MODEL OPTIONS:
    --experiment <ID>
        Canonical experimental identity: E01 through E10.

    --model <PATH>
        Path to the native model artifact.

    --model-sha256 <DIGEST>
        Independently trusted model artifact SHA-256 digest.

    --vocabulary <PATH>
        Vocabulary document required by E10.
        Not accepted for numerical model configurations.

    Model options apply to compare and inspect only.
    Explicit model configuration must be supplied completely.

    When no explicit model options are supplied, the application
    uses its bundled deployment if one has been configured.

OUTPUT OPTIONS:
    --format <FORMAT>
        Output representation: human or json.
        Default: human.

    --color <POLICY>
        Terminal colors: auto, always, or never.
        Default: auto.

    Automatic colors require an appropriate interactive terminal.
    A nonempty NO_COLOR environment variable disables automatic
    colors. JSON output never contains terminal escape sequences.

INFORMATIONAL OPTIONS:
    --help, -h
        Display application documentation.

    --version, -V
        Display executable identity and version.

    Informational commands and options must be supplied alone.

ARGUMENT CONVENTIONS:
    Options may precede, follow, or appear between source paths.

    Use -- to terminate option parsing and preserve positional
    paths beginning with a hyphen.

    Use an explicit relative or absolute path when an option
    value begins with a hyphen.

    Quote filesystem paths containing spaces.

EXAMPLES:
    aivora --help

    aivora models

    aivora models --format json

    aivora compare first.py second.py

    aivora compare first.py second.py --format json

    aivora compare first.py second.py \\
        --experiment E01 \\
        --model models/E01.bin \\
        --model-sha256 EXPECTED_SHA256

    aivora inspect \\
        --experiment E10 \\
        --model models/E10.bin \\
        --model-sha256 EXPECTED_SHA256 \\
        --vocabulary models/vocabulary.json

SOURCE POLICY:
    Each source must be a regular file.

    Maximum source size: 65,536 bytes per fragment.

    Source contents are processed locally as data.
    Submitted source code is not executed.

    Native validation determines whether the source contents
    are acceptable for the selected model.

EXIT STATUS:
    0    Successful operation.
         Both similar and not-similar predictions are successful.

    1    Operational failure.

    2    Invalid command-line invocation.

INTERPRETATION:
    Similarity is not proof of plagiarism, authorship, intent,
    or academic misconduct.

    Model availability does not imply that a corresponding
    artifact is installed or verified.
";

// ================================================================
// Output Environment
// ================================================================

/// Caller-supplied terminal presentation environment.
///
/// This type separates command execution from operating-system
/// terminal detection and environment-variable access.
///
/// Tests and embedding applications can explicitly configure
/// the output environment without changing global process state.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct OutputContext {
    /// Whether automatic terminal coloring is appropriate.
    pub is_terminal: bool,

    /// Whether automatic colors are disabled by NO_COLOR.
    pub no_color: bool,
}

impl OutputContext {
    /// Constructs a presentation environment.
    #[must_use]
    pub const fn new(is_terminal: bool, no_color: bool) -> Self {
        Self {
            is_terminal,
            no_color,
        }
    }

    /// Resolves color behavior for the requested output options.
    ///
    /// JSON output remains free of terminal escape sequences.
    #[must_use]
    pub const fn use_color(self, options: OutputOptions) -> bool {
        options.use_color(self.is_terminal, self.no_color)
    }
}

// ================================================================
// Public Command Dispatch
// ================================================================

/// Executes one application command.
///
/// The supplied writer receives informational output, compiled
/// capability metadata, verified model metadata, or a successful
/// native comparison report.
///
/// This function does not write process diagnostics.
///
/// Operational errors are returned to the caller, which remains
/// responsible for diagnostic publication and exit status.
///
/// # Errors
///
/// Returns a typed application failure when deployment resolution,
/// source ingestion, artifact initialization, native prediction,
/// serialization, or output operations fail.
pub fn execute<W>(
    command: Command,
    writer: &mut W,
    context: OutputContext,
) -> CliResult<()>
where
    W: Write,
{
    match command {
        Command::Help => write_help(writer),

        Command::Version => write_version(writer),

        Command::Compare(options) => compare(options, writer, context),

        Command::Inspect(options) => inspect(options, writer, context),

        Command::Models(options) => models(options, writer, context),
    }
}

// ================================================================
// Native Source Comparison
// ================================================================

/// Performs one verified native source-code comparison.
///
/// Deployment configuration is resolved first so invalid model
/// options are rejected before source acquisition.
///
/// Source files are acquired before model initialization so
/// missing or oversized inputs do not require loading a model.
///
/// The initialized engine receives a borrowed source-pair view.
///
/// Native prediction output is preserved without modification.
///
/// # Errors
///
/// Returns a typed configuration, source-ingestion, initialization,
/// prediction, or output failure.
///
/// No successful prediction report is constructed when native
/// execution fails.
pub fn compare<W>(
    options: CompareOptions,
    writer: &mut W,
    context: OutputContext,
) -> CliResult<()>
where
    W: Write,
{
    let CompareOptions {
        first,
        second,
        model,
        output,
    } = options;

    // --------------------------------------------------------
    // Stage 1: Resolve complete deployment configuration
    // --------------------------------------------------------

    let deployment = model.resolve()?;

    // --------------------------------------------------------
    // Stage 2: Acquire bounded source-file contents
    // --------------------------------------------------------

    let sources = SourceFiles::load(&first, &second)?;

    // --------------------------------------------------------
    // Stage 3: Initialize and verify the native engine
    // --------------------------------------------------------

    let engine = Engine::load(deployment.into_engine_config())
        .map_err(CliError::Initialization)?;

    // --------------------------------------------------------
    // Stage 4: Execute canonical native prediction
    // --------------------------------------------------------

    let prediction = engine
        .predict(sources.as_pair())
        .map_err(CliError::Prediction)?;

    // --------------------------------------------------------
    // Stage 5: Publish the verified prediction
    // --------------------------------------------------------

    write_comparison(
        writer,
        &engine,
        &prediction,
        output.format,
        context.use_color(output),
    )
}

// ================================================================
// Verified Model Inspection
// ================================================================

/// Initializes and describes a verified native model.
///
/// Inspection uses the same artifact integrity and vocabulary
/// verification mechanism as source-code comparison.
///
/// No source fragments are acquired and no prediction is
/// performed.
///
/// # Errors
///
/// Returns a typed deployment, initialization, metadata, or
/// output failure.
pub fn inspect<W>(
    options: InspectOptions,
    writer: &mut W,
    context: OutputContext,
) -> CliResult<()>
where
    W: Write,
{
    let InspectOptions { model, output } = options;

    let deployment = model.resolve()?;

    let origin = deployment.origin();

    let engine = Engine::load(deployment.into_engine_config())
        .map_err(CliError::Initialization)?;

    write_inspection(
        writer,
        &engine,
        origin,
        output.format,
        context.use_color(output),
    )
}

// ================================================================
// Compiled Candidate Enumeration
// ================================================================

/// Publishes explicitly enabled experimental capabilities.
///
/// This operation performs no model loading, source acquisition,
/// filesystem inspection, or production candidate selection.
///
/// The reported candidates represent application-level Cargo
/// feature availability.
///
/// # Errors
///
/// Returns a typed serialization or output failure.
pub fn models<W>(
    options: OutputOptions,
    writer: &mut W,
    context: OutputContext,
) -> CliResult<()>
where
    W: Write,
{
    write_models(writer, options.format, context.use_color(options))
}

// ================================================================
// Informational Commands
// ================================================================

/// Publishes application command-line documentation.
///
/// This operation requires no model or source configuration.
///
/// # Errors
///
/// Returns an output error when the documentation cannot be
/// written or flushed.
pub fn write_help<W>(writer: &mut W) -> CliResult<()>
where
    W: Write,
{
    writer
        .write_all(HELP.as_bytes())
        .map_err(CliError::OutputIo)?;

    flush_output(writer)
}

/// Publishes the executable identity and package version.
///
/// The output contains exactly one newline-terminated line.
///
/// # Errors
///
/// Returns an output error when the version cannot be written
/// or flushed.
pub fn write_version<W>(writer: &mut W) -> CliResult<()>
where
    W: Write,
{
    writeln!(writer, "{PROGRAM_NAME} {PROGRAM_VERSION}",)
        .map_err(CliError::OutputIo)?;

    flush_output(writer)
}

// ================================================================
// Informational Output Completion
// ================================================================

fn flush_output<W>(writer: &mut W) -> CliResult<()>
where
    W: Write,
{
    loop {
        match writer.flush() {
            Ok(()) => return Ok(()),

            Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                continue;
            }

            Err(error) => {
                return Err(CliError::OutputIo(error));
            }
        }
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use std::ffi::OsString;
    use std::io::ErrorKind;
    use std::path::PathBuf;

    use serde_json::Value;

    use crate::args::{ColorChoice, OutputFormat, parse_args};
    use crate::config::{BUNDLED_DEPLOYMENT, ModelOptions};
    use crate::{
        EXIT_FAILURE, EXIT_USAGE, enabled_experiments, experiment_name,
    };

    // ============================================================
    // Deterministic Test Helpers
    // ============================================================

    fn parse(values: &[&str]) -> Command {
        parse_args(values.iter().copied().map(OsString::from)).unwrap()
    }

    fn execute_to_bytes(command: Command) -> CliResult<Vec<u8>> {
        let mut output = Vec::new();

        execute(command, &mut output, OutputContext::default())?;

        Ok(output)
    }

    fn explicit_options(model_path: PathBuf) -> ModelOptions {
        let experiment = enabled_experiments()
            .next()
            .expect("at least one candidate must be enabled");

        let vocabulary = if experiment == crate::ExperimentId::E10 {
            Some(PathBuf::from("fixture-vocabulary.json"))
        } else {
            None
        };

        ModelOptions {
            experiment: Some(experiment),
            model: Some(model_path),
            model_sha256: Some("ab".repeat(32)),
            vocabulary,
        }
    }

    // ============================================================
    // Output Environment
    // ============================================================

    #[test]
    fn default_context_disables_automatic_colors() {
        let context = OutputContext::default();

        assert!(!context.use_color(OutputOptions::default(),));
    }

    #[test]
    fn interactive_context_enables_automatic_colors() {
        let context = OutputContext::new(true, false);

        assert!(context.use_color(OutputOptions::default(),));
    }

    #[test]
    fn no_color_disables_automatic_colors() {
        let context = OutputContext::new(true, true);

        assert!(!context.use_color(OutputOptions::default(),));
    }

    #[test]
    fn explicit_color_overrides_automatic_environment() {
        let options = OutputOptions {
            format: OutputFormat::Human,
            color: ColorChoice::Always,
        };

        let context = OutputContext::new(false, true);

        assert!(context.use_color(options));
    }

    #[test]
    fn json_output_never_enables_colors() {
        let options = OutputOptions {
            format: OutputFormat::Json,
            color: ColorChoice::Always,
        };

        let context = OutputContext::new(true, false);

        assert!(!context.use_color(options));
    }

    // ============================================================
    // Informational Commands
    // ============================================================

    #[test]
    fn help_command_preserves_documentation() {
        let bytes = execute_to_bytes(Command::Help).unwrap();

        assert_eq!(bytes, HELP.as_bytes());
    }

    #[test]
    fn help_documents_all_public_commands() {
        for command in ["compare", "inspect", "models", "help", "version"] {
            assert!(HELP.contains(command), "undocumented command: {command}",);
        }
    }

    #[test]
    fn help_documents_all_supported_long_options() {
        for option in [
            "--experiment",
            "--model",
            "--model-sha256",
            "--vocabulary",
            "--format",
            "--color",
            "--help",
            "--version",
        ] {
            assert!(HELP.contains(option), "undocumented option: {option}",);
        }
    }

    #[test]
    fn help_documents_prediction_interpretation() {
        assert!(HELP.contains("Similarity is not proof of plagiarism",),);
    }

    #[test]
    fn help_documents_canonical_source_limit() {
        assert!(HELP.contains("65,536 bytes"));

        assert_eq!(aivora_engine::MAX_SOURCE_BYTES, 65_536,);
    }

    #[test]
    fn version_command_preserves_package_identity() {
        let bytes = execute_to_bytes(Command::Version).unwrap();

        let expected = format!("{PROGRAM_NAME} {PROGRAM_VERSION}\n",);

        assert_eq!(bytes, expected.as_bytes());
    }

    #[test]
    fn version_output_contains_exactly_one_line() {
        let bytes = execute_to_bytes(Command::Version).unwrap();

        assert!(bytes.ends_with(b"\n"));

        assert_eq!(bytes.iter().filter(|&&byte| byte == b'\n').count(), 1,);
    }

    // ============================================================
    // Compiled Candidate Enumeration
    // ============================================================

    #[test]
    fn models_command_requires_no_deployment() {
        let bytes = execute_to_bytes(parse(&["models"])).unwrap();

        let text = String::from_utf8(bytes).unwrap();

        assert!(text.contains("COMPILED MODELS"));

        assert!(
            text.contains("Availability does not imply an installed artifact",),
        );
    }

    #[test]
    fn structured_model_list_preserves_candidate_order() {
        let bytes =
            execute_to_bytes(parse(&["models", "--format", "json"])).unwrap();

        let value: Value = serde_json::from_slice(&bytes).unwrap();

        let actual: Vec<_> = value["models"]
            .as_array()
            .unwrap()
            .iter()
            .map(|model| model["experiment_id"].as_str().unwrap())
            .collect();

        let expected: Vec<_> =
            enabled_experiments().map(experiment_name).collect();

        assert_eq!(actual, expected);
    }

    #[test]
    fn structured_model_list_is_color_free() {
        let mut bytes = Vec::new();

        execute(
            Command::Models(OutputOptions {
                format: OutputFormat::Json,
                color: ColorChoice::Always,
            }),
            &mut bytes,
            OutputContext::new(true, false),
        )
        .unwrap();

        assert!(!bytes.contains(&0x1b));

        assert!(serde_json::from_slice::<Value>(&bytes).is_ok(),);
    }

    #[test]
    fn human_model_list_can_disable_colors() {
        let mut bytes = Vec::new();

        execute(
            parse(&["models", "--color", "never"]),
            &mut bytes,
            OutputContext::new(true, false),
        )
        .unwrap();

        assert!(!bytes.contains(&0x1b));
    }

    // ============================================================
    // Deployment Failure Boundaries
    // ============================================================

    #[test]
    fn comparison_rejects_incomplete_model_options_first() {
        let command = parse(&[
            "compare",
            "first.py",
            "second.py",
            "--model",
            "fixture.bin",
        ]);

        let mut bytes = Vec::new();

        let error =
            execute(command, &mut bytes, OutputContext::default()).unwrap_err();

        assert!(matches!(&error, CliError::IncompleteModelOptions,));

        assert_eq!(error.exit_code(), EXIT_USAGE);
        assert!(bytes.is_empty());
    }

    #[test]
    fn inspection_rejects_incomplete_model_options() {
        let command = parse(&["inspect", "--model-sha256", "fixture"]);

        let error = execute_to_bytes(command).unwrap_err();

        assert!(matches!(error, CliError::IncompleteModelOptions,));
    }

    #[test]
    fn absent_bundle_does_not_select_an_experimental_model() {
        if BUNDLED_DEPLOYMENT.is_none() {
            let error = execute_to_bytes(Command::Inspect(InspectOptions {
                model: ModelOptions::new(),
                output: OutputOptions::default(),
            }))
            .unwrap_err();

            assert!(matches!(error, CliError::BundleUnavailable,));
        }
    }

    // ============================================================
    // Source Acquisition Failure Boundaries
    // ============================================================

    #[test]
    fn comparison_rejects_directory_as_source_file() {
        let directory = std::env::temp_dir();

        let options = CompareOptions {
            first: directory.clone(),
            second: directory.clone(),
            model: explicit_options(directory.join("fixture-model.bin")),
            output: OutputOptions::default(),
        };

        let mut bytes = Vec::new();

        let error = execute(
            Command::Compare(options),
            &mut bytes,
            OutputContext::default(),
        )
        .unwrap_err();

        assert!(matches!(
            &error,
            CliError::SourceNotRegular {
                side: aivora_engine::SourceSide::First,
            },
        ));

        assert_eq!(error.exit_code(), EXIT_FAILURE);
        assert!(bytes.is_empty());
    }

    // ============================================================
    // Native Initialization Failure Boundaries
    // ============================================================

    #[test]
    fn inspection_cannot_verify_directory_as_artifact() {
        let options = InspectOptions {
            model: explicit_options(std::env::temp_dir()),
            output: OutputOptions::default(),
        };

        let mut bytes = Vec::new();

        let error = execute(
            Command::Inspect(options),
            &mut bytes,
            OutputContext::default(),
        )
        .unwrap_err();

        assert!(matches!(&error, CliError::Initialization(_),));

        assert_eq!(error.exit_code(), EXIT_FAILURE);

        // Initialization failures never produce a successful
        // artifact-verification report.
        assert!(bytes.is_empty());
    }

    // ============================================================
    // Output Failure Propagation
    // ============================================================

    struct BrokenWriter;

    impl Write for BrokenWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(ErrorKind::BrokenPipe))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn informational_output_failure_is_propagated() {
        for command in [Command::Help, Command::Version] {
            let error =
                execute(command, &mut BrokenWriter, OutputContext::default())
                    .unwrap_err();

            assert!(matches!(
                error,
                CliError::OutputIo(source)
                    if source.kind() == ErrorKind::BrokenPipe
            ));
        }
    }

    #[test]
    fn model_list_output_failure_is_propagated() {
        let error = execute(
            Command::Models(OutputOptions::default()),
            &mut BrokenWriter,
            OutputContext::default(),
        )
        .unwrap_err();

        assert!(matches!(error, CliError::OutputIo(_),));
    }

    #[derive(Default)]
    struct PartialWriter {
        bytes: Vec<u8>,
        flushed: bool,
    }

    impl Write for PartialWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            let count = buffer.len().min(3);

            self.bytes.extend_from_slice(&buffer[..count]);

            Ok(count)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flushed = true;

            Ok(())
        }
    }

    #[test]
    fn help_handles_partial_writes() {
        let mut writer = PartialWriter::default();

        write_help(&mut writer).unwrap();

        assert_eq!(writer.bytes, HELP.as_bytes());
        assert!(writer.flushed);
    }

    #[test]
    fn version_handles_partial_writes() {
        let mut writer = PartialWriter::default();

        write_version(&mut writer).unwrap();

        let expected = format!("{PROGRAM_NAME} {PROGRAM_VERSION}\n",);

        assert_eq!(writer.bytes, expected.as_bytes());
        assert!(writer.flushed);
    }

    struct InterruptedFlushWriter {
        bytes: Vec<u8>,
        interrupted: bool,
        flushed: bool,
    }

    impl Write for InterruptedFlushWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            self.bytes.extend_from_slice(buffer);

            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            if !self.interrupted {
                self.interrupted = true;

                return Err(io::Error::from(ErrorKind::Interrupted));
            }

            self.flushed = true;

            Ok(())
        }
    }

    #[test]
    fn interrupted_informational_flush_is_retried() {
        let mut writer = InterruptedFlushWriter {
            bytes: Vec::new(),
            interrupted: false,
            flushed: false,
        };

        write_help(&mut writer).unwrap();

        assert_eq!(writer.bytes, HELP.as_bytes());
        assert!(writer.interrupted);
        assert!(writer.flushed);
    }

    struct FailedFlushWriter;

    impl Write for FailedFlushWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::from(ErrorKind::BrokenPipe))
        }
    }

    #[test]
    fn failed_informational_flush_is_operational() {
        let error = write_version(&mut FailedFlushWriter).unwrap_err();

        assert_eq!(error.exit_code(), EXIT_FAILURE);

        assert!(matches!(error, CliError::OutputIo(_),));
    }
}
