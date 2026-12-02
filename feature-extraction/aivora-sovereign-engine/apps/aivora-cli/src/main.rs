//! Native executable entry point for the Aivora CLI.
//!
//! This binary owns the operating-system process boundary.
//!
//! Application command parsing and execution are delegated to
//! the testable Aivora CLI library.
//!
//! # Process Responsibilities
//!
//! - Acquire operating-system arguments.
//! - Determine terminal presentation capabilities.
//! - Resolve automatic color preferences.
//! - Manage standard-output and standard-error streams.
//! - Dispatch validated application commands.
//! - Publish process-level diagnostics.
//! - Return stable process exit statuses.
//!
//! # Standard Streams
//!
//! Standard output is reserved for explicitly requested command
//! results, model metadata, and informational output.
//!
//! Standard error is reserved for operational diagnostics.
//!
//! Failed commands do not emit fabricated prediction results.
//! An output-stream failure may nevertheless leave partial bytes
//! in the receiving stream.
//!
//! # Native Execution
//!
//! Model initialization, source ingestion, representation
//! extraction, inference, and output construction belong to
//! the application library and canonical native engine.

#![forbid(unsafe_code)]

use std::env;
use std::ffi::{OsStr, OsString};
use std::io::{self, IsTerminal, Write};
use std::process::ExitCode;

use aivora_cli::commands::{OutputContext, execute};
use aivora_cli::{CliError, EXIT_SUCCESS, PROGRAM_NAME, parse_args};

// ================================================================
// Process Entry Point
// ================================================================

/// Starts the native Aivora command-line application.
///
/// Returning an [`ExitCode`] permits ordinary Rust destruction
/// and standard-stream cleanup.
///
/// Direct process termination is intentionally avoided.
fn main() -> ExitCode {
    let stdout = io::stdout();
    let stderr = io::stderr();

    let context = detect_output_context(stdout.is_terminal());

    let mut output = stdout.lock();
    let mut diagnostic = stderr.lock();

    let status = run(
        env::args_os().skip(1),
        &mut output,
        &mut diagnostic,
        context,
    );

    ExitCode::from(status)
}

// ================================================================
// Testable Process Execution
// ================================================================

/// Executes one application invocation.
///
/// The supplied arguments must exclude the executable path.
///
/// Output and diagnostic writers are independently supplied
/// so process behavior can be verified without accessing global
/// standard streams.
///
/// Both positive and negative successful predictions return
/// the same successful process exit status.
///
/// Operational and usage failures are classified through the
/// application error contract.
fn run<I, W, E>(
    arguments: I,
    output: &mut W,
    diagnostic: &mut E,
    context: OutputContext,
) -> u8
where
    I: IntoIterator<Item = OsString>,
    W: Write,
    E: Write,
{
    let result = parse_args(arguments)
        .and_then(|command| execute(command, output, context));

    match result {
        Ok(()) => EXIT_SUCCESS,

        Err(error) => {
            let status = error.exit_code();

            report_error(diagnostic, &error);

            status
        }
    }
}

// ================================================================
// Terminal Environment Detection
// ================================================================

/// Determines the automatic terminal presentation environment.
///
/// Environment variables retain their operating-system encoding.
///
/// A nonempty NO_COLOR value disables automatic colors.
///
/// TERM=dumb is treated as an unsuitable terminal environment.
///
/// Explicit color choices are resolved later by the application
/// output policy.
fn detect_output_context(is_terminal: bool) -> OutputContext {
    let no_color = env::var_os("NO_COLOR");
    let terminal = env::var_os("TERM");

    resolve_output_context(
        is_terminal,
        no_color.as_deref(),
        terminal.as_deref(),
    )
}

/// Resolves terminal preferences without reading global state.
///
/// This pure function permits deterministic testing of the
/// automatic color policy without mutating environment variables.
fn resolve_output_context(
    is_terminal: bool,
    no_color: Option<&OsStr>,
    terminal: Option<&OsStr>,
) -> OutputContext {
    let no_color = no_color.is_some_and(|value| !value.is_empty());

    let terminal_is_dumb = terminal == Some(OsStr::new("dumb"));

    OutputContext::new(is_terminal && !terminal_is_dumb, no_color)
}

// ================================================================
// Process Diagnostic Publication
// ================================================================

/// Publishes one application-level failure diagnostic.
///
/// The original error classification determines the process
/// exit status.
///
/// Secondary diagnostic-stream failures must not replace that
/// classification or cause another panic.
///
/// Diagnostic output does not include original source contents,
/// filesystem paths, or arbitrary upstream error messages by
/// default.
fn report_error<W>(diagnostic: &mut W, error: &CliError)
where
    W: Write,
{
    let _ = writeln!(diagnostic, "{PROGRAM_NAME}: {error}",);

    let _ = diagnostic.flush();
}

// ================================================================
// Entry-Point Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::ErrorKind;

    use serde_json::Value;

    use aivora_cli::{EXIT_FAILURE, EXIT_USAGE, PROGRAM_VERSION};

    use aivora_cli::config::BUNDLED_DEPLOYMENT;

    // ============================================================
    // Deterministic Invocation Fixture
    // ============================================================

    fn invoke(
        arguments: &[&str],
        context: OutputContext,
    ) -> (u8, Vec<u8>, Vec<u8>) {
        let mut output = Vec::new();
        let mut diagnostic = Vec::new();

        let status = run(
            arguments.iter().copied().map(OsString::from),
            &mut output,
            &mut diagnostic,
            context,
        );

        (status, output, diagnostic)
    }

    // ============================================================
    // Informational Commands
    // ============================================================

    #[test]
    fn help_returns_success_without_diagnostics() {
        let (status, output, diagnostic) =
            invoke(&["--help"], OutputContext::default());

        assert_eq!(status, EXIT_SUCCESS);

        assert_eq!(output, aivora_cli::commands::HELP.as_bytes(),);

        assert!(diagnostic.is_empty());
    }

    #[test]
    fn version_returns_success_without_diagnostics() {
        let (status, output, diagnostic) =
            invoke(&["--version"], OutputContext::default());

        assert_eq!(status, EXIT_SUCCESS);

        let expected = format!("{PROGRAM_NAME} {PROGRAM_VERSION}\n",);

        assert_eq!(output, expected.as_bytes());
        assert!(diagnostic.is_empty());
    }

    #[test]
    fn informational_aliases_preserve_success_status() {
        for arguments in [["help"], ["-h"], ["version"], ["-V"]] {
            let (status, output, diagnostic) =
                invoke(&arguments, OutputContext::default());

            assert_eq!(status, EXIT_SUCCESS);
            assert!(!output.is_empty());
            assert!(diagnostic.is_empty());
        }
    }

    // ============================================================
    // Invalid Invocation
    // ============================================================

    #[test]
    fn missing_command_returns_usage_status() {
        let (status, output, diagnostic) =
            invoke(&[], OutputContext::default());

        assert_eq!(status, EXIT_USAGE);
        assert!(output.is_empty());

        let text = String::from_utf8(diagnostic).unwrap();

        assert!(text.starts_with("aivora: CLI_USAGE:"));
    }

    #[test]
    fn unknown_command_returns_usage_status() {
        let (status, output, diagnostic) =
            invoke(&["unknown-command"], OutputContext::default());

        assert_eq!(status, EXIT_USAGE);
        assert!(output.is_empty());
        assert!(!diagnostic.is_empty());
    }

    #[test]
    fn invalid_comparison_returns_usage_status() {
        let (status, output, diagnostic) =
            invoke(&["compare", "first.py"], OutputContext::default());

        assert_eq!(status, EXIT_USAGE);
        assert!(output.is_empty());
        assert!(!diagnostic.is_empty());
    }

    #[test]
    fn incomplete_model_configuration_returns_usage_status() {
        let (status, output, diagnostic) = invoke(
            &["inspect", "--model", "fixture.bin"],
            OutputContext::default(),
        );

        assert_eq!(status, EXIT_USAGE);
        assert!(output.is_empty());

        let text = String::from_utf8(diagnostic).unwrap();

        assert!(text.contains("CLI_INCOMPLETE_MODEL_OPTIONS",),);
    }

    #[test]
    fn absent_bundle_returns_usage_without_fake_prediction() {
        if BUNDLED_DEPLOYMENT.is_none() {
            let (status, output, diagnostic) = invoke(
                &["compare", "first.py", "second.py"],
                OutputContext::default(),
            );

            assert_eq!(status, EXIT_USAGE);
            assert!(output.is_empty());

            let text = String::from_utf8(diagnostic).unwrap();

            assert!(text.contains("CLI_BUNDLE_UNAVAILABLE",));
        }
    }

    // ============================================================
    // Machine-Readable Output
    // ============================================================

    #[test]
    fn model_list_returns_valid_json_without_diagnostics() {
        let (status, output, diagnostic) = invoke(
            &["models", "--format", "json"],
            OutputContext::new(true, false),
        );

        assert_eq!(status, EXIT_SUCCESS);
        assert!(diagnostic.is_empty());

        assert!(!output.contains(&0x1b));

        let value: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(value["schema_version"], aivora_cli::OUTPUT_SCHEMA_VERSION,);

        assert_eq!(
            value["models"].as_array().unwrap().len(),
            aivora_cli::enabled_experiment_count(),
        );
    }

    #[test]
    fn invalid_json_invocation_reports_only_to_stderr() {
        let (status, output, diagnostic) = invoke(
            &["models", "--format", "json", "--color", "always"],
            OutputContext::default(),
        );

        assert_eq!(status, EXIT_USAGE);
        assert!(output.is_empty());
        assert!(!diagnostic.is_empty());
    }

    // ============================================================
    // Terminal Preferences
    // ============================================================

    #[test]
    fn automatic_color_accepts_interactive_terminal() {
        let context = resolve_output_context(
            true,
            None,
            Some(OsStr::new("xterm-256color")),
        );

        assert!(context.is_terminal);
        assert!(!context.no_color);
    }

    #[test]
    fn redirected_output_disables_automatic_colors() {
        let context = resolve_output_context(
            false,
            None,
            Some(OsStr::new("xterm-256color")),
        );

        assert!(!context.is_terminal);
    }

    #[test]
    fn dumb_terminal_disables_automatic_colors() {
        let context =
            resolve_output_context(true, None, Some(OsStr::new("dumb")));

        assert!(!context.is_terminal);
    }

    #[test]
    fn nonempty_no_color_disables_automatic_colors() {
        for value in ["1", "true", "0", " "] {
            let context =
                resolve_output_context(true, Some(OsStr::new(value)), None);

            assert!(context.no_color);
        }
    }

    #[test]
    fn empty_no_color_does_not_disable_colors() {
        let context = resolve_output_context(true, Some(OsStr::new("")), None);

        assert!(!context.no_color);
    }

    #[test]
    fn missing_terminal_variable_is_not_dumb_terminal() {
        let context = resolve_output_context(true, None, None);

        assert!(context.is_terminal);
    }

    #[test]
    fn explicit_no_color_option_disables_terminal_escapes() {
        let (status, output, diagnostic) = invoke(
            &["models", "--color", "never"],
            OutputContext::new(true, false),
        );

        assert_eq!(status, EXIT_SUCCESS);
        assert!(!output.contains(&0x1b));
        assert!(diagnostic.is_empty());
    }

    #[test]
    fn forced_color_enables_terminal_escapes() {
        let (status, output, diagnostic) = invoke(
            &["models", "--color", "always"],
            OutputContext::new(false, true),
        );

        assert_eq!(status, EXIT_SUCCESS);
        assert!(output.contains(&0x1b));
        assert!(diagnostic.is_empty());
    }

    // ============================================================
    // Stream Failure Handling
    // ============================================================

    struct BrokenWriter;

    impl Write for BrokenWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(ErrorKind::BrokenPipe))
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::from(ErrorKind::BrokenPipe))
        }
    }

    #[test]
    fn failed_stdout_returns_operational_status() {
        let mut diagnostic = Vec::new();

        let status = run(
            [OsString::from("--version")],
            &mut BrokenWriter,
            &mut diagnostic,
            OutputContext::default(),
        );

        assert_eq!(status, EXIT_FAILURE);

        let text = String::from_utf8(diagnostic).unwrap();

        assert!(text.contains("CLI_OUTPUT_IO"));
    }

    #[test]
    fn failed_stderr_preserves_original_usage_status() {
        let mut output = Vec::new();

        let status = run(
            [OsString::from("unknown-command")],
            &mut output,
            &mut BrokenWriter,
            OutputContext::default(),
        );

        assert_eq!(status, EXIT_USAGE);
        assert!(output.is_empty());
    }

    #[test]
    fn failed_stdout_and_stderr_preserve_operational_status() {
        let status = run(
            [OsString::from("--version")],
            &mut BrokenWriter,
            &mut BrokenWriter,
            OutputContext::default(),
        );

        assert_eq!(status, EXIT_FAILURE);
    }

    #[test]
    fn diagnostics_do_not_expose_upstream_private_paths() {
        let error = CliError::ExecutableIo(io::Error::new(
            ErrorKind::NotFound,
            "/private/confidential/application",
        ));

        let mut diagnostic = Vec::new();

        report_error(&mut diagnostic, &error);

        let text = String::from_utf8(diagnostic).unwrap();

        assert!(text.contains("CLI_EXECUTABLE_IO"));
        assert!(!text.contains("confidential"));
        assert!(text.ends_with('\n'));
    }
}
