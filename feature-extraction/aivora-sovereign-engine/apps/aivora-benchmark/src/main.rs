//! Native scientific benchmark executable.
//!
//! This binary provides the process boundary between external
//! scientific orchestration and the Aivora Sovereign Engine.
//!
//! The executable is responsible for:
//!
//! - Operating-system argument acquisition.
//! - Command selection.
//! - Verified native worker initialization.
//! - Standard-stream ownership.
//! - Process-level diagnostic reporting.
//! - Stable process exit status.
//!
//! Predictive execution, artifact verification, protocol handling,
//! and timing collection are delegated to the corresponding
//! application and engine modules.
//!
//! # Standard Streams
//!
//! During NDJSON execution:
//!
//! - Standard input receives protocol requests.
//! - Standard output contains protocol responses exclusively.
//! - Standard error contains process-level diagnostics.
//!
//! Human-readable diagnostics must never be written to the
//! NDJSON response stream.
//!
//! # Scientific Isolation
//!
//! The executable does not acquire datasets, train models,
//! optimize thresholds, aggregate predictive metrics, or select
//! experimental candidates.
//!
//! Dataset scheduling and scientific interpretation remain the
//! responsibility of the external orchestration framework.
//!
//! # Execution Policy
//!
//! Native worker execution is sequential.
//!
//! Process watchdogs, timeout recovery, resource measurement,
//! experimental ordering, and warmup scheduling are controlled
//! by the external scientific orchestrator.

#![forbid(unsafe_code)]

use std::env;
use std::io::{self, BufReader, BufWriter, Write};
use std::process::ExitCode;

use aivora_benchmark::args::{Command, ExecutionMode, parse_args};
use aivora_benchmark::error::{BenchmarkError, BenchmarkResult};
use aivora_benchmark::transport;
use aivora_benchmark::worker::Worker;

// ================================================================
// Process Metadata
// ================================================================

/// Canonical executable identity.
const PROGRAM_NAME: &str = "aivora-benchmark";

/// Package version recorded by Cargo at compilation time.
const PROGRAM_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Successful process completion.
const EXIT_SUCCESS: u8 = 0;

/// Operational process failure.
const EXIT_FAILURE: u8 = 1;

/// Invalid command-line invocation.
const EXIT_USAGE: u8 = 2;

/// Capacity of standard-input buffering.
///
/// Protocol frame-size enforcement is implemented separately
/// by the bounded transport reader.
const INPUT_BUFFER_BYTES: usize = 16 * 1024;

/// Capacity of standard-output buffering.
///
/// Protocol responses must be flushed individually by the
/// transport layer, regardless of this buffer capacity.
const OUTPUT_BUFFER_BYTES: usize = 16 * 1024;

// ================================================================
// Executable Documentation
// ================================================================

/// Human-readable command-line documentation.
///
/// Help output is available without model initialization.
const HELP: &str = "\
Aivora Native Benchmark

USAGE:
    aivora-benchmark [OPTIONS]

OPTIONS:
    --experiment <ID>
        Canonical experimental identity: E01 through E10.

    --model <PATH>
        Path to the canonical native model artifact.

    --model-sha256 <DIGEST>
        Independently trusted model artifact SHA-256 digest.

    --vocabulary <PATH>
        Canonical vocabulary document required by E10.
        Must not be supplied for numerical experiments.

    --mode <MODE>
        Execution mode: ndjson or probe.

    --ready-handshake
        Emit a readiness record after successful initialization.
        Intended for orchestrators supporting the handshake.

    --help
        Display this help information.

    --version
        Display the executable version.

MODES:
    ndjson
        Initialize a verified worker and process newline-delimited
        JSON requests sequentially through standard input.

    probe
        Initialize and verify the native worker, emit structured
        initialization metadata, and terminate.

EXAMPLES:
    aivora-benchmark --version

    aivora-benchmark \\
        --experiment E01 \\
        --model deployment-canonical-v2/E01.bin \\
        --model-sha256 EXPECTED_SHA256 \\
        --mode ndjson

    aivora-benchmark \\
        --experiment E10 \\
        --model deployment-canonical-v2/E10.bin \\
        --model-sha256 EXPECTED_SHA256 \\
        --vocabulary deployment-canonical-v2/vocabulary.json \\
        --mode ndjson \\
        --ready-handshake

STANDARD STREAMS:
    stdin     Protocol requests.
    stdout    Protocol responses or explicit command output.
    stderr    Process-level diagnostics.

EXIT STATUS:
    0         Successful process completion.
    1         Operational process failure.
    2         Invalid command-line invocation.

SCIENTIFIC POLICY:
    This executable performs native prediction and measurement.
    It does not train models, select candidates, or modify
    classification thresholds.
";

// ================================================================
// Process Entry Point
// ================================================================

/// Starts the native benchmark application.
///
/// Process termination is represented through [`ExitCode`] rather
/// than calling `std::process::exit` directly. This allows normal
/// Rust destruction and standard-stream cleanup.
fn main() -> ExitCode {
    let command = match parse_args(env::args_os().skip(1)) {
        Ok(command) => command,

        Err(error) => {
            report_error(&error);

            return ExitCode::from(EXIT_USAGE);
        }
    };

    match execute(command) {
        Ok(()) => ExitCode::from(EXIT_SUCCESS),

        Err(error) => {
            report_error(&error);

            ExitCode::from(EXIT_FAILURE)
        }
    }
}

// ================================================================
// Command Execution
// ================================================================

/// Executes one validated application command.
///
/// Standard-stream locks remain scoped to this operation.
///
/// The engine is initialized only for commands requiring
/// native predictive execution.
fn execute(command: Command) -> BenchmarkResult<()> {
    let stdout = io::stdout();

    let mut output =
        BufWriter::with_capacity(OUTPUT_BUFFER_BYTES, stdout.lock());

    match command {
        Command::Help => {
            write_help(&mut output)?;
        }

        Command::Version => {
            write_version(&mut output)?;
        }

        Command::Run(options) => {
            let worker = Worker::load(options.engine_config)?;

            match options.mode {
                ExecutionMode::Ndjson => {
                    let stdin = io::stdin();

                    let mut input = BufReader::with_capacity(
                        INPUT_BUFFER_BYTES,
                        stdin.lock(),
                    );

                    if options.ready_handshake {
                        transport::write_ready(&worker, &mut output)?;
                    }

                    transport::serve(&worker, &mut input, &mut output)?;
                }

                ExecutionMode::Probe => {
                    transport::write_probe(&worker, &mut output)?;
                }
            }
        }
    }

    output.flush().map_err(BenchmarkError::OutputIo)?;

    Ok(())
}

// ================================================================
// Informational Commands
// ================================================================

/// Writes command-line documentation.
///
/// This operation performs no model or vocabulary initialization.
fn write_help<W: Write>(output: &mut W) -> BenchmarkResult<()> {
    output
        .write_all(HELP.as_bytes())
        .map_err(BenchmarkError::OutputIo)
}

/// Writes canonical executable identity and package version.
fn write_version<W: Write>(output: &mut W) -> BenchmarkResult<()> {
    writeln!(output, "{PROGRAM_NAME} {PROGRAM_VERSION}",)
        .map_err(BenchmarkError::OutputIo)
}

// ================================================================
// Process Diagnostics
// ================================================================

/// Reports a process-level failure through standard error.
///
/// Standard output remains reserved for protocol records and
/// explicitly requested informational output.
///
/// A secondary diagnostic-write failure must not replace the
/// original process failure or cause another panic.
fn report_error(error: &BenchmarkError) {
    let stderr = io::stderr();

    let mut diagnostic = stderr.lock();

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

    // ============================================================
    // Process Identity
    // ============================================================

    #[test]
    fn executable_name_is_canonical() {
        assert_eq!(PROGRAM_NAME, "aivora-benchmark");
    }

    #[test]
    fn executable_version_is_not_empty() {
        assert!(!PROGRAM_VERSION.is_empty());
    }

    #[test]
    fn exit_status_values_are_stable() {
        assert_eq!(EXIT_SUCCESS, 0);
        assert_eq!(EXIT_FAILURE, 1);
        assert_eq!(EXIT_USAGE, 2);
    }

    #[test]
    fn input_buffer_capacity_is_positive() {
        let capacity = std::hint::black_box(INPUT_BUFFER_BYTES);

        assert!(capacity > 0);
    }

    #[test]
    fn output_buffer_capacity_is_positive() {
        let capacity = std::hint::black_box(OUTPUT_BUFFER_BYTES);

        assert!(capacity > 0);
    }

    // ============================================================
    // Help Documentation
    // ============================================================

    #[test]
    fn help_contains_required_arguments() {
        for argument in [
            "--experiment",
            "--model",
            "--model-sha256",
            "--vocabulary",
            "--mode",
            "--ready-handshake",
            "--help",
            "--version",
        ] {
            assert!(HELP.contains(argument), "missing help entry: {argument}",);
        }
    }

    #[test]
    fn help_contains_supported_modes() {
        assert!(HELP.contains("ndjson"));
        assert!(HELP.contains("probe"));
    }

    #[test]
    fn help_documents_standard_streams() {
        assert!(HELP.contains("stdin"));
        assert!(HELP.contains("stdout"));
        assert!(HELP.contains("stderr"));
    }

    #[test]
    fn help_documents_exit_statuses() {
        assert!(HELP.contains("EXIT STATUS"));
        assert!(HELP.contains("Successful process completion"));
        assert!(HELP.contains("Operational process failure"));
        assert!(HELP.contains("Invalid command-line invocation"));
    }

    #[test]
    fn help_output_preserves_documentation_bytes() {
        let mut output = Vec::new();

        write_help(&mut output).unwrap();

        assert_eq!(output, HELP.as_bytes());
    }

    // ============================================================
    // Version Output
    // ============================================================

    #[test]
    fn version_output_is_a_single_line() {
        let mut output = Vec::new();

        write_version(&mut output).unwrap();

        let text = String::from_utf8(output).unwrap();

        assert_eq!(text.lines().count(), 1);
        assert!(text.ends_with('\n'));
    }

    #[test]
    fn version_output_preserves_canonical_identity() {
        let mut output = Vec::new();

        write_version(&mut output).unwrap();

        let expected = format!("{PROGRAM_NAME} {PROGRAM_VERSION}\n",);

        assert_eq!(output, expected.as_bytes());
    }

    // ============================================================
    // Output Failure Propagation
    // ============================================================

    struct FailingWriter;

    impl Write for FailingWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(ErrorKind::BrokenPipe))
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::from(ErrorKind::BrokenPipe))
        }
    }

    #[test]
    fn help_output_failure_is_propagated() {
        let error = write_help(&mut FailingWriter).unwrap_err();

        match error {
            BenchmarkError::OutputIo(source) => {
                assert_eq!(source.kind(), ErrorKind::BrokenPipe,);
            }

            other => {
                panic!("unexpected output error: {other:?}");
            }
        }
    }

    #[test]
    fn version_output_failure_is_propagated() {
        let error = write_version(&mut FailingWriter).unwrap_err();

        match error {
            BenchmarkError::OutputIo(source) => {
                assert_eq!(source.kind(), ErrorKind::BrokenPipe,);
            }

            other => {
                panic!("unexpected output error: {other:?}");
            }
        }
    }

    // ============================================================
    // Partial Output Handling
    // ============================================================

    #[derive(Default)]
    struct PartialWriter {
        bytes: Vec<u8>,
    }

    impl Write for PartialWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            let count = buffer.len().min(3);

            self.bytes.extend_from_slice(&buffer[..count]);

            Ok(count)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn help_handles_partial_writes() {
        let mut output = PartialWriter::default();

        write_help(&mut output).unwrap();

        assert_eq!(output.bytes, HELP.as_bytes(),);
    }

    #[test]
    fn version_handles_partial_writes() {
        let mut output = PartialWriter::default();

        write_version(&mut output).unwrap();

        let expected = format!("{PROGRAM_NAME} {PROGRAM_VERSION}\n",);

        assert_eq!(output.bytes, expected.as_bytes(),);
    }
}
