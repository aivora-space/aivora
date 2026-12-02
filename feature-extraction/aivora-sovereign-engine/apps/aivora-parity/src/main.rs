//! Command-line entry point for native parity verification.
//!
//! The executable processes one binary request per invocation.
//! Model loading occurs before request execution.
//!
//! Standard output is reserved for successful binary responses.
//! Diagnostic messages are written to standard error.

#![forbid(unsafe_code)]

use std::env;
use std::ffi::OsString;
use std::io::{self, BufReader, Write};
use std::path::Path;
use std::process::ExitCode;

use aivora_inference::ExperimentId;

use aivora_parity::{ParityError, ParityResult, ParitySession, parse_sha256};

use aivora_parity::protocol::experiment_from_number;

const USAGE: &str = "\
Usage:
  aivora-parity <artifact> <sha256> <EID> [vocabulary.json]

Arguments:
  artifact          Canonical AIVORAML model artifact
  sha256            Trusted complete-file SHA-256 digest
  EID               Expected experiment identifier E01-E10
  vocabulary.json   Required for E10; prohibited otherwise

Options:
  -h, --help        Display this help message
  -V, --version     Display the application version

Transport:
  stdin             One AIVPAR01 binary request
  stdout            One AIVRES01 binary response
  stderr            Diagnostic messages

Exit status:
  0                 Successful request execution
  1                 Runtime or protocol failure
  2                 Invalid command-line arguments
";

fn parse_experiment(value: &str) -> ParityResult<ExperimentId> {
    let bytes = value.as_bytes();

    if bytes.len() != 3
        || bytes[0] != b'E'
        || !bytes[1].is_ascii_digit()
        || !bytes[2].is_ascii_digit()
    {
        return Err(ParityError::Usage(
            "Expected experiment identifier E01-E10",
        ));
    }

    let number = (bytes[1] - b'0') * 10 + (bytes[2] - b'0');

    experiment_from_number(number).map_err(|_| {
        ParityError::Usage("Expected experiment identifier E01-E10")
    })
}

fn execute(arguments: &[OsString]) -> ParityResult<()> {
    if !(3..=4).contains(&arguments.len()) {
        return Err(ParityError::Usage(
            "Expected three or four positional arguments",
        ));
    }

    let artifact_path = Path::new(&arguments[0]);

    let digest_text = arguments[1].to_str().ok_or(ParityError::Usage(
        "SHA-256 argument must contain ASCII text",
    ))?;

    let experiment_text = arguments[2].to_str().ok_or(ParityError::Usage(
        "Experiment argument must contain ASCII text",
    ))?;

    let digest = parse_sha256(digest_text).map_err(|_| {
        ParityError::Usage("Expected a 64-character hexadecimal SHA-256")
    })?;

    let experiment = parse_experiment(experiment_text)?;

    let vocabulary_path = arguments.get(3).map(Path::new);

    let session = ParitySession::load(
        artifact_path,
        &digest,
        experiment,
        vocabulary_path,
    )?;

    let stdin = io::stdin();
    let stdout = io::stdout();

    let mut input = BufReader::new(stdin.lock());

    let mut output = stdout.lock();

    session.run(&mut input, &mut output)
}

fn run() -> ParityResult<()> {
    let arguments: Vec<OsString> = env::args_os().skip(1).collect();

    if arguments.len() == 1 {
        match arguments[0].to_str() {
            Some("-h" | "--help") => {
                let mut output = io::stdout().lock();

                output.write_all(USAGE.as_bytes())?;

                output.flush()?;

                return Ok(());
            }

            Some("-V" | "--version") => {
                let mut output = io::stdout().lock();

                writeln!(
                    output,
                    "aivora-parity {}",
                    env!("CARGO_PKG_VERSION"),
                )?;

                output.flush()?;

                return Ok(());
            }

            _ => {}
        }
    }

    execute(&arguments)
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,

        Err(error) => {
            let invalid_usage = matches!(&error, ParityError::Usage(_),);

            let mut stderr = io::stderr().lock();

            let _ = writeln!(stderr, "{error}");

            if invalid_usage {
                let _ = writeln!(stderr, "\n{USAGE}",);

                ExitCode::from(2)
            } else {
                ExitCode::FAILURE
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accepts_every_experiment_identifier() {
        for (index, expected) in ExperimentId::ALL.iter().enumerate() {
            let name = format!("E{:02}", index + 1,);

            assert_eq!(parse_experiment(&name).unwrap(), *expected,);
        }
    }

    #[test]
    fn rejects_out_of_range_experiment_identifiers() {
        for value in ["E00", "E11", "E99"] {
            assert!(parse_experiment(value).is_err());
        }
    }

    #[test]
    fn rejects_noncanonical_experiment_names() {
        for value in ["", "E1", "e01", "E001", "E+1", "01", " E01", "E01 "] {
            assert!(parse_experiment(value).is_err());
        }
    }
}
