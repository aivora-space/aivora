#![forbid(unsafe_code)]

use std::io::{self, BufWriter};
use std::process::ExitCode;

use aivora_extractor::serve;

fn main() -> ExitCode {
    let stdin = io::stdin();
    let stdout = io::stdout();

    let mut input = stdin.lock();
    let mut output = BufWriter::new(stdout.lock());

    match serve(&mut input, &mut output) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("Extractor transport failure: {error}");
            ExitCode::FAILURE
        }
    }
}
