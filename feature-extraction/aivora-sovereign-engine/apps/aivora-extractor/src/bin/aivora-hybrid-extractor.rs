#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = "Experimental adapter for canonical G2 numerical parity validation."]

use aivora_representation::HybridInput;
use serde::Deserialize;
use serde_json::json;
use std::error::Error;
use std::io::{self, BufRead, Read, Write};

const MAX_REQUEST_BYTES: usize = 1024 * 1024;
const MAX_SOURCE_BYTES: usize = 65_536;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    id: String,
    code1: String,
    code2: String,
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    let mut record = Vec::new();

    loop {
        record.clear();

        let count = input
            .by_ref()
            .take((MAX_REQUEST_BYTES + 1) as u64)
            .read_until(b'\n', &mut record)?;

        if count == 0 {
            break;
        }

        if record.len() > MAX_REQUEST_BYTES || record.last() != Some(&b'\n') {
            return Err("invalid_record_boundary".into());
        }

        if record
            .iter()
            .copied()
            .find(|byte| !byte.is_ascii_whitespace())
            != Some(b'{')
        {
            return Err("invalid_request".into());
        }

        let request: Request = serde_json::from_slice(&record)?;

        if request.code1.is_empty()
            || request.code2.is_empty()
            || request.code1.len() > MAX_SOURCE_BYTES
            || request.code2.len() > MAX_SOURCE_BYTES
        {
            return Err("invalid_source_size".into());
        }

        let hybrid = HybridInput::from_sources(&request.code1, &request.code2)?;

        let features = hybrid.as_slice();

        if features.len() != 22
            || features
                .iter()
                .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err("invalid_features".into());
        }

        serde_json::to_writer(
            &mut output,
            &json!({
                "id": request.id,
                "features": features
            }),
        )?;

        output.write_all(b"\n")?;
        output.flush()?;
    }

    Ok(())
}
