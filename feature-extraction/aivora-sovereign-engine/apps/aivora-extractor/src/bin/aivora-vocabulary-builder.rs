#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = "Canonical vocabulary construction from training token frequencies."]

use aivora_representation::{TokenFrequency, Vocabulary, decode_hex};
use serde::Deserialize;
use std::error::Error;
use std::io::{self, Read, Write};

const MAX_INPUT_BYTES: u64 = 32 * 1024 * 1024;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Observation {
    token_hex: String,
    frequency: u64,
}

fn build(observations: Vec<Observation>) -> Result<Vocabulary, Box<dyn Error>> {
    let mut frequencies = Vec::new();

    for observation in observations {
        frequencies.push(TokenFrequency::try_new(
            decode_hex(&observation.token_hex)?,
            observation.frequency,
        )?);
    }

    Ok(Vocabulary::from_frequencies(frequencies)?)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut bytes = Vec::new();

    io::stdin()
        .lock()
        .take(MAX_INPUT_BYTES + 1)
        .read_to_end(&mut bytes)?;

    if bytes.len() as u64 > MAX_INPUT_BYTES {
        return Err("input_too_large".into());
    }

    let observations: Vec<Observation> = serde_json::from_slice(&bytes)?;

    let vocabulary = build(observations)?;

    let artifact = vocabulary.to_json_bytes()?;

    let restored =
        Vocabulary::from_verified_json_bytes(&artifact, vocabulary.digest())?;

    if restored != vocabulary {
        return Err("vocabulary_roundtrip_mismatch".into());
    }

    let mut output = io::stdout().lock();

    output.write_all(&artifact)?;
    output.write_all(b"\n")?;
    output.flush()?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn observation(token: &[u8], frequency: u64) -> Observation {
        Observation {
            token_hex: aivora_representation::encode_hex(token),
            frequency,
        }
    }

    #[test]
    fn deterministic_identifiers() {
        let vocabulary = build(vec![
            observation(b"NUMBER", 20),
            observation(b"IDENT", 100),
            observation(b"=", 20),
        ])
        .unwrap();

        assert_eq!(vocabulary.encode_token(b"IDENT"), 2);
        assert_eq!(vocabulary.encode_token(b"="), 3);
        assert_eq!(vocabulary.encode_token(b"NUMBER"), 4);
    }

    #[test]
    fn duplicate_frequency_aggregation() {
        let vocabulary =
            build(vec![observation(b"IDENT", 10), observation(b"IDENT", 15)])
                .unwrap();

        assert_eq!(vocabulary.len(), 1);
        assert_eq!(vocabulary.frequency(2), Some(25));
    }

    #[test]
    fn zero_frequency_rejected() {
        assert!(build(vec![observation(b"IDENT", 0)]).is_err());
    }

    #[test]
    fn malformed_hex_rejected() {
        assert!(
            build(vec![Observation {
                token_hex: "zz".into(),
                frequency: 10,
            }])
            .is_err()
        );
    }
}
