#![forbid(unsafe_code)]
#![deny(missing_docs)]
#![doc = "Bounded JSONL adapter for canonical sequence representations."]

use aivora_representation::{EncodedSequence, Vocabulary, decode_digest};
use serde::Deserialize;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::error::Error;
use std::io::{self, BufRead, Read, Write};

const PROTOCOL: &str = "AIVORA-SEQUENCES-01";
const VERSION: u32 = 1;
const MAX_REQUEST_BYTES: usize = 512 * 1024;
const MAX_SOURCE_BYTES: usize = 65_536;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Request {
    version: u32,
    operation: String,
    id: String,
    source: String,
}

fn failure(id: Option<&str>, code: &str) -> Value {
    json!({
        "protocol": PROTOCOL,
        "version": VERSION,
        "operation": "encode",
        "id": id,
        "valid": false,
        "source_sha256": null,
        "vocabulary_digest": null,
        "ids": null,
        "window_mask": null,
        "original_tokens": null,
        "retained_tokens": null,
        "truncated": null,
        "unknown_tokens": null,
        "error_code": code
    })
}

fn process(bytes: &[u8], vocabulary: &Vocabulary) -> Value {
    let first = bytes
        .iter()
        .copied()
        .find(|byte| !byte.is_ascii_whitespace());

    if first != Some(b'{') {
        return failure(None, "invalid_request");
    }

    let request: Request = match serde_json::from_slice(bytes) {
        Ok(request) => request,
        Err(_) => return failure(None, "invalid_request"),
    };

    let id = request.id.as_str();

    if id.is_empty()
        || id.len() > 128
        || !id.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.')
        })
    {
        return failure(None, "invalid_request_id");
    }

    if request.version != VERSION {
        return failure(Some(id), "unsupported_version");
    }

    if request.operation != "encode" {
        return failure(Some(id), "unsupported_operation");
    }

    if request.source.is_empty() {
        return failure(Some(id), "empty_source");
    }

    if request.source.len() > MAX_SOURCE_BYTES {
        return failure(Some(id), "source_too_large");
    }

    let sequence =
        match EncodedSequence::from_source(&request.source, vocabulary) {
            Ok(sequence) => sequence,
            Err(_) => {
                return failure(Some(id), "sequence_encoding_failed");
            }
        };

    if sequence.validate_against(vocabulary).is_err() {
        return failure(Some(id), "sequence_validation_failed");
    }

    if sequence.original_count() == 0 {
        return failure(Some(id), "empty_sequence");
    }

    let mask = sequence.window_mask();

    json!({
        "protocol": PROTOCOL,
        "version": VERSION,
        "operation": "encode",
        "id": id,
        "valid": true,
        "source_sha256": format!(
            "{:x}",
            Sha256::digest(request.source.as_bytes())
        ),
        "vocabulary_digest": sequence.vocabulary_digest_hex(),
        "ids": sequence.as_slice(),
        "window_mask": mask.as_slice(),
        "original_tokens": sequence.original_count(),
        "retained_tokens": sequence.retained_count(),
        "truncated": sequence.is_truncated(),
        "unknown_tokens": sequence.unknown_count(),
        "error_code": null
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let arguments: Vec<String> = std::env::args().collect();

    if arguments.len() != 3 {
        return Err("usage: aivora-sequence-extractor VOCABULARY DIGEST".into());
    }

    let digest = decode_digest(&arguments[2])?;

    let vocabulary = Vocabulary::load_verified(&arguments[1], &digest)?;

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

        let response = process(&record, &vocabulary);

        serde_json::to_writer(&mut output, &response)?;
        output.write_all(b"\n")?;
        output.flush()?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aivora_representation::TokenFrequency;

    fn vocabulary() -> Vocabulary {
        Vocabulary::from_frequencies([
            TokenFrequency::try_new(b"IDENT".to_vec(), 100).unwrap(),
            TokenFrequency::try_new(b"NUMBER".to_vec(), 50).unwrap(),
            TokenFrequency::try_new(b"=".to_vec(), 25).unwrap(),
        ])
        .unwrap()
    }

    fn encode(source: &str) -> Value {
        let request = json!({
            "version": 1,
            "operation": "encode",
            "id": "test-1",
            "source": source
        });

        process(&serde_json::to_vec(&request).unwrap(), &vocabulary())
    }

    #[test]
    fn minimum_valid_window() {
        let response = encode("x = 1");

        assert_eq!(response["valid"], true);
        assert_eq!(response["original_tokens"], 3);

        let ids = response["ids"].as_array().unwrap();
        let mask = response["window_mask"].as_array().unwrap();

        assert_eq!(ids.len(), 1024);
        assert_eq!(mask.len(), 1022);

        assert_eq!(ids[0], 2);
        assert_eq!(ids[1], 4);
        assert_eq!(ids[2], 3);

        assert!(ids[3..].iter().all(|value| *value == 0));

        assert_eq!(mask[0], true);
        assert!(mask[1..].iter().all(|value| *value == false));
    }

    #[test]
    fn unknown_is_valid() {
        let response = encode("x + 1");

        assert_eq!(response["valid"], true);
        assert_eq!(response["ids"][1], 1);
        assert_eq!(response["unknown_tokens"], 1);
        assert_eq!(response["window_mask"][0], true);
    }

    #[test]
    fn short_sequence_has_no_valid_window() {
        let response = encode("x");

        assert_eq!(response["valid"], true);

        assert!(
            response["window_mask"]
                .as_array()
                .unwrap()
                .iter()
                .all(|value| *value == false)
        );
    }

    #[test]
    fn normalized_truncation_boundary() {
        let mut tokens: Vec<&[u8]> = vec![b"IDENT"; 512];

        tokens.push(b"+");
        tokens.extend(vec![b"NUMBER".as_slice(); 512]);

        let sequence =
            EncodedSequence::from_normalized_tokens(&tokens, &vocabulary())
                .unwrap();

        assert_eq!(sequence.original_count(), 1025);
        assert_eq!(sequence.retained_count(), 1024);
        assert!(sequence.is_truncated());
        assert_eq!(sequence.unknown_count(), 0);

        assert!(sequence.as_slice()[..512].iter().all(|id| *id == 2));

        assert!(sequence.as_slice()[512..].iter().all(|id| *id == 3));

        let mask = sequence.window_mask();

        assert!(!mask[510]);
        assert!(!mask[511]);

        assert_eq!(mask.iter().filter(|valid| **valid).count(), 1020);
    }

    #[test]
    fn array_request_rejected() {
        let response = process(b"[]", &vocabulary());

        assert_eq!(response["valid"], false);
        assert_eq!(response["error_code"], "invalid_request");
    }

    #[test]
    fn empty_source_rejected() {
        let response = encode("");

        assert_eq!(response["valid"], false);
        assert_eq!(response["error_code"], "empty_source");
    }
}
