//! Aivora Feature Extractor — canonical numerical feature extraction.
//!
#![doc = include_str!("../../README.md")]

#![forbid(unsafe_code)]

use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use serde::{Deserialize, Serialize};

use aivora_extractor::{exact_fingerprint, valid_request_id};

const PROTOCOL_ID: &str = "FEATURES-01";
const PROTOCOL_VERSION: u32 = 1;

const MAX_REQUEST_BYTES: usize = 1024 * 1024;
const MAX_RESPONSE_BYTES: usize = 8 * 1024;

const LEXICAL_FEATURE_COUNT: usize = 11;
const STRUCTURAL_FEATURE_COUNT: usize = 11;

const FEATURE_COUNT: usize = LEXICAL_FEATURE_COUNT + STRUCTURAL_FEATURE_COUNT;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct FeatureRequest {
    version: u32,
    operation: String,
    id: String,
    code1: String,
    code2: String,
}

#[derive(Debug, Serialize)]
struct FeatureResponse {
    protocol: &'static str,
    version: u32,
    operation: &'static str,
    id: Option<String>,
    valid: bool,
    code1_sha256: Option<String>,
    code2_sha256: Option<String>,
    features: Option<[f64; FEATURE_COUNT]>,
    error_code: Option<&'static str>,
}

impl FeatureResponse {
    fn failure(id: Option<String>, error_code: &'static str) -> Self {
        Self {
            protocol: PROTOCOL_ID,
            version: PROTOCOL_VERSION,
            operation: "features",
            id,
            valid: false,
            code1_sha256: None,
            code2_sha256: None,
            features: None,
            error_code: Some(error_code),
        }
    }
}

fn compute_pair(
    code1: &str,
    code2: &str,
) -> Result<[f64; FEATURE_COUNT], &'static str> {
    let lexical = aivora_lexical::extract_features(code1, code2)
        .map_err(|_| "lexical_extraction_failed")?;

    let structural = aivora_ast::extract_features(code1, code2)
        .map_err(|_| "structural_extraction_failed")?;

    let mut values = [0.0_f64; FEATURE_COUNT];

    values[..LEXICAL_FEATURE_COUNT]
        .copy_from_slice(lexical.as_array().as_slice());

    values[LEXICAL_FEATURE_COUNT..]
        .copy_from_slice(structural.as_array().as_slice());

    if values
        .iter()
        .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
    {
        return Err("invalid_feature_value");
    }

    Ok(values)
}

fn process_record(record: &[u8]) -> FeatureResponse {
    if record.len() > MAX_REQUEST_BYTES {
        return FeatureResponse::failure(None, "request_too_large");
    }

    let request: FeatureRequest = match serde_json::from_slice(record) {
        Ok(request) => request,
        Err(_) => {
            return FeatureResponse::failure(None, "invalid_request");
        }
    };

    if !valid_request_id(&request.id) {
        return FeatureResponse::failure(None, "invalid_id");
    }

    let id = Some(request.id);

    if request.version != PROTOCOL_VERSION {
        return FeatureResponse::failure(id, "unsupported_version");
    }

    if request.operation != "features" {
        return FeatureResponse::failure(id, "unsupported_operation");
    }

    if request.code1.len() > aivora_lexer::MAX_SOURCE_BYTES
        || request.code2.len() > aivora_lexer::MAX_SOURCE_BYTES
    {
        return FeatureResponse::failure(id, "source_too_large");
    }

    let features = match compute_pair(&request.code1, &request.code2) {
        Ok(features) => features,
        Err(error_code) => {
            return FeatureResponse::failure(id, error_code);
        }
    };

    FeatureResponse {
        protocol: PROTOCOL_ID,
        version: PROTOCOL_VERSION,
        operation: "features",
        id,
        valid: true,
        code1_sha256: Some(exact_fingerprint(&request.code1)),
        code2_sha256: Some(exact_fingerprint(&request.code2)),
        features: Some(features),
        error_code: None,
    }
}

fn read_record(
    reader: &mut impl BufRead,
    record: &mut Vec<u8>,
) -> io::Result<Option<bool>> {
    record.clear();

    let mut seen = false;
    let mut oversized = false;

    loop {
        let available = reader.fill_buf()?;

        if available.is_empty() {
            return Ok(if seen { Some(oversized) } else { None });
        }

        seen = true;

        let newline = available.iter().position(|&byte| byte == b'\n');

        let count = newline.unwrap_or(available.len());

        if !oversized {
            if count > MAX_REQUEST_BYTES - record.len() {
                oversized = true;
                record.clear();
            } else {
                record.extend_from_slice(&available[..count]);
            }
        }

        reader.consume(count + usize::from(newline.is_some()));

        if newline.is_some() {
            return Ok(Some(oversized));
        }
    }
}

fn write_response(
    writer: &mut impl Write,
    response: &FeatureResponse,
) -> io::Result<()> {
    let encoded = serde_json::to_vec(response).map_err(io::Error::other)?;

    if encoded.len() > MAX_RESPONSE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Feature response exceeds transport limit",
        ));
    }

    writer.write_all(&encoded)?;
    writer.write_all(b"\n")?;
    writer.flush()
}

fn serve(reader: &mut impl BufRead, writer: &mut impl Write) -> io::Result<()> {
    let mut record = Vec::with_capacity(MAX_REQUEST_BYTES);

    while let Some(oversized) = read_record(reader, &mut record)? {
        let response = if oversized {
            FeatureResponse::failure(None, "request_too_large")
        } else {
            process_record(&record)
        };

        write_response(writer, &response)?;
    }

    Ok(())
}

fn main() -> ExitCode {
    let mut reader = io::stdin().lock();

    let mut writer = io::BufWriter::new(io::stdout().lock());

    match serve(&mut reader, &mut writer) {
        Ok(()) => ExitCode::SUCCESS,
        Err(_) => {
            eprintln!("Feature extractor transport failure");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use serde_json::json;

    fn request(code1: &str, code2: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "version": 1,
            "operation": "features",
            "id": "fixture-001",
            "code1": code1,
            "code2": code2,
        }))
        .unwrap()
    }

    #[test]
    fn feature_count_is_correct() {
        let features = compute_pair("x = 1", "y = 2").unwrap();

        assert_eq!(features.len(), 22);
    }

    #[test]
    fn features_are_finite_and_bounded() {
        let features =
            compute_pair("x = 1", "for i in range(10):\n    print(i)").unwrap();

        for value in features {
            assert!(value.is_finite());
            assert!((0.0..=1.0).contains(&value));
        }
    }

    #[test]
    fn lexical_order_matches_library() {
        let a = "x = 1";
        let b = "y = 2";

        let actual = compute_pair(a, b).unwrap();

        let expected = aivora_lexical::extract_features(a, b).unwrap();

        assert_eq!(&actual[..11], expected.as_array().as_slice(),);
    }

    #[test]
    fn structural_order_matches_library() {
        let a = "x = 1";
        let b = "if True:\n    x = 2";

        let actual = compute_pair(a, b).unwrap();

        let expected = aivora_ast::extract_features(a, b).unwrap();

        assert_eq!(&actual[11..], expected.as_array().as_slice(),);
    }

    #[test]
    fn pair_features_are_symmetric() {
        let a = "x = 1";
        let b = "if True:\n    y = 2";

        let first = compute_pair(a, b).unwrap();
        let second = compute_pair(b, a).unwrap();

        for (x, y) in first.iter().zip(second.iter()) {
            assert!((x - y).abs() <= 1e-12);
        }
    }

    #[test]
    fn repeated_extraction_is_deterministic() {
        let first = compute_pair("x = 1", "y = 2").unwrap();

        let second = compute_pair("x = 1", "y = 2").unwrap();

        assert_eq!(first, second);
    }

    #[test]
    fn successful_request_has_correlation_id() {
        let response = process_record(&request("x = 1", "y = 2"));

        assert!(response.valid);

        assert_eq!(response.id.as_deref(), Some("fixture-001"),);

        assert_eq!(response.protocol, PROTOCOL_ID,);

        assert!(response.error_code.is_none());
    }

    #[test]
    fn response_preserves_source_fingerprints() {
        let response = process_record(&request("x = 1", "y = 2"));

        assert_eq!(response.code1_sha256, Some(exact_fingerprint("x = 1")),);

        assert_eq!(response.code2_sha256, Some(exact_fingerprint("y = 2")),);
    }

    #[test]
    fn invalid_syntax_returns_failure() {
        let response = process_record(&request("x = 1", "def broken("));

        assert!(!response.valid);
        assert!(response.features.is_none());

        assert_eq!(response.error_code, Some("structural_extraction_failed"),);
    }

    #[test]
    fn malformed_request_is_rejected() {
        let response = process_record(b"{invalid");

        assert!(!response.valid);

        assert_eq!(response.error_code, Some("invalid_request"),);
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let record = serde_json::to_vec(&json!({
            "version": 1,
            "operation": "features",
            "id": "fixture",
            "code1": "x = 1",
            "code2": "y = 2",
            "unknown": true,
        }))
        .unwrap();

        let response = process_record(&record);

        assert!(!response.valid);

        assert_eq!(response.error_code, Some("invalid_request"),);
    }

    #[test]
    fn unsupported_version_is_rejected() {
        let record = serde_json::to_vec(&json!({
            "version": 2,
            "operation": "features",
            "id": "fixture",
            "code1": "x = 1",
            "code2": "y = 2",
        }))
        .unwrap();

        let response = process_record(&record);

        assert_eq!(response.error_code, Some("unsupported_version"),);
    }

    #[test]
    fn unsupported_operation_is_rejected() {
        let record = serde_json::to_vec(&json!({
            "version": 1,
            "operation": "unknown",
            "id": "fixture",
            "code1": "x = 1",
            "code2": "y = 2",
        }))
        .unwrap();

        let response = process_record(&record);

        assert_eq!(response.error_code, Some("unsupported_operation"),);
    }

    #[test]
    fn oversized_source_is_rejected() {
        let source = "x".repeat(aivora_lexer::MAX_SOURCE_BYTES + 1);

        let response = process_record(&request(&source, "x = 1"));

        assert_eq!(response.error_code, Some("source_too_large"),);
    }

    #[test]
    fn oversized_request_is_rejected() {
        let record = vec![b'x'; MAX_REQUEST_BYTES + 1];

        let response = process_record(&record);

        assert_eq!(response.error_code, Some("request_too_large"),);
    }

    #[test]
    fn stream_recovers_after_invalid_request() {
        let mut input = b"{invalid\n".to_vec();

        input.extend_from_slice(&request("x = 1", "y = 2"));

        input.push(b'\n');

        let mut reader = io::Cursor::new(input);

        let mut output = Vec::new();

        serve(&mut reader, &mut output).unwrap();

        let content = String::from_utf8(output).unwrap();

        let responses: Vec<serde_json::Value> = content
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();

        assert_eq!(responses.len(), 2);
        assert_eq!(responses[0]["valid"], false);
        assert_eq!(responses[1]["valid"], true);
    }

    #[test]
    fn stream_recovers_after_oversized_request() {
        let mut input = vec![b'x'; MAX_REQUEST_BYTES + 1];

        input.push(b'\n');

        input.extend_from_slice(&request("x = 1", "y = 2"));

        input.push(b'\n');

        let mut reader = io::Cursor::new(input);

        let mut output = Vec::new();

        serve(&mut reader, &mut output).unwrap();

        let content = String::from_utf8(output).unwrap();

        let responses: Vec<serde_json::Value> = content
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();

        assert_eq!(responses.len(), 2);

        assert_eq!(responses[0]["error_code"], "request_too_large",);

        assert_eq!(responses[1]["valid"], true);
    }

    #[test]
    fn stream_accepts_final_unterminated_record() {
        let input = request("x = 1", "y = 2");

        let mut reader = io::Cursor::new(input);

        let mut output = Vec::new();

        serve(&mut reader, &mut output).unwrap();

        let response: serde_json::Value =
            serde_json::from_slice(&output).unwrap();

        assert_eq!(response["valid"], true);
    }

    #[test]
    fn empty_stream_produces_no_output() {
        let mut reader = io::Cursor::new(Vec::<u8>::new());

        let mut output = Vec::new();

        serve(&mut reader, &mut output).unwrap();

        assert!(output.is_empty());
    }
}
