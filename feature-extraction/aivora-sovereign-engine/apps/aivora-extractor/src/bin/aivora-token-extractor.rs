//! Aivora Token Extractor — native lexical token extraction.
//!
#![doc = include_str!("../../README.md")]

#![forbid(unsafe_code)]

use std::io::{self, BufRead, Write};
use std::process::ExitCode;

use serde::{Deserialize, Serialize};

use aivora_extractor::{
    exact_fingerprint, normalized_fingerprint, valid_request_id,
};

const PROTOCOL_ID: &str = "TOKENS-01";
const PROTOCOL_VERSION: u32 = 1;

const MAX_REQUEST_BYTES: usize = 512 * 1024;
const MAX_RESPONSE_BYTES: usize = 2 * 1024 * 1024;

const HEX: &[u8; 16] = b"0123456789abcdef";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct TokenRequest {
    version: u32,
    operation: String,
    id: String,
    source: String,
}

#[derive(Debug, Serialize)]
struct TokenResponse {
    protocol: &'static str,
    version: u32,
    operation: &'static str,
    id: Option<String>,
    valid: bool,
    byte_count: usize,
    token_count: Option<usize>,
    exact_sha256: Option<String>,
    normalized_sha256: Option<String>,
    tokens_hex: Option<Vec<String>>,
    error_code: Option<&'static str>,
}

impl TokenResponse {
    fn failure(id: Option<String>, error_code: &'static str) -> Self {
        Self {
            protocol: PROTOCOL_ID,
            version: PROTOCOL_VERSION,
            operation: "tokens",
            id,
            valid: false,
            byte_count: 0,
            token_count: None,
            exact_sha256: None,
            normalized_sha256: None,
            tokens_hex: None,
            error_code: Some(error_code),
        }
    }
}

fn encode_hex(bytes: &[u8]) -> String {
    let mut result = String::with_capacity(bytes.len() * 2);

    for &byte in bytes {
        result.push(char::from(HEX[(byte >> 4) as usize]));
        result.push(char::from(HEX[(byte & 15) as usize]));
    }

    result
}

fn process_record(record: &[u8]) -> TokenResponse {
    if record.len() > MAX_REQUEST_BYTES {
        return TokenResponse::failure(None, "request_too_large");
    }

    let request: TokenRequest = match serde_json::from_slice(record) {
        Ok(request) => request,
        Err(_) => {
            return TokenResponse::failure(None, "invalid_request");
        }
    };

    if !valid_request_id(&request.id) {
        return TokenResponse::failure(None, "invalid_id");
    }

    let id = Some(request.id);

    if request.version != PROTOCOL_VERSION {
        return TokenResponse::failure(id, "unsupported_version");
    }

    if request.operation != "tokens" {
        return TokenResponse::failure(id, "unsupported_operation");
    }

    let representation = match aivora_lexer::tokenize(&request.source) {
        Ok(representation) => representation,
        Err(error) => {
            return TokenResponse::failure(id, error.code());
        }
    };

    if representation.is_empty() {
        return TokenResponse::failure(id, "empty_tokens");
    }

    let tokens: Vec<String> =
        representation.normalized_tokens().map(encode_hex).collect();

    TokenResponse {
        protocol: PROTOCOL_ID,
        version: PROTOCOL_VERSION,
        operation: "tokens",
        id,
        valid: true,
        byte_count: request.source.len(),
        token_count: Some(representation.token_count()),
        exact_sha256: Some(exact_fingerprint(&request.source)),
        normalized_sha256: Some(normalized_fingerprint(&representation)),
        tokens_hex: Some(tokens),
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
    response: &TokenResponse,
) -> io::Result<()> {
    let encoded = serde_json::to_vec(response).map_err(io::Error::other)?;

    if encoded.len() > MAX_RESPONSE_BYTES {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "Token response exceeds transport limit",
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
            TokenResponse::failure(None, "request_too_large")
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
            eprintln!("Token extractor transport failure");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use serde_json::json;

    fn request(source: &str) -> Vec<u8> {
        serde_json::to_vec(&json!({
            "version": 1,
            "operation": "tokens",
            "id": "fixture",
            "source": source,
        }))
        .unwrap()
    }

    #[test]
    fn hexadecimal_encoding_is_correct() {
        assert_eq!(encode_hex(&[0, 15, 16, 255]), "000f10ff",);
    }

    #[test]
    fn canonical_tokens_are_preserved() {
        let response = process_record(&request("x = 1"));

        assert!(response.valid);
        assert_eq!(response.token_count, Some(3));

        let expected = vec![
            encode_hex(b"IDENT"),
            encode_hex(b"="),
            encode_hex(b"NUMBER"),
        ];

        assert_eq!(response.tokens_hex, Some(expected));
    }

    #[test]
    fn normalized_fingerprint_matches_auditor() {
        let source = "def f(x):\n    return x + 1";

        let response = process_record(&request(source));

        let expected = aivora_extractor::audit_lexical(source).unwrap();

        assert_eq!(
            response.normalized_sha256,
            Some(expected.normalized_sha256),
        );

        assert_eq!(response.exact_sha256, Some(expected.exact_sha256),);

        assert_eq!(response.token_count, Some(expected.token_count),);
    }

    #[test]
    fn renamed_sources_share_normalized_tokens() {
        let first = process_record(&request("x = 1"));

        let second = process_record(&request("y = 2"));

        assert_eq!(first.tokens_hex, second.tokens_hex,);

        assert_eq!(first.normalized_sha256, second.normalized_sha256,);

        assert_ne!(first.exact_sha256, second.exact_sha256,);
    }

    #[test]
    fn unicode_source_preserves_audit_identity() {
        let source = "café = '日本語'";

        let response = process_record(&request(source));

        assert!(response.valid);

        assert_eq!(response.byte_count, source.len(),);

        assert_eq!(response.exact_sha256, Some(exact_fingerprint(source)),);
    }

    #[test]
    fn empty_source_is_rejected() {
        let response = process_record(&request(""));

        assert!(!response.valid);

        assert_eq!(response.error_code, Some("empty_tokens"),);
    }

    #[test]
    fn oversized_source_is_rejected() {
        let source = "x".repeat(aivora_lexer::MAX_SOURCE_BYTES + 1);

        let response = process_record(&request(&source));

        assert_eq!(response.error_code, Some("source_too_large"),);
    }

    #[test]
    fn malformed_request_is_rejected() {
        let response = process_record(b"{invalid");

        assert_eq!(response.error_code, Some("invalid_request"),);
    }

    #[test]
    fn unsupported_operation_is_rejected() {
        let record = serde_json::to_vec(&json!({
            "version": 1,
            "operation": "audit",
            "id": "fixture",
            "source": "x = 1",
        }))
        .unwrap();

        assert_eq!(
            process_record(&record).error_code,
            Some("unsupported_operation"),
        );
    }

    #[test]
    fn oversized_request_is_rejected() {
        let record = vec![b'x'; MAX_REQUEST_BYTES + 1];

        assert_eq!(
            process_record(&record).error_code,
            Some("request_too_large"),
        );
    }

    #[test]
    fn extraction_is_deterministic() {
        let record = request("x = 1");

        let first = serde_json::to_vec(&process_record(&record)).unwrap();

        let second = serde_json::to_vec(&process_record(&record)).unwrap();

        assert_eq!(first, second);
    }

    #[test]
    fn complete_sequences_are_not_truncated() {
        let source = "x = 1\n".repeat(1000);

        let response = process_record(&request(&source));

        assert!(response.valid);
        assert_eq!(response.token_count, Some(3000));

        assert_eq!(response.tokens_hex.unwrap().len(), 3000,);
    }

    #[test]
    fn stream_recovers_after_invalid_request() {
        let mut input = b"{invalid\n".to_vec();

        input.extend_from_slice(&request("x = 1"));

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
    fn large_token_response_fits_transport() {
        let source = "+".repeat(aivora_lexer::MAX_SOURCE_BYTES);

        let response = process_record(&request(&source));

        assert!(response.valid);

        let mut output = Vec::new();

        write_response(&mut output, &response).unwrap();

        assert!(output.len() <= MAX_RESPONSE_BYTES + 1);
    }
}
