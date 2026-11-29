use std::io::{BufReader, Cursor};

use aivora_extractor::{
    AuditResponse, ErrorCode, MAX_REQUEST_BYTES, MAX_RESPONSE_BYTES, serve,
};

use serde_json::json;

fn request(id: &str, source: &str) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "version": 1,
        "operation": "audit",
        "id": id,
        "source": source,
    }))
    .unwrap()
}

fn execute(input: &[u8]) -> Vec<AuditResponse> {
    let mut reader = BufReader::with_capacity(97, Cursor::new(input));

    let mut output = Vec::new();

    serve(&mut reader, &mut output).unwrap();

    if output.is_empty() {
        return Vec::new();
    }

    assert_eq!(output.last(), Some(&b'\n'));

    output
        .strip_suffix(&[10])
        .unwrap()
        .split(|&byte| byte == 10)
        .map(|line| {
            assert!(line.len() <= MAX_RESPONSE_BYTES);
            serde_json::from_slice(line).unwrap()
        })
        .collect()
}

#[test]
fn empty_stream() {
    assert!(execute(b"").is_empty());
}

#[test]
fn single_valid_request() {
    let mut input = request("first", "x = 1");
    input.push(b'\n');

    let responses = execute(&input);

    assert_eq!(responses.len(), 1);
    assert!(responses[0].valid);
    assert_eq!(responses[0].id.as_deref(), Some("first"));
    assert_eq!(responses[0].token_count, Some(3));
}

#[test]
fn multiple_requests_preserve_order() {
    let mut input = Vec::new();

    for id in ["first", "second", "third"] {
        input.extend(request(id, "pass"));
        input.push(b'\n');
    }

    let responses = execute(&input);

    assert_eq!(responses.len(), 3);

    for (response, id) in responses.iter().zip(["first", "second", "third"]) {
        assert!(response.valid);
        assert_eq!(response.id.as_deref(), Some(id));
    }
}

#[test]
fn malformed_record_recovery() {
    let mut input = b"{broken\n".to_vec();

    input.extend(request("valid", "pass"));
    input.push(b'\n');

    let responses = execute(&input);

    assert_eq!(responses.len(), 2);
    assert_eq!(responses[0].error_code, Some(ErrorCode::InvalidRequest));
    assert!(responses[1].valid);
}

#[test]
fn incompatible_source_recovery() {
    let mut input = request("invalid", "def broken(");
    input.push(b'\n');

    input.extend(request("valid", "pass"));
    input.push(b'\n');

    let responses = execute(&input);

    assert_eq!(responses.len(), 2);
    assert_eq!(responses[0].error_code, Some(ErrorCode::InvalidSyntax));
    assert!(responses[1].valid);
}

#[test]
fn oversized_record_recovery() {
    let mut input = vec![b'x'; MAX_REQUEST_BYTES + 1];

    input.push(b'\n');
    input.extend(request("valid", "pass"));
    input.push(b'\n');

    let responses = execute(&input);

    assert_eq!(responses.len(), 2);
    assert_eq!(responses[0].error_code, Some(ErrorCode::RequestTooLarge));
    assert!(responses[1].valid);
}

#[test]
fn exact_transport_boundary() {
    let mut input = request("boundary", "pass");

    input.resize(MAX_REQUEST_BYTES, b' ');
    input.push(b'\n');

    let responses = execute(&input);

    assert_eq!(responses.len(), 1);
    assert!(responses[0].valid);
}

#[test]
fn final_record_without_newline() {
    let responses = execute(&request("final", "pass"));

    assert_eq!(responses.len(), 1);
    assert!(responses[0].valid);
}

#[test]
fn oversized_final_record() {
    let input = vec![b'x'; MAX_REQUEST_BYTES + 1];

    let responses = execute(&input);

    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0].error_code, Some(ErrorCode::RequestTooLarge));
}

#[test]
fn blank_record_rejected() {
    let responses = execute(b"\n");

    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0].error_code, Some(ErrorCode::InvalidRequest));
}

#[test]
fn crlf_transport_supported() {
    let mut input = request("crlf", "x = 1\r\n");
    input.extend_from_slice(b"\r\n");

    let responses = execute(&input);

    assert_eq!(responses.len(), 1);
    assert!(responses[0].valid);
    assert_eq!(responses[0].byte_count, 7);
}

#[test]
fn array_request_rejected() {
    let input = br#"[1,"audit","example","pass"]"#;

    let responses = execute(input);

    assert_eq!(responses.len(), 1);
    assert_eq!(responses[0].error_code, Some(ErrorCode::InvalidRequest));
}
