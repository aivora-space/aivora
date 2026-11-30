use std::io::Write;
use std::process::{Command, Stdio};

use aivora_extractor::{AuditResponse, ErrorCode, MAX_RESPONSE_BYTES};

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
    let mut child = Command::new(env!("CARGO_BIN_EXE_aivora-extractor"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    child.stdin.take().unwrap().write_all(input).unwrap();

    let output = child.wait_with_output().unwrap();

    assert!(output.status.success());
    assert!(output.stderr.is_empty());

    if output.stdout.is_empty() {
        return Vec::new();
    }

    output
        .stdout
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
fn executable_empty_input() {
    assert!(execute(b"").is_empty());
}

#[test]
fn executable_known_fingerprints() {
    let mut input = request("assignment", "x = 1");
    input.push(10);

    let responses = execute(&input);

    assert_eq!(responses.len(), 1);

    let response = &responses[0];

    assert!(response.valid);
    assert_eq!(response.token_count, Some(3));
    assert_eq!(response.ast_node_count, Some(4));
    assert_eq!(response.ast_max_depth, Some(2));

    assert_eq!(
        response.exact_sha256.as_deref(),
        Some(
            "8ff436def1451285599a1b1ad70800493b8dcafde2912e1a38345633054e4c26"
        )
    );

    assert_eq!(
        response.normalized_sha256.as_deref(),
        Some(
            "f0d8e2c01d9ad98ed0527c87c31325461f7a22994ef3e2c7c5d3f88552a7cb3f"
        )
    );
}

#[test]
fn executable_mixed_request_sequence() {
    let mut input = Vec::new();

    for (id, source) in [
        ("first", "pass"),
        ("second", "def broken("),
        ("third", "x = 1"),
    ] {
        input.extend(request(id, source));
        input.push(10);
    }

    let responses = execute(&input);

    assert_eq!(responses.len(), 3);
    assert!(responses[0].valid);
    assert!(!responses[1].valid);
    assert!(responses[2].valid);

    assert_eq!(responses[1].error_code, Some(ErrorCode::InvalidSyntax));

    for (response, id) in responses.iter().zip(["first", "second", "third"]) {
        assert_eq!(response.id.as_deref(), Some(id));
    }
}

#[test]
fn executable_invalid_utf8_recovery() {
    let mut input = vec![255_u8, 10];

    input.extend(request("valid", "pass"));
    input.push(10);

    let responses = execute(&input);

    assert_eq!(responses.len(), 2);

    assert_eq!(responses[0].error_code, Some(ErrorCode::InvalidRequest));

    assert!(responses[1].valid);
}

#[test]
fn executable_deterministic_output() {
    let input = request("deterministic", "def square(x): return x * x");

    let first = execute(&input);
    let second = execute(&input);

    assert_eq!(first.len(), 1);
    assert!(first[0].valid);
    assert_eq!(first, second);
}
