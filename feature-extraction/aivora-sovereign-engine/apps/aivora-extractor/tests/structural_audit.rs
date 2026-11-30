use aivora_ast::{
    AstError, MAX_CANONICAL_DEPTH, MAX_CANONICAL_NODES, parse_module,
};

use aivora_extractor::{
    AuditRequest, AuditResponse, ErrorCategory, ErrorCode, PROTOCOL_VERSION,
    ast_error_code, audit_source, audit_structural,
};

use aivora_lexer::MAX_SOURCE_BYTES;

fn request(source: &str) -> AuditRequest {
    AuditRequest {
        version: PROTOCOL_VERSION,
        operation: String::from("audit"),
        id: String::from("synthetic-fixture"),
        source: source.to_owned(),
    }
}

#[test]
fn minimal_module_measurements() {
    let audit = audit_structural("pass").unwrap();

    assert_eq!(audit.node_count, 2);
    assert_eq!(audit.max_depth, 1);
}

#[test]
fn canonical_structural_delegation() {
    let source = "def square(x):\n    return x * x\n";

    let tree = parse_module(source).unwrap();
    let audit = audit_structural(source).unwrap();

    assert_eq!(audit.node_count, tree.node_count());
    assert_eq!(audit.max_depth, tree.max_depth());
}

#[test]
fn structural_renaming_invariance() {
    let a = audit_structural("x = 1").unwrap();
    let b = audit_structural("renamed = 999").unwrap();

    assert_eq!(a, b);
}

#[test]
fn invalid_python_syntax() {
    let error = audit_structural("def broken(").unwrap_err();

    assert_eq!(ast_error_code(&error), ErrorCode::InvalidSyntax);
}

#[test]
fn empty_structural_source() {
    let error = audit_structural(" \n\t").unwrap_err();

    assert_eq!(ast_error_code(&error), ErrorCode::EmptySource);
}

#[test]
fn comments_only_structural_source() {
    let error = audit_structural("# example\n").unwrap_err();

    assert_eq!(ast_error_code(&error), ErrorCode::EmptyModule);
}

#[test]
fn structural_source_size_limit() {
    let source = "x".repeat(MAX_SOURCE_BYTES + 1);

    let error = audit_structural(&source).unwrap_err();

    assert_eq!(ast_error_code(&error), ErrorCode::SourceTooLarge);
}

#[test]
fn structural_error_mapping() {
    let cases = [
        (AstError::NodeLimitExceeded, ErrorCode::NodeLimitExceeded),
        (AstError::DepthLimitExceeded, ErrorCode::DepthLimitExceeded),
        (AstError::InvalidTree, ErrorCode::InvalidTree),
        (AstError::UnsupportedNode, ErrorCode::UnsupportedNode),
        (AstError::HistogramCountOverflow, ErrorCode::InternalError),
    ];

    for (error, expected) in cases {
        assert_eq!(ast_error_code(&error), expected);
    }
}

#[test]
fn structural_measurements_within_bounds() {
    let source = "def example(x):\n    while x:\n        x -= 1\n";

    let audit = audit_structural(source).unwrap();

    assert!(audit.node_count > 1);
    assert!(audit.node_count <= MAX_CANONICAL_NODES);
    assert!(audit.max_depth <= MAX_CANONICAL_DEPTH);
}

#[test]
fn complete_successful_audit() {
    let response = audit_source(&request("x = 1"));

    assert!(response.valid);
    assert_eq!(response.version, PROTOCOL_VERSION);
    assert_eq!(response.operation.as_deref(), Some("audit"));
    assert_eq!(response.id.as_deref(), Some("synthetic-fixture"));
    assert_eq!(response.byte_count, 5);
    assert_eq!(response.token_count, Some(3));
    assert_eq!(response.exact_sha256.unwrap().len(), 64);
    assert_eq!(response.normalized_sha256.unwrap().len(), 64);
    assert!(response.ast_node_count.unwrap() > 1);
    assert!(response.ast_max_depth.unwrap() > 0);
    assert_eq!(response.error_code, None);
    assert_eq!(response.error_category, None);
    assert_eq!(response.error_detail, None);
}

#[test]
fn syntax_failure_preserves_lexical_measurements() {
    let response = audit_source(&request("def broken("));

    assert!(!response.valid);
    assert!(response.token_count.unwrap() > 0);
    assert!(response.exact_sha256.is_some());
    assert!(response.normalized_sha256.is_some());
    assert_eq!(response.ast_node_count, None);
    assert_eq!(response.ast_max_depth, None);
    assert_eq!(response.error_code, Some(ErrorCode::InvalidSyntax));
    assert_eq!(response.error_category, Some(ErrorCategory::Compatibility));
    assert_eq!(
        response.error_detail.as_deref(),
        Some("Python syntax parsing failed")
    );
}

#[test]
fn empty_tokens_stop_before_structural_audit() {
    let response = audit_source(&request("# example"));

    assert!(!response.valid);
    assert_eq!(response.error_code, Some(ErrorCode::EmptyTokens));
    assert_eq!(response.token_count, None);
    assert_eq!(response.exact_sha256, None);
    assert_eq!(response.normalized_sha256, None);
    assert_eq!(response.ast_node_count, None);
    assert_eq!(response.ast_max_depth, None);
}

#[test]
fn oversized_source_stops_before_structural_audit() {
    let source = "x".repeat(MAX_SOURCE_BYTES + 1);
    let response = audit_source(&request(&source));

    assert!(!response.valid);
    assert_eq!(response.byte_count, source.len());
    assert_eq!(response.error_code, Some(ErrorCode::SourceTooLarge));
    assert_eq!(response.token_count, None);
    assert_eq!(response.ast_node_count, None);
}

#[test]
fn complete_unicode_audit() {
    let source = "nombre = 'México 🦀'\r\n";
    let response = audit_source(&request(source));

    assert!(response.valid);
    assert_eq!(response.byte_count, source.len());
    assert_eq!(response.token_count, Some(3));
}

#[test]
fn deterministic_complete_response() {
    let request = request("def square(x):\n    return x * x\n");

    let a = audit_source(&request);
    let b = audit_source(&request);

    assert_eq!(a, b);
    assert_eq!(
        serde_json::to_vec(&a).unwrap(),
        serde_json::to_vec(&b).unwrap()
    );
}

#[test]
fn complete_response_serialization_roundtrip() {
    let original = audit_source(&request("pass"));

    let bytes = serde_json::to_vec(&original).unwrap();

    let decoded: AuditResponse = serde_json::from_slice(&bytes).unwrap();

    assert_eq!(original, decoded);
}

#[test]
fn successful_and_rejected_requests_remain_independent() {
    let first = audit_source(&request("pass"));
    let second = audit_source(&request("def broken("));
    let third = audit_source(&request("pass"));

    assert!(first.valid);
    assert!(!second.valid);
    assert!(third.valid);
    assert_eq!(first, third);
}
