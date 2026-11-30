use aivora_extractor::{
    AuditResponse, ErrorCategory, ErrorCode, MAX_ERROR_DETAIL_BYTES,
    MAX_REQUEST_BYTES, MAX_REQUEST_ID_BYTES, PROTOCOL_VERSION, bounded_detail,
    decode_request, valid_request_id,
};

use serde_json::json;

fn request_bytes(
    version: u32,
    operation: &str,
    id: &str,
    source: &str,
) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "version": version,
        "operation": operation,
        "id": id,
        "source": source,
    }))
    .unwrap()
}

#[test]
fn valid_audit_request() {
    let bytes = request_bytes(1, "audit", "example", "x = 1");
    let request = decode_request(&bytes).unwrap();

    assert_eq!(request.version, PROTOCOL_VERSION);
    assert_eq!(request.operation, "audit");
    assert_eq!(request.id, "example");
    assert_eq!(request.source, "x = 1");
}

#[test]
fn unicode_source_preserved() {
    let source = "nombre = 'México 🦀'\r\n";
    let bytes = request_bytes(1, "audit", "unicode", source);
    let request = decode_request(&bytes).unwrap();

    assert_eq!(request.source.as_bytes(), source.as_bytes());
}

#[test]
fn pending_response_preserves_byte_count() {
    let bytes = request_bytes(1, "audit", "example", "x = 'é'");
    let request = decode_request(&bytes).unwrap();
    let response = AuditResponse::pending(&request);

    assert_eq!(response.byte_count, request.source.len());
    assert_eq!(response.id.as_deref(), Some("example"));
    assert!(!response.valid);
    assert_eq!(response.error_code, None);
}

#[test]
fn malformed_json_rejected() {
    let response = decode_request(b"{broken").unwrap_err();

    assert_eq!(response.error_code, Some(ErrorCode::InvalidRequest));
    assert_eq!(response.error_category, Some(ErrorCategory::Protocol));
    assert_eq!(response.id, None);
    assert!(!response.valid);
}

#[test]
fn missing_field_rejected() {
    let response =
        decode_request(br#"{"version":1,"operation":"audit","id":"example"}"#)
            .unwrap_err();

    assert_eq!(response.error_code, Some(ErrorCode::InvalidRequest));
}

#[test]
fn unknown_field_rejected() {
    let response = decode_request(
        br#"{"version":1,"operation":"audit","id":"x","source":"x","extra":1}"#,
    )
    .unwrap_err();

    assert_eq!(response.error_code, Some(ErrorCode::InvalidRequest));
}

#[test]
fn duplicate_field_rejected() {
    let response = decode_request(
        br#"{"version":1,"version":1,"operation":"audit","id":"x","source":"x"}"#,
    )
    .unwrap_err();

    assert_eq!(response.error_code, Some(ErrorCode::InvalidRequest));
}

#[test]
fn unsupported_version_rejected() {
    let bytes = request_bytes(2, "audit", "example", "x = 1");
    let response = decode_request(&bytes).unwrap_err();

    assert_eq!(response.error_code, Some(ErrorCode::UnsupportedVersion));

    assert_eq!(response.id.as_deref(), Some("example"));
    assert_eq!(response.version, PROTOCOL_VERSION);
}

#[test]
fn unsupported_operations_rejected() {
    for operation in ["features", "tokens", "unknown"] {
        let bytes = request_bytes(1, operation, "example", "x");
        let response = decode_request(&bytes).unwrap_err();

        assert_eq!(response.error_code, Some(ErrorCode::UnsupportedOperation));

        assert_eq!(response.id.as_deref(), Some("example"));
        assert_eq!(response.operation, None);
    }
}

#[test]
fn identifier_boundaries() {
    assert!(!valid_request_id(""));
    assert!(valid_request_id("example"));
    assert!(!valid_request_id("example\n"));
    assert!(valid_request_id(&"a".repeat(MAX_REQUEST_ID_BYTES)));
    assert!(!valid_request_id(&"a".repeat(MAX_REQUEST_ID_BYTES + 1)));
}

#[test]
fn invalid_identifier_not_echoed() {
    let bytes = request_bytes(1, "audit", "", "x");
    let response = decode_request(&bytes).unwrap_err();

    assert_eq!(response.error_code, Some(ErrorCode::InvalidId));
    assert_eq!(response.id, None);
}

#[test]
fn oversized_request_rejected() {
    let bytes = vec![b'x'; MAX_REQUEST_BYTES + 1];
    let response = decode_request(&bytes).unwrap_err();

    assert_eq!(response.error_code, Some(ErrorCode::RequestTooLarge));
}

#[test]
fn diagnostic_utf8_boundary() {
    let detail = format!("{}é", "a".repeat(MAX_ERROR_DETAIL_BYTES - 1));

    let bounded = bounded_detail(&detail);

    assert_eq!(bounded.len(), MAX_ERROR_DETAIL_BYTES - 1);
    assert!(detail.starts_with(&bounded));
}

#[test]
fn error_categories_are_distinct() {
    assert_eq!(
        ErrorCode::InvalidSyntax.category(),
        ErrorCategory::Compatibility
    );

    assert_eq!(
        ErrorCode::AllocationFailed.category(),
        ErrorCategory::Resource
    );

    assert_eq!(ErrorCode::InvalidTree.category(), ErrorCategory::Internal);

    assert_eq!(
        ErrorCode::InvalidRequest.category(),
        ErrorCategory::Protocol
    );
}

#[test]
fn failure_preserves_completed_measurements() {
    let bytes = request_bytes(1, "audit", "example", "x");
    let request = decode_request(&bytes).unwrap();
    let mut response = AuditResponse::pending(&request);

    response.token_count = Some(1);
    response.fail(ErrorCode::InvalidSyntax, "Invalid syntax");

    assert_eq!(response.token_count, Some(1));
    assert_eq!(response.error_code, Some(ErrorCode::InvalidSyntax));
    assert!(!response.valid);
}

#[test]
fn stable_error_serialization() {
    let response = AuditResponse::protocol_error(
        None,
        None,
        ErrorCode::RequestTooLarge,
        "Request exceeds limit",
    );

    let serialized = serde_json::to_value(response).unwrap();

    assert_eq!(serialized["error_code"], "request_too_large");
    assert_eq!(serialized["error_category"], "protocol");
    assert_eq!(serialized["valid"], false);
}
