use serde::{Deserialize, Serialize};

use crate::PROTOCOL_VERSION;

#[doc = "Maximum encoded request size excluding its line delimiter."]
pub const MAX_REQUEST_BYTES: usize = 512 * 1024;

#[doc = "Maximum encoded audit response size excluding its line delimiter."]
pub const MAX_RESPONSE_BYTES: usize = 8 * 1024;

#[doc = "Maximum UTF-8 byte length of a request identifier."]
pub const MAX_REQUEST_ID_BYTES: usize = 128;

#[doc = "Maximum UTF-8 byte length of diagnostic details."]
pub const MAX_ERROR_DETAIL_BYTES: usize = 512;

#[doc = "Machine-readable classification of extraction failures."]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCategory {
    #[doc = "Invalid protocol request."]
    Protocol,

    #[doc = "Source incompatible with the canonical representation."]
    Compatibility,

    #[doc = "Resource-related failure."]
    Resource,

    #[doc = "Internal implementation failure."]
    Internal,
}

#[doc = "Stable extraction protocol error identifiers."]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ErrorCode {
    #[doc = "Malformed or incomplete request."]
    InvalidRequest,

    #[doc = "Unsupported protocol version."]
    UnsupportedVersion,

    #[doc = "Unsupported extraction operation."]
    UnsupportedOperation,

    #[doc = "Invalid request correlation identifier."]
    InvalidId,

    #[doc = "Encoded request exceeds the transport limit."]
    RequestTooLarge,

    #[doc = "Source exceeds the canonical byte limit."]
    SourceTooLarge,

    #[doc = "Source contains invalid UTF-8."]
    InvalidUtf8,

    #[doc = "Source contains no canonical tokens."]
    EmptyTokens,

    #[doc = "Source contains no non-whitespace characters."]
    EmptySource,

    #[doc = "Parsed module contains no statements."]
    EmptyModule,

    #[doc = "Python syntax is invalid."]
    InvalidSyntax,

    #[doc = "Canonical AST node limit exceeded."]
    NodeLimitExceeded,

    #[doc = "Canonical AST depth limit exceeded."]
    DepthLimitExceeded,

    #[doc = "Unsupported canonical AST representation."]
    UnsupportedNode,

    #[doc = "Memory reservation failed."]
    AllocationFailed,

    #[doc = "Canonical lexical representation invariant failed."]
    InvalidRepresentation,

    #[doc = "Canonical structural invariant failed."]
    InvalidTree,

    #[doc = "Unexpected internal extraction failure."]
    InternalError,
}

impl ErrorCode {
    #[doc = "Returns the operational category of this error."]
    pub const fn category(self) -> ErrorCategory {
        match self {
            Self::InvalidRequest
            | Self::UnsupportedVersion
            | Self::UnsupportedOperation
            | Self::InvalidId
            | Self::RequestTooLarge => ErrorCategory::Protocol,

            Self::SourceTooLarge
            | Self::InvalidUtf8
            | Self::EmptyTokens
            | Self::EmptySource
            | Self::EmptyModule
            | Self::InvalidSyntax
            | Self::NodeLimitExceeded
            | Self::DepthLimitExceeded
            | Self::UnsupportedNode => ErrorCategory::Compatibility,

            Self::AllocationFailed => ErrorCategory::Resource,

            Self::InvalidRepresentation
            | Self::InvalidTree
            | Self::InternalError => ErrorCategory::Internal,
        }
    }
}

#[doc = "Single-source canonical auditing request."]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AuditRequest {
    #[doc = "Requested protocol version."]
    pub version: u32,

    #[doc = "Requested extraction operation."]
    pub operation: String,

    #[doc = "Request correlation identifier."]
    pub id: String,

    #[doc = "Original unmodified source code."]
    pub source: String,
}

#[doc = "Canonical auditing response."]
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditResponse {
    #[doc = "Implemented protocol version."]
    pub version: u32,

    #[doc = "Recognized operation identifier."]
    pub operation: Option<String>,

    #[doc = "Request correlation identifier."]
    pub id: Option<String>,

    #[doc = "Canonical compatibility result."]
    pub valid: bool,

    #[doc = "Original UTF-8 source byte count."]
    pub byte_count: usize,

    #[doc = "Canonical normalized token count."]
    pub token_count: Option<usize>,

    #[doc = "Exact source SHA-256 fingerprint."]
    pub exact_sha256: Option<String>,

    #[doc = "Canonical normalized token SHA-256 fingerprint."]
    pub normalized_sha256: Option<String>,

    #[doc = "Canonical AST node count."]
    pub ast_node_count: Option<usize>,

    #[doc = "Canonical AST maximum depth."]
    pub ast_max_depth: Option<usize>,

    #[doc = "Stable error identifier."]
    pub error_code: Option<ErrorCode>,

    #[doc = "Operational error classification."]
    pub error_category: Option<ErrorCategory>,

    #[doc = "Bounded diagnostic information."]
    pub error_detail: Option<String>,
}

impl AuditResponse {
    #[doc = "Creates an incomplete response for a validated request."]
    pub fn pending(request: &AuditRequest) -> Self {
        Self {
            version: PROTOCOL_VERSION,
            operation: Some(request.operation.clone()),
            id: Some(request.id.clone()),
            valid: false,
            byte_count: request.source.len(),
            token_count: None,
            exact_sha256: None,
            normalized_sha256: None,
            ast_node_count: None,
            ast_max_depth: None,
            error_code: None,
            error_category: None,
            error_detail: None,
        }
    }

    #[doc = "Creates a structured protocol failure."]
    pub fn protocol_error(
        id: Option<String>,
        operation: Option<String>,
        code: ErrorCode,
        detail: &str,
    ) -> Self {
        Self {
            version: PROTOCOL_VERSION,
            operation,
            id,
            valid: false,
            byte_count: 0,
            token_count: None,
            exact_sha256: None,
            normalized_sha256: None,
            ast_node_count: None,
            ast_max_depth: None,
            error_code: Some(code),
            error_category: Some(code.category()),
            error_detail: Some(bounded_detail(detail)),
        }
    }

    #[doc = "Records a failure while retaining completed measurements."]
    pub fn fail(&mut self, code: ErrorCode, detail: &str) {
        self.valid = false;
        self.error_code = Some(code);
        self.error_category = Some(code.category());
        self.error_detail = Some(bounded_detail(detail));
    }
}

#[doc = "Bounds diagnostic text without splitting a UTF-8 character."]
pub fn bounded_detail(detail: &str) -> String {
    let mut end = detail.len().min(MAX_ERROR_DETAIL_BYTES);

    while !detail.is_char_boundary(end) {
        end -= 1;
    }

    detail[..end].to_owned()
}

#[doc = "Validates a request correlation identifier."]
pub fn valid_request_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= MAX_REQUEST_ID_BYTES
        && !id.chars().any(char::is_control)
}

#[doc = "Decodes and validates one bounded JSON request record."]
pub fn decode_request(
    record: &[u8],
) -> Result<AuditRequest, Box<AuditResponse>> {
    if record.len() > MAX_REQUEST_BYTES {
        return Err(Box::new(AuditResponse::protocol_error(
            None,
            None,
            ErrorCode::RequestTooLarge,
            "Encoded request exceeds the transport limit",
        )));
    }

    let first = record
        .iter()
        .copied()
        .find(|byte| !matches!(byte, 32 | 9 | 13 | 10));

    if first != Some(b'{') {
        return Err(Box::new(AuditResponse::protocol_error(
            None,
            None,
            ErrorCode::InvalidRequest,
            "Expected a JSON request object",
        )));
    }

    let request: AuditRequest =
        serde_json::from_slice(record).map_err(|_| {
            Box::new(AuditResponse::protocol_error(
                None,
                None,
                ErrorCode::InvalidRequest,
                "Malformed or incomplete JSON request",
            ))
        })?;

    if !valid_request_id(&request.id) {
        return Err(Box::new(AuditResponse::protocol_error(
            None,
            None,
            ErrorCode::InvalidId,
            "Invalid request identifier",
        )));
    }

    let operation = if request.operation == "audit" {
        Some(String::from("audit"))
    } else {
        None
    };

    if request.version != PROTOCOL_VERSION {
        return Err(Box::new(AuditResponse::protocol_error(
            Some(request.id),
            operation,
            ErrorCode::UnsupportedVersion,
            "Unsupported protocol version",
        )));
    }

    if request.operation != "audit" {
        return Err(Box::new(AuditResponse::protocol_error(
            Some(request.id),
            None,
            ErrorCode::UnsupportedOperation,
            "Unsupported extraction operation",
        )));
    }

    Ok(request)
}
