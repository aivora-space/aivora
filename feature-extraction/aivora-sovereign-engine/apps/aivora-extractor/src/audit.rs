use aivora_lexer::{LexerError, LexicalRepresentation, tokenize};
use sha2::{Digest, Sha256};

use crate::protocol::ErrorCode;

#[doc = "Canonical single-source lexical audit measurements."]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LexicalAudit {
    #[doc = "Original source length in UTF-8 bytes."]
    pub byte_count: usize,

    #[doc = "Number of canonical normalized tokens."]
    pub token_count: usize,

    #[doc = "SHA-256 fingerprint of the original source."]
    pub exact_sha256: String,

    #[doc = "SHA-256 fingerprint of the normalized token sequence."]
    pub normalized_sha256: String,
}

#[doc = "Typed canonical lexical audit failure."]
#[derive(Debug)]
pub enum LexicalAuditError {
    #[doc = "Canonical lexer failure."]
    Lexer(LexerError),

    #[doc = "The canonical lexical representation contains no tokens."]
    EmptyTokens,
}

impl LexicalAuditError {
    #[doc = "Returns the corresponding extraction protocol error code."]
    pub const fn code(&self) -> ErrorCode {
        match self {
            Self::Lexer(error) => lexer_error_code(error),
            Self::EmptyTokens => ErrorCode::EmptyTokens,
        }
    }
}

impl core::fmt::Display for LexicalAuditError {
    fn fmt(
        &self,
        formatter: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        match self {
            Self::Lexer(error) => error.fmt(formatter),
            Self::EmptyTokens => {
                formatter.write_str("Empty canonical token sequence")
            }
        }
    }
}

impl std::error::Error for LexicalAuditError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Lexer(error) => Some(error),
            Self::EmptyTokens => None,
        }
    }
}

impl From<LexerError> for LexicalAuditError {
    fn from(error: LexerError) -> Self {
        Self::Lexer(error)
    }
}

#[doc = "Maps canonical lexer failures to stable protocol identifiers."]
pub const fn lexer_error_code(error: &LexerError) -> ErrorCode {
    match error {
        LexerError::SourceTooLarge { .. } => ErrorCode::SourceTooLarge,
        LexerError::InvalidUtf8(_) => ErrorCode::InvalidUtf8,
        LexerError::AllocationFailed(_) => ErrorCode::AllocationFailed,
        LexerError::InvalidRepresentation(_) => {
            ErrorCode::InvalidRepresentation
        }
        _ => ErrorCode::InternalError,
    }
}

#[doc = "Computes the exact SHA-256 fingerprint of source bytes."]
pub fn exact_fingerprint(source: &str) -> String {
    format!("{:x}", Sha256::digest(source.as_bytes()))
}

#[doc = "Computes the length-prefixed canonical token fingerprint."]
pub fn normalized_fingerprint(
    representation: &LexicalRepresentation<'_>,
) -> String {
    let mut hasher = Sha256::new();

    for token in representation.normalized_tokens() {
        hasher.update((token.len() as u64).to_le_bytes());
        hasher.update(token);
    }

    format!("{:x}", hasher.finalize())
}

#[doc = "Audits a source using the canonical lexical implementation."]
pub fn audit_lexical(source: &str) -> Result<LexicalAudit, LexicalAuditError> {
    let representation = tokenize(source)?;

    if representation.is_empty() {
        return Err(LexicalAuditError::EmptyTokens);
    }

    Ok(LexicalAudit {
        byte_count: source.len(),
        token_count: representation.token_count(),
        exact_sha256: exact_fingerprint(source),
        normalized_sha256: normalized_fingerprint(&representation),
    })
}

#[doc = "Canonical single-source structural audit measurements."]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StructuralAudit {
    #[doc = "Number of nodes in the canonical structural tree."]
    pub node_count: usize,

    #[doc = "Maximum depth of the canonical structural tree."]
    pub max_depth: usize,
}

#[doc = "Maps structural failures to stable extraction protocol errors."]
pub const fn ast_error_code(error: &aivora_ast::AstError) -> ErrorCode {
    use aivora_ast::AstError;

    match error {
        AstError::InvalidSource(error) => lexer_error_code(error),
        AstError::EmptySource => ErrorCode::EmptySource,
        AstError::EmptyModule => ErrorCode::EmptyModule,
        AstError::InvalidSyntax(_) => ErrorCode::InvalidSyntax,
        AstError::NodeLimitExceeded => ErrorCode::NodeLimitExceeded,
        AstError::DepthLimitExceeded => ErrorCode::DepthLimitExceeded,
        AstError::InvalidTree => ErrorCode::InvalidTree,
        AstError::UnsupportedNode => ErrorCode::UnsupportedNode,
        AstError::AllocationFailed(_) => ErrorCode::AllocationFailed,
        _ => ErrorCode::InternalError,
    }
}

#[doc = "Audits source syntax and canonical structural compatibility."]
pub fn audit_structural(
    source: &str,
) -> aivora_ast::AstResult<StructuralAudit> {
    let tree = aivora_ast::parse_module(source)?;

    Ok(StructuralAudit {
        node_count: tree.node_count(),
        max_depth: tree.max_depth(),
    })
}

#[doc = "Executes both canonical audit stages for a validated request."]
pub fn audit_source(
    request: &crate::protocol::AuditRequest,
) -> crate::protocol::AuditResponse {
    let mut response = crate::protocol::AuditResponse::pending(request);

    match audit_lexical(&request.source) {
        Ok(audit) => {
            response.token_count = Some(audit.token_count);
            response.exact_sha256 = Some(audit.exact_sha256);
            response.normalized_sha256 = Some(audit.normalized_sha256);
        }
        Err(error) => {
            response.fail(error.code(), &error.to_string());
            return response;
        }
    }

    match audit_structural(&request.source) {
        Ok(audit) => {
            response.ast_node_count = Some(audit.node_count);
            response.ast_max_depth = Some(audit.max_depth);
            response.valid = true;
        }
        Err(error) => {
            let code = ast_error_code(&error);

            if code == ErrorCode::InvalidSyntax {
                response.fail(code, "Python syntax parsing failed");
            } else {
                response.fail(code, &error.to_string());
            }
        }
    }

    response
}
