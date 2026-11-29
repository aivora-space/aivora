use crate::{represent, MAX_BYTES};
use sha2::{Digest, Sha256};

#[derive(Debug, PartialEq, Eq)]
pub enum LexicalError {
    SourceTooLarge,
    EmptyTokens,
}

#[derive(Debug, PartialEq, Eq)]
pub struct LexicalAudit {
    pub byte_count: usize,
    pub token_count: usize,
    pub exact_sha256: String,
    pub normalized_sha256: String,
}

pub fn audit_lexical(
    source: &str,
) -> Result<LexicalAudit, LexicalError> {
    if source.len() > MAX_BYTES {
        return Err(LexicalError::SourceTooLarge);
    }

    let representation = represent(source);

    if representation.t.is_empty() {
        return Err(LexicalError::EmptyTokens);
    }

    let exact_hash = Sha256::digest(source.as_bytes());
    let mut normalized_hasher = Sha256::new();

    for token in &representation.t {
        normalized_hasher.update(
            (token.len() as u64).to_le_bytes()
        );
        normalized_hasher.update(token);
    }

    Ok(LexicalAudit {
        byte_count: source.len(),
        token_count: representation.t.len(),
        exact_sha256: format!("{:x}", exact_hash),
        normalized_sha256: format!(
            "{:x}",
            normalized_hasher.finalize()
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_count() {
        let result = audit_lexical("x = 1").unwrap();
        assert_eq!(result.token_count, 3);
    }

    #[test]
    fn renamed_identifiers() {
        let a = audit_lexical("x = 1").unwrap();
        let b = audit_lexical("y = 1").unwrap();

        assert_ne!(a.exact_sha256, b.exact_sha256);
        assert_eq!(a.normalized_sha256, b.normalized_sha256);
    }

    #[test]
    fn changed_literals() {
        let a = audit_lexical("x = 1").unwrap();
        let b = audit_lexical("x = 999").unwrap();

        assert_eq!(a.normalized_sha256, b.normalized_sha256);
    }

    #[test]
    fn changed_operator() {
        let a = audit_lexical("x + y").unwrap();
        let b = audit_lexical("x - y").unwrap();

        assert_ne!(a.normalized_sha256, b.normalized_sha256);
    }

    #[test]
    fn formatting_and_comments() {
        let a = audit_lexical("x=1").unwrap();
        let b = audit_lexical("x = 1\n# example").unwrap();

        assert_ne!(a.exact_sha256, b.exact_sha256);
        assert_eq!(a.normalized_sha256, b.normalized_sha256);
    }

    #[test]
    fn empty_tokens() {
        assert_eq!(
            audit_lexical("   \n"),
            Err(LexicalError::EmptyTokens)
        );
    }

    #[test]
    fn oversized_source() {
        let source = "x".repeat(MAX_BYTES + 1);

        assert_eq!(
            audit_lexical(&source),
            Err(LexicalError::SourceTooLarge)
        );
    }

    #[test]
    fn deterministic_hash() {
        let a = audit_lexical("x = 1").unwrap();
        let b = audit_lexical("x = 1").unwrap();

        assert_eq!(a, b);
    }
}
