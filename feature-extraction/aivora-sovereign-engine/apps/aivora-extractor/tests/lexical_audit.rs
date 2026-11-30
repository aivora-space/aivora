use aivora_extractor::{
    ErrorCategory, ErrorCode, audit_lexical, exact_fingerprint,
    normalized_fingerprint,
};

use aivora_lexer::{MAX_SOURCE_BYTES, tokenize};

#[test]
fn assignment_measurements() {
    let audit = audit_lexical("x = 1").unwrap();

    assert_eq!(audit.byte_count, 5);
    assert_eq!(audit.token_count, 3);
    assert_eq!(audit.exact_sha256.len(), 64);
    assert_eq!(audit.normalized_sha256.len(), 64);
}

#[test]
fn identifier_renaming() {
    let a = audit_lexical("x = 1").unwrap();
    let b = audit_lexical("y = 1").unwrap();

    assert_ne!(a.exact_sha256, b.exact_sha256);
    assert_eq!(a.normalized_sha256, b.normalized_sha256);
}

#[test]
fn literal_normalization() {
    let a = audit_lexical("x = 1").unwrap();
    let b = audit_lexical("x = 999").unwrap();

    assert_ne!(a.exact_sha256, b.exact_sha256);
    assert_eq!(a.normalized_sha256, b.normalized_sha256);
}

#[test]
fn operator_preservation() {
    let a = audit_lexical("x + y").unwrap();
    let b = audit_lexical("x - y").unwrap();

    assert_ne!(a.normalized_sha256, b.normalized_sha256);
}

#[test]
fn comments_and_spacing() {
    let a = audit_lexical("x=1").unwrap();
    let b = audit_lexical("x = 1\n# example").unwrap();

    assert_ne!(a.exact_sha256, b.exact_sha256);
    assert_eq!(a.normalized_sha256, b.normalized_sha256);
}

#[test]
fn unicode_measurements() {
    let source = "nombre = 'México 🦀'";
    let audit = audit_lexical(source).unwrap();

    assert_eq!(audit.byte_count, source.len());
    assert_eq!(audit.token_count, 3);
}

#[test]
fn empty_sources_rejected() {
    for source in ["", "   \n\t", "# comment\n"] {
        let error = audit_lexical(source).unwrap_err();

        assert_eq!(error.code(), ErrorCode::EmptyTokens);
        assert_eq!(error.code().category(), ErrorCategory::Compatibility);
    }
}

#[test]
fn oversized_source_rejected() {
    let source = "x".repeat(MAX_SOURCE_BYTES + 1);
    let error = audit_lexical(&source).unwrap_err();

    assert_eq!(error.code(), ErrorCode::SourceTooLarge);
}

#[test]
fn exact_source_boundary() {
    let source = "x".repeat(MAX_SOURCE_BYTES);
    let audit = audit_lexical(&source).unwrap();

    assert_eq!(audit.byte_count, MAX_SOURCE_BYTES);
    assert_eq!(audit.token_count, 1);
}

#[test]
fn exact_hash_preserves_line_endings() {
    let a = audit_lexical("x = 1\n").unwrap();
    let b = audit_lexical("x = 1\r\n").unwrap();

    assert_ne!(a.exact_sha256, b.exact_sha256);
    assert_eq!(a.normalized_sha256, b.normalized_sha256);
}

#[test]
fn deterministic_audit() {
    let source = "def square(x):\n    return x * x\n";
    let a = audit_lexical(source).unwrap();
    let b = audit_lexical(source).unwrap();

    assert_eq!(a, b);
}

#[test]
fn canonical_lexer_delegation() {
    let source = "def square(x):\n    return x * x\n";
    let representation = tokenize(source).unwrap();
    let audit = audit_lexical(source).unwrap();

    assert_eq!(audit.token_count, representation.token_count());

    assert_eq!(
        audit.normalized_sha256,
        normalized_fingerprint(&representation)
    );

    assert_eq!(audit.exact_sha256, exact_fingerprint(source));
}

#[test]
fn lexical_acceptance_is_not_syntax_validation() {
    let audit = audit_lexical("def broken(").unwrap();

    assert!(audit.token_count > 0);
}

#[test]
fn independent_fingerprint_fixtures() {
    let fixtures = include_str!("fixtures/lexical-audit.tsv");

    let sources = [
        ("L01", "x = 1"),
        ("L02", "y = 999"),
        ("L03", "x + y"),
        ("L04", "x - y"),
        ("L05", "pass"),
        ("L06", "nombre = 'México'"),
    ];

    let mut lines = fixtures.lines();

    assert_eq!(
        lines.next().unwrap(),
        "fixture\tbytes\ttokens\texact_sha256\tnormalized_sha256"
    );

    for (name, source) in sources {
        let fields: Vec<&str> = lines.next().unwrap().split('\t').collect();

        assert_eq!(fields.len(), 5);
        assert_eq!(fields[0], name);

        let audit = audit_lexical(source).unwrap();

        assert_eq!(
            audit.byte_count,
            fields[1].parse::<usize>().unwrap(),
            "{name}"
        );

        assert_eq!(
            audit.token_count,
            fields[2].parse::<usize>().unwrap(),
            "{name}"
        );

        assert_eq!(audit.exact_sha256, fields[3], "{name}");

        assert_eq!(audit.normalized_sha256, fields[4], "{name}");
    }

    assert!(lines.next().is_none());
}
