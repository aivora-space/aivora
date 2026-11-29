use aivora_lexer::{
    LEXICAL_SPEC_ID, MAX_SOURCE_BYTES, UNICODE_VERSION, tokenize,
};
use aivora_lexical::extract_features;

#[test]
fn canonical_specification_metadata() {
    assert_eq!(LEXICAL_SPEC_ID, "aivora-lexical-2026-11-29");
    assert_eq!(UNICODE_VERSION, (18, 0, 0));
    assert_eq!(MAX_SOURCE_BYTES, 65_536);
}

#[test]
fn lexer_quick_start_fixture() {
    let source = "def square(x):\n    return x * x";
    let representation = tokenize(source).unwrap();

    assert_eq!(representation.token_count(), 10);
    assert_eq!(representation.line_count(), 2);

    let indentation: Vec<u32> = representation.indentation_levels().collect();

    assert_eq!(indentation, vec![0, 4]);
}

#[test]
fn identifier_renaming_analytical_fixture() {
    let actual = extract_features("return x * x", "return n * n")
        .unwrap()
        .into_array();

    let expected = [1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];

    assert_eq!(actual.len(), expected.len());

    for (index, (actual, expected)) in
        actual.iter().zip(expected.iter()).enumerate()
    {
        assert!(
            (actual - expected).abs() <= 1e-12,
            "F{:02}: expected {}, obtained {}",
            index + 1,
            expected,
            actual
        );
    }
}

#[test]
fn source_size_boundary() {
    let accepted = "a".repeat(MAX_SOURCE_BYTES);
    let rejected = "a".repeat(MAX_SOURCE_BYTES + 1);

    assert!(tokenize(&accepted).is_ok());
    assert!(tokenize(&rejected).is_err());
}

#[test]
fn feature_vector_symmetry() {
    let first = "def square(x):\n    return x * x";
    let second = "def cube(y):\n    return y * y * y";

    let forward = extract_features(first, second).unwrap().into_array();

    let reverse = extract_features(second, first).unwrap().into_array();

    for (a, b) in forward.iter().zip(reverse.iter()) {
        assert!(a.is_finite());
        assert!((0.0..=1.0).contains(a));
        assert!((a - b).abs() <= 1e-12);
    }
}
