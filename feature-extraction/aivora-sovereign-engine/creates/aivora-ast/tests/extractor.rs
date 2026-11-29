use aivora_ast::{
    AstError, AstFeature, AstFeatures, CanonicalTree, FEATURE_COUNT,
    FEATURE_PARITY_TOLERANCE, MAX_SOURCE_BYTES, build_profile,
    build_profile_from_source, compute_features, extract_features,
    extract_features_bytes, extract_features_from_profiles,
    extract_features_from_trees, parse_module,
};

fn assert_vector(actual: &AstFeatures, expected: &[f64; FEATURE_COUNT]) {
    for (index, (actual, expected)) in
        actual.as_array().iter().zip(expected).enumerate()
    {
        assert!(
            (actual - expected).abs() <= FEATURE_PARITY_TOLERANCE,
            "F{:02}: actual={actual}, expected={expected}",
            index + 12
        );
    }
}

#[test]
fn public_extraction_fixture() {
    let features = extract_features("x + 1", "y + 900").unwrap();

    assert_vector(
        &features,
        &[1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    );
}

#[test]
fn public_operator_change_fixture() {
    let features = extract_features("x + 1", "x - 1").unwrap();

    assert_vector(
        &features,
        &[
            5.0 / 6.0,
            5.0 / 7.0,
            4.0 / 5.0,
            1.0 / 5.0,
            3.0 / 4.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
    );
}

#[test]
fn bytes_and_text_extraction_parity() {
    let left = "nombre = 'México'";
    let right = "value = 'Japan'";

    let text = extract_features(left, right).unwrap();

    let bytes =
        extract_features_bytes(left.as_bytes(), right.as_bytes()).unwrap();

    assert_eq!(text, bytes);
}

#[test]
fn tree_extraction_parity() {
    let left = "x + 1";
    let right = "x - 1";

    let left_tree = parse_module(left).unwrap();
    let right_tree = parse_module(right).unwrap();

    let direct = extract_features(left, right).unwrap();

    let from_trees =
        extract_features_from_trees(&left_tree, &right_tree).unwrap();

    assert_eq!(direct, from_trees);
}

#[test]
fn profile_extraction_parity() {
    let left = "x + 1";
    let right = "x - 1";

    let left_profile = build_profile_from_source(left).unwrap();

    let right_profile = build_profile_from_source(right).unwrap();

    let direct = extract_features(left, right).unwrap();

    let from_profiles =
        extract_features_from_profiles(&left_profile, &right_profile).unwrap();

    let computed = compute_features(&left_profile, &right_profile).unwrap();

    assert_eq!(direct, from_profiles);
    assert_eq!(from_profiles, computed);
}

#[test]
fn invalid_left_source() {
    assert!(matches!(
        extract_features("def broken(", "pass"),
        Err(AstError::InvalidSyntax(_))
    ));
}

#[test]
fn invalid_right_source() {
    assert!(matches!(
        extract_features("pass", "def broken("),
        Err(AstError::InvalidSyntax(_))
    ));
}

#[test]
fn empty_source_rejection() {
    assert!(matches!(
        extract_features("", "pass"),
        Err(AstError::EmptySource)
    ));

    assert!(matches!(
        extract_features("pass", ""),
        Err(AstError::EmptySource)
    ));
}

#[test]
fn empty_module_rejection() {
    assert!(matches!(
        extract_features("# comment", "pass"),
        Err(AstError::EmptyModule)
    ));

    assert!(matches!(
        extract_features("pass", "# comment"),
        Err(AstError::EmptyModule)
    ));
}

#[test]
fn invalid_utf8_rejection() {
    assert!(matches!(
        extract_features_bytes(&[0xff], b"pass"),
        Err(AstError::InvalidSource(_))
    ));

    assert!(matches!(
        extract_features_bytes(b"pass", &[0xff]),
        Err(AstError::InvalidSource(_))
    ));
}

#[test]
fn oversized_source_rejection() {
    let source = "x".repeat(MAX_SOURCE_BYTES + 1);

    assert!(matches!(
        extract_features(&source, "pass"),
        Err(AstError::InvalidSource(_))
    ));

    assert!(matches!(
        extract_features("pass", &source),
        Err(AstError::InvalidSource(_))
    ));
}

#[test]
fn empty_manual_tree_rejection() {
    let empty = CanonicalTree::try_new().unwrap();
    let valid = parse_module("pass").unwrap();

    assert!(matches!(
        extract_features_from_trees(&empty, &valid),
        Err(AstError::EmptyModule)
    ));

    assert!(matches!(
        extract_features_from_trees(&valid, &empty),
        Err(AstError::EmptyModule)
    ));
}

#[test]
fn empty_manual_profile_rejection() {
    let empty_tree = CanonicalTree::try_new().unwrap();
    let empty = build_profile(&empty_tree).unwrap();

    let valid = build_profile_from_source("pass").unwrap();

    assert!(matches!(
        extract_features_from_profiles(&empty, &valid),
        Err(AstError::EmptyModule)
    ));

    assert!(matches!(
        extract_features_from_profiles(&valid, &empty),
        Err(AstError::EmptyModule)
    ));
}

#[test]
fn extraction_symmetry() {
    let left = "if x:\n    pass\n";
    let right = "while y:\n    pass\n";

    let forward = extract_features(left, right).unwrap();
    let reverse = extract_features(right, left).unwrap();

    assert_vector(&forward, reverse.as_array());
}

#[test]
fn profile_reuse() {
    let reference = build_profile_from_source("x + 1").unwrap();

    for source in ["x + 1", "x - 1", "x * 1", "pass"] {
        let candidate = build_profile_from_source(source).unwrap();

        let reused =
            extract_features_from_profiles(&reference, &candidate).unwrap();

        let direct = extract_features("x + 1", source).unwrap();

        assert_eq!(reused, direct);
    }
}

#[test]
fn public_feature_identity_contract() {
    let features = extract_features("x + 1", "x - 1").unwrap();

    assert_eq!(features.entries().len(), 11);

    for (index, (feature, value)) in features.entries().enumerate() {
        assert_eq!(feature.number(), index + 12);
        assert_eq!(feature.global_index(), index + 11);
        assert!(value.is_finite());
        assert!((0.0..=1.0).contains(&value));
    }

    assert_eq!(features[AstFeature::OperatorCosine], 0.0);
}
