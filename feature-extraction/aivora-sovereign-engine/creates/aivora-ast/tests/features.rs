use aivora_ast::{
    AstError, AstFeature, AstFeatures, FEATURE_COUNT, FEATURE_PARITY_TOLERANCE,
    build_profile_from_source, compute_features,
};

fn compare(left: &str, right: &str) -> AstFeatures {
    let left = build_profile_from_source(left).unwrap();
    let right = build_profile_from_source(right).unwrap();

    compute_features(&left, &right).unwrap()
}

fn assert_vector(actual: &AstFeatures, expected: [f64; FEATURE_COUNT]) {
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
fn numerical_payload_size() {
    assert_eq!(core::mem::size_of::<AstFeatures>(), 88);
}

#[test]
fn valid_feature_construction() {
    let values = [0.5; FEATURE_COUNT];
    let features = AstFeatures::try_new(values).unwrap();

    assert_eq!(features.as_array(), &values);
    assert_eq!(features.into_array(), values);
}

#[test]
fn feature_boundaries() {
    assert!(AstFeatures::try_new([0.0; FEATURE_COUNT]).is_ok());
    assert!(AstFeatures::try_new([1.0; FEATURE_COUNT]).is_ok());
}

#[test]
fn invalid_feature_values() {
    for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.01, 1.01] {
        let mut values = [0.0; FEATURE_COUNT];
        values[4] = invalid;

        assert!(matches!(
            AstFeatures::try_new(values),
            Err(AstError::InvalidFeatureValue { index: 4, .. })
        ));
    }
}

#[test]
fn invalid_feature_count() {
    for count in [0, 10, 12, 22] {
        let values = vec![0.0; count];

        assert!(matches!(
            AstFeatures::try_from_slice(&values),
            Err(AstError::InvalidFeatureCount {
                expected: 11,
                actual,
            }) if actual == count
        ));
    }
}

#[test]
fn feature_indexing() {
    let values = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

    let features = AstFeatures::try_new(values).unwrap();

    for feature in AstFeature::iter() {
        assert_eq!(features[feature], values[feature.index()]);
        assert_eq!(features.get(feature), values[feature.index()]);
    }
}

#[test]
fn feature_entry_order() {
    let features = AstFeatures::try_new([0.5; FEATURE_COUNT]).unwrap();

    assert_eq!(features.entries().len(), FEATURE_COUNT);

    for (index, (feature, value)) in features.entries().enumerate() {
        assert_eq!(feature.index(), index);
        assert_eq!(value, 0.5);
    }
}

#[test]
fn numerical_conversion_parity() {
    let values = [0.25; FEATURE_COUNT];

    let first = AstFeatures::try_from(values).unwrap();
    let second = AstFeatures::try_from(values.as_slice()).unwrap();

    assert_eq!(first, second);
    assert_eq!(first.as_ref(), values.as_slice());

    let converted: [f64; FEATURE_COUNT] = first.into();

    assert_eq!(converted, values);
}

#[test]
fn analytical_normalized_identity() {
    let actual = compare("x + 1", "y + 900");

    assert_vector(
        &actual,
        [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    );
}

#[test]
fn analytical_operator_change() {
    let actual = compare("x + 1", "x - 1");

    assert_vector(
        &actual,
        [
            5.0 / 6.0,
            5.0 / 7.0,
            4.0 / 5.0,
            2.0 / 10.0,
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
fn analytical_repeated_statements() {
    let actual = compare("pass", "pass\npass");

    assert_vector(
        &actual,
        [
            3.0 / 10.0f64.sqrt(),
            1.0,
            1.0,
            1.0 / 3.0,
            0.0,
            3.0 / 10.0f64.sqrt(),
            1.0 / 3.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ],
    );
}

#[test]
fn analytical_node_and_depth_difference() {
    let actual = compare("pass", "x + 1");

    assert!(
        (actual[AstFeature::NodeDifference] - 4.0 / 6.0).abs()
            <= FEATURE_PARITY_TOLERANCE
    );

    assert!(
        (actual[AstFeature::MaxDepthDifference] - 2.0 / 3.0).abs()
            <= FEATURE_PARITY_TOLERANCE
    );
}

#[test]
fn identical_nonempty_branch_signatures() {
    let actual = compare("if x:\n    pass\n", "if y:\n    pass\n");

    assert!(
        (actual[AstFeature::BranchCosine] - 1.0).abs()
            <= FEATURE_PARITY_TOLERANCE
    );
}

#[test]
fn different_branch_signatures() {
    let actual = compare("if x:\n    pass\n", "if y:\n    return_value = 1\n");

    assert_eq!(actual[AstFeature::BranchCosine], 0.0);
}

#[test]
fn identical_nonempty_loop_signatures() {
    let actual = compare("while x:\n    pass\n", "while y:\n    pass\n");

    assert!(
        (actual[AstFeature::LoopCosine] - 1.0).abs()
            <= FEATURE_PARITY_TOLERANCE
    );
}

#[test]
fn empty_histogram_conventions() {
    let actual = compare("pass", "pass");

    assert_vector(
        &actual,
        [1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    );
}

#[test]
fn symmetry_and_numerical_range() {
    let sources = [
        "pass",
        "x = 1",
        "x + 1",
        "x - 1",
        "if x:\n    pass",
        "while x:\n    pass",
        "[x for x in items]",
        "def f(x):\n    return x * x",
    ];

    for left in sources {
        for right in sources {
            let forward = compare(left, right);
            let reverse = compare(right, left);

            assert_vector(&forward, reverse.into_array());

            for value in forward {
                assert!(value.is_finite());
                assert!((0.0..=1.0).contains(&value));
            }
        }
    }
}

#[test]
fn feature_determinism() {
    let left = build_profile_from_source("x + 1").unwrap();
    let right = build_profile_from_source("x - 1").unwrap();

    let expected = compute_features(&left, &right).unwrap();

    for _ in 0..32 {
        assert_eq!(compute_features(&left, &right).unwrap(), expected);
    }
}
