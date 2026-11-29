use aivora_ast::{
    AST_SPEC_ID, AstFeature, FEATURE_COUNT, FEATURE_IDS, FEATURE_NAMES,
    FEATURE_PAYLOAD_BYTES, FEATURES, FeatureOperation,
};

const EXPECTED_IDS: [&str; 11] = [
    "F12", "F13", "F14", "F15", "F16", "F17", "F18", "F19", "F20", "F21", "F22",
];

const EXPECTED_NAMES: [&str; 11] = [
    "ast_node_cosine",
    "ast_node_jaccard",
    "ast_edge_cosine",
    "ast_subtree_jaccard",
    "ast_path_cosine",
    "ast_depth_cosine",
    "ast_node_difference",
    "ast_max_depth_difference",
    "ast_branch_cosine",
    "ast_loop_cosine",
    "ast_operator_cosine",
];

const EXPECTED_OPERATIONS: [FeatureOperation; 11] = [
    FeatureOperation::Cosine,
    FeatureOperation::Jaccard,
    FeatureOperation::Cosine,
    FeatureOperation::Jaccard,
    FeatureOperation::Cosine,
    FeatureOperation::Cosine,
    FeatureOperation::NormalizedDifference,
    FeatureOperation::NormalizedDifference,
    FeatureOperation::Cosine,
    FeatureOperation::Cosine,
    FeatureOperation::Cosine,
];

#[test]
fn canonical_metadata() {
    assert_eq!(AST_SPEC_ID, "AST-01");
    assert_eq!(FEATURE_COUNT, 11);
    assert_eq!(FEATURE_PAYLOAD_BYTES, 88);
    assert_eq!(FEATURE_IDS, EXPECTED_IDS);
    assert_eq!(FEATURE_NAMES, EXPECTED_NAMES);
}

#[test]
fn canonical_feature_order() {
    for (index, feature) in FEATURES.into_iter().enumerate() {
        assert_eq!(feature.index(), index);
        assert_eq!(feature.global_index(), index + 11);
        assert_eq!(feature.number(), index + 12);
        assert_eq!(feature.id(), EXPECTED_IDS[index]);
        assert_eq!(feature.name(), EXPECTED_NAMES[index]);
    }
}

#[test]
fn canonical_operations() {
    for (index, feature) in AstFeature::iter().enumerate() {
        assert_eq!(feature.operation(), EXPECTED_OPERATIONS[index]);
    }
}

#[test]
fn identity_round_trip() {
    for feature in AstFeature::iter() {
        assert_eq!(AstFeature::from_index(feature.index()), Some(feature));
        assert_eq!(
            AstFeature::from_global_index(feature.global_index()),
            Some(feature)
        );
        assert_eq!(AstFeature::from_number(feature.number()), Some(feature));
        assert_eq!(AstFeature::from_id(feature.id()), Some(feature));
        assert_eq!(AstFeature::from_name(feature.name()), Some(feature));
    }
}

#[test]
fn invalid_identity_rejection() {
    assert_eq!(AstFeature::from_index(11), None);
    assert_eq!(AstFeature::from_index(usize::MAX), None);
    assert_eq!(AstFeature::from_global_index(10), None);
    assert_eq!(AstFeature::from_global_index(22), None);
    assert_eq!(AstFeature::from_number(0), None);
    assert_eq!(AstFeature::from_number(11), None);
    assert_eq!(AstFeature::from_number(23), None);
    assert_eq!(AstFeature::from_id("F01"), None);
    assert_eq!(AstFeature::from_id("f12"), None);
    assert_eq!(AstFeature::from_name("unknown"), None);
    assert_eq!(AstFeature::from_name(" ast_node_cosine"), None);
}

#[test]
fn feature_orientation() {
    let similarities = AstFeature::iter()
        .filter(|feature| feature.is_similarity())
        .count();

    let distances = AstFeature::iter()
        .filter(|feature| feature.is_distance())
        .count();

    assert_eq!(similarities, 9);
    assert_eq!(distances, 2);
    assert!(AstFeature::NodeDifference.is_distance());
    assert!(AstFeature::MaxDepthDifference.is_distance());
    assert!(AstFeature::OperatorCosine.is_similarity());
}

#[test]
fn iterator_contract() {
    let mut features = AstFeature::iter();

    assert_eq!(features.len(), 11);
    assert_eq!(features.next(), Some(AstFeature::NodeCosine));
    assert_eq!(features.next_back(), Some(AstFeature::OperatorCosine));
    assert_eq!(features.len(), 9);
}
