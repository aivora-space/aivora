use crate::error::{AstError, AstResult};
use crate::features::{AstFeatures, compute_features};
use crate::node::CanonicalTree;
use crate::profile::{
    StructuralProfile, build_profile, build_profile_from_bytes,
    build_profile_from_source,
};

#[doc = "Extracts the canonical structural features from two Python source strings."]
pub fn extract_features(left: &str, right: &str) -> AstResult<AstFeatures> {
    let left = build_profile_from_source(left)?;
    let right = build_profile_from_source(right)?;

    extract_features_from_profiles(&left, &right)
}

#[doc = "Extracts the canonical structural features from two UTF-8 byte sequences."]
pub fn extract_features_bytes(
    left: &[u8],
    right: &[u8],
) -> AstResult<AstFeatures> {
    let left = build_profile_from_bytes(left)?;
    let right = build_profile_from_bytes(right)?;

    extract_features_from_profiles(&left, &right)
}

#[doc = "Extracts structural features from two previously constructed canonical trees."]
pub fn extract_features_from_trees(
    left: &CanonicalTree,
    right: &CanonicalTree,
) -> AstResult<AstFeatures> {
    if left.node_count() <= 1 || right.node_count() <= 1 {
        return Err(AstError::EmptyModule);
    }

    let left = build_profile(left)?;
    let right = build_profile(right)?;

    extract_features_from_profiles(&left, &right)
}

#[doc = "Extracts structural features from two previously constructed structural profiles."]
pub fn extract_features_from_profiles(
    left: &StructuralProfile,
    right: &StructuralProfile,
) -> AstResult<AstFeatures> {
    if left.node_count() <= 1 || right.node_count() <= 1 {
        return Err(AstError::EmptyModule);
    }

    compute_features(left, right)
}
