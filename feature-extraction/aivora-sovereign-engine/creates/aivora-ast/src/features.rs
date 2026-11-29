use core::ops::Index;

use aivora_math::{
    cosine_similarity, jaccard_similarity, jaccard_similarity_from_counts,
    normalized_difference,
};

use crate::error::{AstError, AstResult};
use crate::profile::StructuralProfile;
use crate::schema::{
    AstFeature, FEATURE_COUNT, FEATURE_MAX_VALUE, FEATURE_MIN_VALUE,
};

#[doc = "Validated numerical representation of the eleven AST-01 features."]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AstFeatures {
    values: [f64; FEATURE_COUNT],
}

impl AstFeatures {
    #[doc = "Constructs a validated structural feature vector."]
    pub fn try_new(values: [f64; FEATURE_COUNT]) -> AstResult<Self> {
        for (index, value) in values.iter().copied().enumerate() {
            if !value.is_finite()
                || !(FEATURE_MIN_VALUE..=FEATURE_MAX_VALUE).contains(&value)
            {
                return Err(AstError::InvalidFeatureValue { index, value });
            }
        }

        Ok(Self { values })
    }

    #[doc = "Constructs a structural feature vector from a numerical slice."]
    pub fn try_from_slice(values: &[f64]) -> AstResult<Self> {
        let array: [f64; FEATURE_COUNT] =
            values
                .try_into()
                .map_err(|_| AstError::InvalidFeatureCount {
                    expected: FEATURE_COUNT,
                    actual: values.len(),
                })?;

        Self::try_new(array)
    }

    #[doc = "Returns the complete canonical numerical array."]
    pub const fn as_array(&self) -> &[f64; FEATURE_COUNT] {
        &self.values
    }

    #[doc = "Returns the numerical array by value."]
    pub const fn into_array(self) -> [f64; FEATURE_COUNT] {
        self.values
    }

    #[doc = "Returns the numerical value of a canonical feature."]
    pub const fn get(&self, feature: AstFeature) -> f64 {
        self.values[feature.index()]
    }

    #[doc = "Iterates over feature identities and numerical values."]
    pub fn entries(
        &self,
    ) -> impl ExactSizeIterator<Item = (AstFeature, f64)> + DoubleEndedIterator + '_
    {
        AstFeature::iter().zip(self.values.iter().copied())
    }
}

impl AsRef<[f64]> for AstFeatures {
    fn as_ref(&self) -> &[f64] {
        &self.values
    }
}

impl Index<AstFeature> for AstFeatures {
    type Output = f64;

    fn index(&self, feature: AstFeature) -> &Self::Output {
        &self.values[feature.index()]
    }
}

impl TryFrom<[f64; FEATURE_COUNT]> for AstFeatures {
    type Error = AstError;

    fn try_from(values: [f64; FEATURE_COUNT]) -> AstResult<Self> {
        Self::try_new(values)
    }
}

impl TryFrom<&[f64]> for AstFeatures {
    type Error = AstError;

    fn try_from(values: &[f64]) -> AstResult<Self> {
        Self::try_from_slice(values)
    }
}

impl From<AstFeatures> for [f64; FEATURE_COUNT] {
    fn from(features: AstFeatures) -> Self {
        features.into_array()
    }
}

impl IntoIterator for AstFeatures {
    type Item = f64;
    type IntoIter = core::array::IntoIter<f64, FEATURE_COUNT>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.into_iter()
    }
}

impl<'a> IntoIterator for &'a AstFeatures {
    type Item = &'a f64;
    type IntoIter = core::slice::Iter<'a, f64>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

#[doc = "Computes the canonical F12-F22 structural feature vector from two profiles."]
pub fn compute_features(
    left: &StructuralProfile,
    right: &StructuralProfile,
) -> AstResult<AstFeatures> {
    let mut values = [0.0; FEATURE_COUNT];

    values[AstFeature::NodeCosine.index()] =
        cosine_similarity(left.nodes(), right.nodes());

    values[AstFeature::NodeJaccard.index()] =
        jaccard_similarity_from_counts(left.nodes(), right.nodes());

    values[AstFeature::EdgeCosine.index()] =
        cosine_similarity(left.edges(), right.edges());

    values[AstFeature::SubtreeJaccard.index()] =
        jaccard_similarity(left.subtrees(), right.subtrees());

    values[AstFeature::PathCosine.index()] =
        cosine_similarity(left.paths(), right.paths());

    values[AstFeature::DepthCosine.index()] =
        cosine_similarity(left.depths(), right.depths());

    values[AstFeature::NodeDifference.index()] =
        normalized_difference(left.node_count(), right.node_count());

    values[AstFeature::MaxDepthDifference.index()] =
        normalized_difference(left.max_depth(), right.max_depth());

    values[AstFeature::BranchCosine.index()] =
        cosine_similarity(left.branches(), right.branches());

    values[AstFeature::LoopCosine.index()] =
        cosine_similarity(left.loops(), right.loops());

    values[AstFeature::OperatorCosine.index()] =
        cosine_similarity(left.operators(), right.operators());

    AstFeatures::try_new(values)
}
