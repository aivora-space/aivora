use core::fmt;

#[doc = "Canonical structural specification identifier."]
pub const AST_SPEC_ID: &str = "AST-01";

#[doc = "Canonical structural feature dimensionality."]
pub const FEATURE_COUNT: usize = 11;

#[doc = "Structural feature offset within the hybrid representation."]
pub const GLOBAL_FEATURE_OFFSET: usize = 11;

#[doc = "Size of one numerical feature in bytes."]
pub const FEATURE_VALUE_BYTES: usize = core::mem::size_of::<f64>();

#[doc = "Size of the numerical structural feature payload."]
pub const FEATURE_PAYLOAD_BYTES: usize = FEATURE_COUNT * FEATURE_VALUE_BYTES;

#[doc = "Minimum valid feature value."]
pub const FEATURE_MIN_VALUE: f64 = 0.0;

#[doc = "Maximum valid feature value."]
pub const FEATURE_MAX_VALUE: f64 = 1.0;

#[doc = "Absolute numerical parity tolerance."]
pub const FEATURE_PARITY_TOLERANCE: f64 = 1e-12;

#[doc = "Number of cosine similarity features."]
pub const COSINE_FEATURE_COUNT: usize = 7;

#[doc = "Number of Jaccard similarity features."]
pub const JACCARD_FEATURE_COUNT: usize = 2;

#[doc = "Number of normalized difference features."]
pub const DIFFERENCE_FEATURE_COUNT: usize = 2;

#[doc = "Number of similarity-oriented features."]
pub const SIMILARITY_FEATURE_COUNT: usize =
    COSINE_FEATURE_COUNT + JACCARD_FEATURE_COUNT;

#[doc = "Number of distance-oriented features."]
pub const DISTANCE_FEATURE_COUNT: usize = DIFFERENCE_FEATURE_COUNT;

#[doc = "Mathematical operation associated with a structural feature."]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FeatureOperation {
    #[doc = "Cosine similarity."]
    Cosine = 0,
    #[doc = "Jaccard similarity."]
    Jaccard = 1,
    #[doc = "Normalized count difference."]
    NormalizedDifference = 2,
}

#[doc = "Numerical orientation of a structural feature."]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FeatureOrientation {
    #[doc = "Higher values indicate greater structural agreement."]
    Similarity = 0,
    #[doc = "Lower values indicate greater structural agreement."]
    Distance = 1,
}

impl FeatureOrientation {
    #[doc = "Returns the canonical orientation name."]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Similarity => "similarity",
            Self::Distance => "distance",
        }
    }

    #[doc = "Returns whether the orientation represents similarity."]
    pub const fn is_similarity(self) -> bool {
        matches!(self, Self::Similarity)
    }

    #[doc = "Returns whether the orientation represents distance."]
    pub const fn is_distance(self) -> bool {
        matches!(self, Self::Distance)
    }
}

impl FeatureOperation {
    #[doc = "Returns the canonical operation name."]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Cosine => "cosine",
            Self::Jaccard => "jaccard",
            Self::NormalizedDifference => "normalized_difference",
        }
    }

    #[doc = "Returns the numerical orientation of the operation."]
    pub const fn orientation(self) -> FeatureOrientation {
        match self {
            Self::Cosine | Self::Jaccard => FeatureOrientation::Similarity,
            Self::NormalizedDifference => FeatureOrientation::Distance,
        }
    }

    #[doc = "Returns whether the operation represents similarity."]
    pub const fn is_similarity(self) -> bool {
        self.orientation().is_similarity()
    }

    #[doc = "Returns whether the operation represents distance."]
    pub const fn is_distance(self) -> bool {
        self.orientation().is_distance()
    }
}

impl fmt::Display for FeatureOperation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl fmt::Display for FeatureOrientation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

#[doc = "Immutable identities of the canonical structural features."]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum AstFeature {
    #[doc = "F12: node histogram cosine similarity."]
    NodeCosine = 0,
    #[doc = "F13: unique node label Jaccard similarity."]
    NodeJaccard = 1,
    #[doc = "F14: edge histogram cosine similarity."]
    EdgeCosine = 2,
    #[doc = "F15: rooted subtree Jaccard similarity."]
    SubtreeJaccard = 3,
    #[doc = "F16: three-node path histogram cosine similarity."]
    PathCosine = 4,
    #[doc = "F17: depth histogram cosine similarity."]
    DepthCosine = 5,
    #[doc = "F18: normalized node count difference."]
    NodeDifference = 6,
    #[doc = "F19: normalized maximum depth difference."]
    MaxDepthDifference = 7,
    #[doc = "F20: branch signature cosine similarity."]
    BranchCosine = 8,
    #[doc = "F21: loop signature cosine similarity."]
    LoopCosine = 9,
    #[doc = "F22: operator histogram cosine similarity."]
    OperatorCosine = 10,
}

impl AstFeature {
    #[doc = "All structural features in canonical order."]
    pub const ALL: [Self; FEATURE_COUNT] = [
        Self::NodeCosine,
        Self::NodeJaccard,
        Self::EdgeCosine,
        Self::SubtreeJaccard,
        Self::PathCosine,
        Self::DepthCosine,
        Self::NodeDifference,
        Self::MaxDepthDifference,
        Self::BranchCosine,
        Self::LoopCosine,
        Self::OperatorCosine,
    ];

    #[doc = "Returns the zero-based structural feature index."]
    pub const fn index(self) -> usize {
        self as usize
    }

    #[doc = "Returns the zero-based hybrid feature index."]
    pub const fn global_index(self) -> usize {
        GLOBAL_FEATURE_OFFSET + self.index()
    }

    #[doc = "Returns the one-based experimental feature number."]
    pub const fn number(self) -> usize {
        self.global_index() + 1
    }

    #[doc = "Returns the canonical experimental feature identifier."]
    pub const fn id(self) -> &'static str {
        match self {
            Self::NodeCosine => "F12",
            Self::NodeJaccard => "F13",
            Self::EdgeCosine => "F14",
            Self::SubtreeJaccard => "F15",
            Self::PathCosine => "F16",
            Self::DepthCosine => "F17",
            Self::NodeDifference => "F18",
            Self::MaxDepthDifference => "F19",
            Self::BranchCosine => "F20",
            Self::LoopCosine => "F21",
            Self::OperatorCosine => "F22",
        }
    }

    #[doc = "Returns the canonical machine-readable feature name."]
    pub const fn name(self) -> &'static str {
        match self {
            Self::NodeCosine => "ast_node_cosine",
            Self::NodeJaccard => "ast_node_jaccard",
            Self::EdgeCosine => "ast_edge_cosine",
            Self::SubtreeJaccard => "ast_subtree_jaccard",
            Self::PathCosine => "ast_path_cosine",
            Self::DepthCosine => "ast_depth_cosine",
            Self::NodeDifference => "ast_node_difference",
            Self::MaxDepthDifference => "ast_max_depth_difference",
            Self::BranchCosine => "ast_branch_cosine",
            Self::LoopCosine => "ast_loop_cosine",
            Self::OperatorCosine => "ast_operator_cosine",
        }
    }

    #[doc = "Returns the mathematical operation of the feature."]
    pub const fn operation(self) -> FeatureOperation {
        match self {
            Self::NodeJaccard | Self::SubtreeJaccard => {
                FeatureOperation::Jaccard
            }
            Self::NodeDifference | Self::MaxDepthDifference => {
                FeatureOperation::NormalizedDifference
            }
            Self::NodeCosine
            | Self::EdgeCosine
            | Self::PathCosine
            | Self::DepthCosine
            | Self::BranchCosine
            | Self::LoopCosine
            | Self::OperatorCosine => FeatureOperation::Cosine,
        }
    }

    #[doc = "Returns the numerical orientation of the feature."]
    pub const fn orientation(self) -> FeatureOrientation {
        self.operation().orientation()
    }

    #[doc = "Returns whether this feature represents similarity."]
    pub const fn is_similarity(self) -> bool {
        self.orientation().is_similarity()
    }

    #[doc = "Returns whether this feature represents distance."]
    pub const fn is_distance(self) -> bool {
        self.orientation().is_distance()
    }

    #[doc = "Resolves a feature from its local index."]
    pub const fn from_index(index: usize) -> Option<Self> {
        if index < FEATURE_COUNT {
            Some(Self::ALL[index])
        } else {
            None
        }
    }

    #[doc = "Resolves a feature from its hybrid index."]
    pub const fn from_global_index(index: usize) -> Option<Self> {
        if index >= GLOBAL_FEATURE_OFFSET {
            Self::from_index(index - GLOBAL_FEATURE_OFFSET)
        } else {
            None
        }
    }

    #[doc = "Resolves a feature from its experimental number."]
    pub const fn from_number(number: usize) -> Option<Self> {
        if number > 0 {
            Self::from_global_index(number - 1)
        } else {
            None
        }
    }

    #[doc = "Resolves a feature from its exact experimental identifier."]
    pub fn from_id(id: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|feature| feature.id() == id)
    }

    #[doc = "Resolves a feature from its exact canonical name."]
    pub fn from_name(name: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|feature| feature.name() == name)
    }

    #[doc = "Iterates over the canonical structural feature order."]
    pub fn iter() -> impl ExactSizeIterator<Item = Self> + DoubleEndedIterator {
        Self::ALL.into_iter()
    }
}

impl fmt::Display for AstFeature {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl From<AstFeature> for usize {
    fn from(feature: AstFeature) -> Self {
        feature.index()
    }
}

#[doc = "All structural feature identities in canonical order."]
pub const FEATURES: [AstFeature; FEATURE_COUNT] = AstFeature::ALL;

const fn build_feature_names() -> [&'static str; FEATURE_COUNT] {
    let mut names = [""; FEATURE_COUNT];
    let mut index = 0;

    while index < FEATURE_COUNT {
        names[index] = FEATURES[index].name();
        index += 1;
    }

    names
}

const fn build_feature_ids() -> [&'static str; FEATURE_COUNT] {
    let mut ids = [""; FEATURE_COUNT];
    let mut index = 0;

    while index < FEATURE_COUNT {
        ids[index] = FEATURES[index].id();
        index += 1;
    }

    ids
}

#[doc = "Canonical machine-readable structural feature names."]
pub const FEATURE_NAMES: [&str; FEATURE_COUNT] = build_feature_names();

#[doc = "Canonical experimental structural feature identifiers."]
pub const FEATURE_IDS: [&str; FEATURE_COUNT] = build_feature_ids();

const _: () = {
    assert!(FEATURE_COUNT == 11);
    assert!(GLOBAL_FEATURE_OFFSET == 11);
    assert!(FEATURE_VALUE_BYTES == 8);
    assert!(FEATURE_PAYLOAD_BYTES == 88);
    assert!(SIMILARITY_FEATURE_COUNT + DISTANCE_FEATURE_COUNT == FEATURE_COUNT);

    let mut index = 0;
    let mut cosine = 0;
    let mut jaccard = 0;
    let mut difference = 0;

    while index < FEATURE_COUNT {
        let feature = FEATURES[index];

        assert!(feature.index() == index);
        assert!(feature.global_index() == index + 11);
        assert!(feature.number() == index + 12);

        match feature.operation() {
            FeatureOperation::Cosine => cosine += 1,
            FeatureOperation::Jaccard => jaccard += 1,
            FeatureOperation::NormalizedDifference => difference += 1,
        }

        index += 1;
    }

    assert!(cosine == COSINE_FEATURE_COUNT);
    assert!(jaccard == JACCARD_FEATURE_COUNT);
    assert!(difference == DIFFERENCE_FEATURE_COUNT);
};
