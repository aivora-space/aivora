//! Native gradient boosting inference over handcrafted features.
//!
//! This module implements the canonical gradient boosting
//! experiments of the Aivora Sovereign Engine.
//!
//! # Supported Experiments
//!
//! | Experiment | Representation | Input dimension |
//! |------------|----------------|-----------------|
//! | E02        | Lexical        | 11              |
//! | E05        | Structural     | 11              |
//! | E08        | Hybrid         | 22              |
//!
//! # Mathematical Contract
//!
//! ```text
//! x = convert_f64_to_f32(features)
//! F = initial_score
//!
//! for tree in ensemble:
//!     F = F + learning_rate * tree(x)
//!
//! p = sigmoid(F)
//! y = 1 if p >= threshold else 0
//! ```
//!
//! Regression trees use double-precision split thresholds and
//! leaf values.
//!
//! Canonical numerical inputs are validated in double precision
//! before conversion to single precision.
//!
//! During traversal, each single-precision feature is widened
//! exactly to double precision before comparison with the stored
//! threshold.
//!
//! Equality with the split threshold selects the left child.
//!
//! The learning rate is applied exactly once per regression tree.
//! Contributions are accumulated in their original ensemble order.
//!
//! Explicit fused multiply-add operations are not used.
//!
//! # Structural Integrity
//!
//! Every regression tree contains a root at index zero.
//!
//! Every non-root node has exactly one parent, and all nodes
//! must be reachable from the root.
//!
//! Split nodes contain two distinct child indices, a valid
//! feature index and a finite numerical threshold.
//!
//! Leaf nodes contain one finite regression value.
//!
//! Construction rejects malformed structures, non-finite
//! parameters and configurations exceeding resource limits.
//!
//! # Runtime Characteristics
//!
//! Trees are structurally validated during construction.
//!
//! Numerical parameters and tree topology remain immutable
//! throughout inference.
//!
//! Tree traversal is iterative and bounded.
//!
//! Ordinary inference requires no heap allocation.
//!
//! # Architectural Boundary
//!
//! Model training, tree fitting, threshold optimization,
//! source-code feature extraction and binary artifact persistence
//! are maintained outside this module.

use std::fmt;

use crate::activation::sigmoid_f64;

use crate::error::{
    ComputationStage, InferenceError, InferenceResult, ParameterKind,
    ResourceKind, TreeViolation,
};

use crate::parameters::{
    checked_resource_add, checked_resource_mul, convert_feature_slice_f32,
    validate_computation_f64, validate_parameter_f64, validate_resource_limit,
};

use crate::prediction::{
    BinaryClass, DecisionThreshold, Prediction, PredictionScore,
};

use crate::schema::{
    BOOSTING_PARITY_TOLERANCE, ExperimentId, ExperimentSchema, F64_BYTES,
    HYBRID_FEATURE_COUNT, LEXICAL_FEATURE_COUNT, ModelFamily,
    RepresentationKind, STRUCTURAL_FEATURE_COUNT, validate_experiment_model,
    validate_model_representation, validate_representation_enabled,
};

// ================================================================
// AIVORA AI
// Sovereign Engine / Research Division
//
// Native Gradient Boosting
// ================================================================

// ================================================================
// Canonical Architecture Constants
// ================================================================

/// Canonical gradient boosting experimental identities.
pub const BOOSTING_EXPERIMENTS: [ExperimentId; 3] =
    [ExperimentId::E02, ExperimentId::E05, ExperimentId::E08];

/// Canonical root node index.
pub const TREE_ROOT_INDEX: usize = 0;

/// Maximum tree count in the default research configuration.
pub const DEFAULT_MAX_TREE_COUNT: usize = 128;

/// Maximum tree depth in the default research configuration.
///
/// The root node has depth zero.
pub const DEFAULT_MAX_TREE_DEPTH: usize = 4;

/// Maximum nodes in a complete binary tree of depth four.
pub const DEFAULT_MAX_TREE_NODE_COUNT: usize = 31;

/// Maximum total nodes in the default research ensemble.
pub const DEFAULT_MAX_ENSEMBLE_NODE_COUNT: usize =
    DEFAULT_MAX_TREE_COUNT * DEFAULT_MAX_TREE_NODE_COUNT;

/// Number of ensemble-level floating-point parameters.
///
/// Includes the initial raw score and learning rate.
pub const BOOSTING_GLOBAL_PARAMETER_COUNT: usize = 2;

// ================================================================
// Resource Limits
// ================================================================

/// Logical resource limits applied during ensemble construction.
///
/// Default limits accommodate the canonical research search space.
///
/// Custom limits permit synthetic fixtures and explicitly approved
/// architecture extensions.
///
/// These limits constrain logical tree resources rather than
/// complete process memory consumption.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoostingLimits {
    /// Maximum number of regression trees.
    pub max_trees: usize,

    /// Maximum number of nodes in an individual tree.
    pub max_nodes_per_tree: usize,

    /// Maximum total node count across the ensemble.
    pub max_total_nodes: usize,

    /// Maximum permitted depth, with root depth zero.
    pub max_depth: usize,
}

impl BoostingLimits {
    /// Default resource limits for the research architecture.
    pub const RESEARCH: Self = Self {
        max_trees: DEFAULT_MAX_TREE_COUNT,
        max_nodes_per_tree: DEFAULT_MAX_TREE_NODE_COUNT,
        max_total_nodes: DEFAULT_MAX_ENSEMBLE_NODE_COUNT,
        max_depth: DEFAULT_MAX_TREE_DEPTH,
    };
}

impl Default for BoostingLimits {
    fn default() -> Self {
        Self::RESEARCH
    }
}

// ================================================================
// Regression Tree Node
// ================================================================

/// Numerical regression-tree node.
///
/// Split nodes contain a feature index, threshold and two
/// child indices.
///
/// Leaf nodes contain one regression value.
///
/// The enumeration prevents leaf nodes from independently
/// containing child indices.
///
/// Raw nodes require validation before inference.
#[derive(Clone, Copy, PartialEq)]
pub enum TreeNode {
    /// Internal binary decision node.
    Split {
        /// Canonical local numerical feature index.
        feature: usize,

        /// Double-precision split threshold.
        threshold: f64,

        /// Child selected when the comparison is inclusive.
        left: usize,

        /// Child selected when the comparison is false.
        right: usize,
    },

    /// Terminal regression node.
    Leaf {
        /// Unscaled regression contribution.
        value: f64,
    },
}

impl TreeNode {
    /// Constructs an unvalidated split node.
    #[must_use]
    pub const fn split(
        feature: usize,
        threshold: f64,
        left: usize,
        right: usize,
    ) -> Self {
        Self::Split {
            feature,
            threshold,
            left,
            right,
        }
    }

    /// Constructs an unvalidated terminal leaf.
    #[must_use]
    pub const fn leaf(value: f64) -> Self {
        Self::Leaf { value }
    }

    /// Returns whether this node is a split.
    #[must_use]
    pub const fn is_split(self) -> bool {
        matches!(self, Self::Split { .. })
    }

    /// Returns whether this node is a terminal leaf.
    #[must_use]
    pub const fn is_leaf(self) -> bool {
        matches!(self, Self::Leaf { .. })
    }

    /// Returns the split feature index when present.
    #[must_use]
    pub const fn feature(self) -> Option<usize> {
        match self {
            Self::Split { feature, .. } => Some(feature),
            Self::Leaf { .. } => None,
        }
    }

    /// Returns the split threshold when present.
    #[must_use]
    pub const fn threshold(self) -> Option<f64> {
        match self {
            Self::Split { threshold, .. } => Some(threshold),
            Self::Leaf { .. } => None,
        }
    }

    /// Returns the left and right child indices when present.
    #[must_use]
    pub const fn children(self) -> Option<(usize, usize)> {
        match self {
            Self::Split { left, right, .. } => Some((left, right)),

            Self::Leaf { .. } => None,
        }
    }

    /// Returns the unscaled regression value when present.
    #[must_use]
    pub const fn leaf_value(self) -> Option<f64> {
        match self {
            Self::Split { .. } => None,
            Self::Leaf { value } => Some(value),
        }
    }
}

impl fmt::Debug for TreeNode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Split {
                feature,
                left,
                right,
                ..
            } => f
                .debug_struct("Split")
                .field("feature", feature)
                .field("left", left)
                .field("right", right)
                .finish_non_exhaustive(),

            Self::Leaf { .. } => f.debug_struct("Leaf").finish_non_exhaustive(),
        }
    }
}

// ================================================================
// Tree Validation Statistics
// ================================================================

/// Structural statistics of a validated regression tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeStatistics {
    node_count: usize,
    split_count: usize,
    leaf_count: usize,
    maximum_depth: usize,
}

impl TreeStatistics {
    /// Returns the total number of nodes.
    #[must_use]
    pub const fn node_count(self) -> usize {
        self.node_count
    }

    /// Returns the number of internal split nodes.
    #[must_use]
    pub const fn split_count(self) -> usize {
        self.split_count
    }

    /// Returns the number of terminal leaves.
    #[must_use]
    pub const fn leaf_count(self) -> usize {
        self.leaf_count
    }

    /// Returns the maximum depth, with root depth zero.
    #[must_use]
    pub const fn maximum_depth(self) -> usize {
        self.maximum_depth
    }

    /// Returns the number of floating-point node parameters.
    ///
    /// Each split contributes one threshold and each terminal
    /// leaf contributes one regression value.
    #[must_use]
    pub const fn numerical_parameter_count(self) -> usize {
        self.node_count
    }
}

// ================================================================
// Structural Validation
// ================================================================

fn structure_error(
    tree: usize,
    node: Option<usize>,
    violation: TreeViolation,
) -> InferenceError {
    InferenceError::InvalidTreeStructure {
        tree,
        node,
        violation,
    }
}

fn validate_tree(
    tree: usize,
    nodes: &[TreeNode],
    feature_count: usize,
    limits: BoostingLimits,
) -> InferenceResult<TreeStatistics> {
    let count = nodes.len();

    if count == 0 {
        return Err(InferenceError::InvalidNodeCount {
            tree,
            actual: count,
        });
    }

    validate_resource_limit(
        ResourceKind::TreeNodeCount,
        count,
        limits.max_nodes_per_tree,
    )?;

    // Every non-root node must have exactly one parent.
    //
    // Root nodes cannot be referenced as children.

    let mut parents = Vec::<u8>::new();

    parents.try_reserve_exact(count)?;
    parents.resize(count, 0);

    let mut split_count = 0;
    let mut leaf_count = 0;

    for (index, node) in nodes.iter().enumerate() {
        match *node {
            TreeNode::Leaf { value } => {
                validate_parameter_f64(
                    ParameterKind::TreeLeafValues,
                    index,
                    value,
                )?;

                leaf_count += 1;
            }

            TreeNode::Split {
                feature,
                threshold,
                left,
                right,
            } => {
                split_count += 1;

                validate_parameter_f64(
                    ParameterKind::TreeThresholds,
                    index,
                    threshold,
                )?;

                if feature >= feature_count {
                    return Err(InferenceError::InvalidFeatureIndex {
                        tree,
                        node: index,
                        feature,
                        feature_count,
                    });
                }

                if left == right {
                    return Err(structure_error(
                        tree,
                        Some(index),
                        TreeViolation::DuplicateChildren,
                    ));
                }

                for child in [left, right] {
                    if child >= count {
                        return Err(InferenceError::InvalidChildIndex {
                            tree,
                            node: index,
                            child,
                        });
                    }

                    if child == index {
                        return Err(structure_error(
                            tree,
                            Some(index),
                            TreeViolation::SelfReference,
                        ));
                    }

                    if child == TREE_ROOT_INDEX {
                        return Err(structure_error(
                            tree,
                            Some(child),
                            TreeViolation::MissingRoot,
                        ));
                    }

                    if parents[child] != 0 {
                        return Err(structure_error(
                            tree,
                            Some(child),
                            TreeViolation::MultipleParents,
                        ));
                    }

                    parents[child] = 1;
                }
            }
        }
    }

    // Reject non-root nodes without a parent.

    for (index, &parent_count) in parents.iter().enumerate().skip(1) {
        if parent_count == 0 {
            return Err(structure_error(
                tree,
                Some(index),
                TreeViolation::UnreachableNode,
            ));
        }
    }

    // Iterative depth-first traversal establishes reachability
    // and validates the maximum permitted tree depth.

    let mut visited = Vec::<bool>::new();

    visited.try_reserve_exact(count)?;
    visited.resize(count, false);

    let mut stack = Vec::<(usize, usize)>::new();

    stack.try_reserve_exact(count)?;
    stack.push((TREE_ROOT_INDEX, 0));

    let mut visited_count = 0;
    let mut maximum_depth = 0;

    while let Some((index, depth)) = stack.pop() {
        if visited[index] {
            return Err(structure_error(
                tree,
                Some(index),
                TreeViolation::Cycle,
            ));
        }

        if depth > limits.max_depth {
            return Err(InferenceError::TreeDepthExceeded {
                tree,
                maximum: limits.max_depth,
                actual: depth,
            });
        }

        visited[index] = true;
        visited_count += 1;

        maximum_depth = maximum_depth.max(depth);

        if let TreeNode::Split { left, right, .. } = nodes[index] {
            let child_depth =
                checked_resource_add(ResourceKind::TreeDepth, depth, 1)?;

            stack.push((right, child_depth));
            stack.push((left, child_depth));
        }
    }

    // Reject disconnected components, including disconnected
    // components containing cycles.

    if visited_count != count {
        let unreachable = visited.iter().position(|&value| !value);

        return Err(structure_error(
            tree,
            unreachable,
            TreeViolation::UnreachableNode,
        ));
    }

    Ok(TreeStatistics {
        node_count: count,
        split_count,
        leaf_count,
        maximum_depth,
    })
}

// ================================================================
// Regression Tree Output
// ================================================================

/// Result of traversing a validated regression tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeOutput {
    leaf_index: usize,
    value: f64,
    depth: usize,
}

impl TreeOutput {
    /// Returns the selected terminal node index.
    #[must_use]
    pub const fn leaf_index(self) -> usize {
        self.leaf_index
    }

    /// Returns the unscaled regression value.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.value
    }

    /// Returns the depth of the selected terminal node.
    #[must_use]
    pub const fn depth(self) -> usize {
        self.depth
    }
}

// ================================================================
// Validated Regression Tree
// ================================================================

/// Immutable structurally validated regression tree.
///
/// Construction establishes node reachability, child bounds,
/// feature bounds, numerical finiteness and maximum depth.
///
/// Traversal requires no recursion or heap allocation.
///
/// The owned node collection cannot be modified through the
/// public interface.
#[derive(PartialEq)]
pub struct RegressionTree {
    nodes: Vec<TreeNode>,
    feature_count: usize,
    statistics: TreeStatistics,
}

impl RegressionTree {
    /// Constructs a validated standalone regression tree.
    ///
    /// Standalone diagnostics use tree index zero.
    ///
    /// # Errors
    ///
    /// Returns a structural, numerical, resource or allocation
    /// error.
    pub fn try_new(
        nodes: Vec<TreeNode>,
        feature_count: usize,
        limits: BoostingLimits,
    ) -> InferenceResult<Self> {
        Self::try_new_at(0, nodes, feature_count, limits)
    }

    fn try_new_at(
        tree: usize,
        nodes: Vec<TreeNode>,
        feature_count: usize,
        limits: BoostingLimits,
    ) -> InferenceResult<Self> {
        let statistics = validate_tree(tree, &nodes, feature_count, limits)?;

        Ok(Self {
            nodes,
            feature_count,
            statistics,
        })
    }

    /// Borrows the complete immutable node collection.
    #[must_use]
    pub fn nodes(&self) -> &[TreeNode] {
        &self.nodes
    }

    /// Returns the node at the supplied index.
    #[must_use]
    pub fn node(&self, index: usize) -> Option<&TreeNode> {
        self.nodes.get(index)
    }

    /// Returns the validated numerical input dimension.
    #[must_use]
    pub const fn feature_count(&self) -> usize {
        self.feature_count
    }

    /// Returns the validated structural statistics.
    #[must_use]
    pub const fn statistics(&self) -> TreeStatistics {
        self.statistics
    }

    /// Returns the total number of tree nodes.
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.statistics.node_count()
    }

    /// Returns the number of internal split nodes.
    #[must_use]
    pub const fn split_count(&self) -> usize {
        self.statistics.split_count()
    }

    /// Returns the number of terminal leaves.
    #[must_use]
    pub const fn leaf_count(&self) -> usize {
        self.statistics.leaf_count()
    }

    /// Returns the maximum validated tree depth.
    #[must_use]
    pub const fn maximum_depth(&self) -> usize {
        self.statistics.maximum_depth()
    }

    /// Returns the native storage size of initialized nodes.
    ///
    /// Excludes vector metadata, unused capacity and allocator
    /// overhead.
    #[must_use]
    pub fn native_node_bytes(&self) -> usize {
        size_of_val(self.nodes())
    }

    /// Consumes the tree and returns its owned node collection.
    #[must_use]
    pub fn into_nodes(self) -> Vec<TreeNode> {
        self.nodes
    }

    // Called only after validating input cardinality and
    // numerical finiteness.

    fn evaluate_validated(
        &self,
        tree: usize,
        features: &[f32],
    ) -> InferenceResult<TreeOutput> {
        let mut index = TREE_ROOT_INDEX;

        for depth in 0..=self.maximum_depth() {
            match self.nodes[index] {
                TreeNode::Leaf { value } => {
                    return Ok(TreeOutput {
                        leaf_index: index,
                        value,
                        depth,
                    });
                }

                TreeNode::Split {
                    feature,
                    threshold,
                    left,
                    right,
                } => {
                    let value = f64::from(features[feature]);

                    index = if value <= threshold { left } else { right };
                }
            }
        }

        Err(structure_error(
            tree,
            Some(index),
            TreeViolation::TraversalLimit,
        ))
    }

    /// Traverses the tree using single-precision features.
    ///
    /// Standalone tree inputs must be finite, but they are not
    /// restricted to the canonical handcrafted feature interval.
    ///
    /// # Errors
    ///
    /// Returns a cardinality, numerical input or traversal error.
    pub fn evaluate(&self, features: &[f32]) -> InferenceResult<TreeOutput> {
        if features.len() != self.feature_count {
            return Err(InferenceError::InvalidParameterCount {
                parameter: ParameterKind::TreeThresholds,
                expected: self.feature_count,
                actual: features.len(),
            });
        }

        for (index, &value) in features.iter().enumerate() {
            if !value.is_finite() {
                return Err(InferenceError::NonFiniteInput { index });
            }
        }

        self.evaluate_validated(0, features)
    }
}

impl fmt::Debug for RegressionTree {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RegressionTree")
            .field("feature_count", &self.feature_count)
            .field("statistics", &self.statistics)
            .finish_non_exhaustive()
    }
}

// ================================================================
// Architecture Validation
// ================================================================

fn validate_architecture<const N: usize>(
    experiment: ExperimentId,
) -> InferenceResult<()> {
    validate_experiment_model(experiment, ModelFamily::GradientBoosting)?;

    let representation = experiment.representation();

    validate_model_representation(
        ModelFamily::GradientBoosting,
        representation,
    )?;

    let expected = representation.feature_count().ok_or(
        InferenceError::UnsupportedConfiguration {
            model: ModelFamily::GradientBoosting,
            representation,
        },
    )?;

    if N != expected {
        return Err(InferenceError::InvalidInputCount {
            representation,
            expected,
            actual: N,
        });
    }

    Ok(())
}

/// Validates the gradient boosting learning rate.
///
/// A learning rate must be finite and strictly positive.
///
/// The external experimental pipeline is responsible for
/// enforcing the canonical hyperparameter search space.
///
/// # Errors
///
/// Returns [`InferenceError::InvalidLearningRate`] when the
/// supplied learning rate is invalid.
pub fn validate_learning_rate(learning_rate: f64) -> InferenceResult<f64> {
    if !learning_rate.is_finite() || learning_rate <= 0.0 {
        return Err(InferenceError::InvalidLearningRate);
    }

    Ok(learning_rate)
}

// ================================================================
// Ensemble Statistics
// ================================================================

/// Structural statistics of a validated boosting ensemble.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoostingStatistics {
    tree_count: usize,
    node_count: usize,
    split_count: usize,
    leaf_count: usize,
    maximum_depth: usize,
}

impl BoostingStatistics {
    /// Returns the number of regression trees.
    #[must_use]
    pub const fn tree_count(self) -> usize {
        self.tree_count
    }

    /// Returns the total number of nodes.
    #[must_use]
    pub const fn node_count(self) -> usize {
        self.node_count
    }

    /// Returns the total number of internal split nodes.
    #[must_use]
    pub const fn split_count(self) -> usize {
        self.split_count
    }

    /// Returns the total number of terminal leaves.
    #[must_use]
    pub const fn leaf_count(self) -> usize {
        self.leaf_count
    }

    /// Returns the maximum depth across the ensemble.
    #[must_use]
    pub const fn maximum_depth(self) -> usize {
        self.maximum_depth
    }
}

// ================================================================
// Native Gradient Boosting Output
// ================================================================

/// Validated numerical result of gradient boosting inference.
///
/// Preserves the finite raw ensemble score for independent
/// numerical verification against the reference implementation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoostingOutput {
    logit: f64,
    prediction: Prediction,
}

impl BoostingOutput {
    /// Returns the finite raw ensemble score.
    #[must_use]
    pub const fn logit(self) -> f64 {
        self.logit
    }

    /// Returns the complete validated prediction.
    #[must_use]
    pub const fn prediction(self) -> Prediction {
        self.prediction
    }

    /// Returns the validated sigmoid score.
    #[must_use]
    pub const fn score(self) -> PredictionScore {
        self.prediction.score()
    }

    /// Returns the raw numerical sigmoid score.
    #[must_use]
    pub const fn score_value(self) -> f64 {
        self.prediction.score_value()
    }

    /// Returns the canonical experiment identity.
    #[must_use]
    pub const fn experiment(self) -> ExperimentId {
        self.prediction.experiment()
    }

    /// Returns the applied classification threshold.
    #[must_use]
    pub const fn threshold(self) -> DecisionThreshold {
        self.prediction.threshold()
    }

    /// Returns the predicted binary classification.
    #[must_use]
    pub const fn class(self) -> BinaryClass {
        self.prediction.class()
    }

    /// Returns the canonical numerical class identifier.
    #[must_use]
    pub const fn class_id(self) -> u8 {
        self.prediction.class_id()
    }

    /// Returns whether the predicted classification is positive.
    #[must_use]
    pub const fn is_positive(self) -> bool {
        self.prediction.is_positive()
    }

    /// Returns whether the predicted classification is negative.
    #[must_use]
    pub const fn is_negative(self) -> bool {
        self.prediction.is_negative()
    }

    /// Consumes the output and returns its components.
    #[must_use]
    pub const fn into_parts(self) -> (f64, Prediction) {
        (self.logit, self.prediction)
    }
}

impl From<BoostingOutput> for Prediction {
    fn from(output: BoostingOutput) -> Self {
        output.prediction()
    }
}

impl fmt::Display for BoostingOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: logit={}, score={}, threshold={}, class={}",
            self.experiment(),
            self.logit(),
            self.score(),
            self.threshold(),
            self.class(),
        )
    }
}

// ================================================================
// Individual Tree Contribution
// ================================================================

/// Diagnostic contribution from an individual regression tree.
///
/// Preserves the selected terminal leaf, unscaled regression
/// value, scaled contribution and accumulated ensemble score.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TreeContribution {
    tree_index: usize,
    output: TreeOutput,
    scaled_value: f64,
    accumulated_logit: f64,
}

impl TreeContribution {
    /// Returns the tree's original ensemble position.
    #[must_use]
    pub const fn tree_index(self) -> usize {
        self.tree_index
    }

    /// Returns the selected terminal leaf and regression value.
    #[must_use]
    pub const fn output(self) -> TreeOutput {
        self.output
    }

    /// Returns the unscaled regression value.
    #[must_use]
    pub const fn raw_value(self) -> f64 {
        self.output.value()
    }

    /// Returns the learning-rate-scaled contribution.
    #[must_use]
    pub const fn scaled_value(self) -> f64 {
        self.scaled_value
    }

    /// Returns the accumulated ensemble logit.
    #[must_use]
    pub const fn accumulated_logit(self) -> f64 {
        self.accumulated_logit
    }
}

// ================================================================
// Native Gradient Boosting Model
// ================================================================

/// Immutable native gradient boosting classifier.
///
/// The const generic dimension establishes the canonical
/// handcrafted input dimensionality.
///
/// All regression trees are structurally and numerically validated
/// during construction.
///
/// Raw numerical inference remains available independently of
/// source-code feature extraction.
///
/// # Examples
///
/// ```
/// use aivora_inference::boosting::{
///     BoostingLimits,
///     GradientBoosting,
///     TreeNode,
/// };
/// use aivora_inference::ExperimentId;
///
/// let trees = vec![vec![
///     TreeNode::split(0, 0.5, 1, 2),
///     TreeNode::leaf(-2.0),
///     TreeNode::leaf(2.0),
/// ]];
///
/// let model = GradientBoosting::<11>::try_new(
///     ExperimentId::E02,
///     trees,
///     0.0,
///     0.1,
///     0.5,
///     BoostingLimits::default(),
/// ).unwrap();
///
/// let output = model.forward(&[1.0; 11]).unwrap();
///
/// assert_eq!(output.logit(), 0.2);
/// assert_eq!(output.class_id(), 1);
/// ```
#[derive(PartialEq)]
pub struct GradientBoosting<const N: usize> {
    experiment: ExperimentId,
    trees: Vec<RegressionTree>,
    initial_score: f64,
    learning_rate: f64,
    threshold: DecisionThreshold,
    statistics: BoostingStatistics,
    numerical_parameter_count: usize,
    numerical_parameter_bytes: usize,
}

impl<const N: usize> GradientBoosting<N> {
    // ============================================================
    // Construction
    // ============================================================

    /// Constructs a validated gradient boosting ensemble.
    ///
    /// Input trees must contain unscaled regression leaf values
    /// in their original fitted ensemble order.
    ///
    /// Logical resource limits are checked before temporary
    /// structural validation storage is allocated.
    ///
    /// # Errors
    ///
    /// Returns the first architecture, numerical, structural,
    /// resource or allocation error encountered.
    pub fn try_new(
        experiment: ExperimentId,
        trees: Vec<Vec<TreeNode>>,
        initial_score: f64,
        learning_rate: f64,
        threshold: f64,
        limits: BoostingLimits,
    ) -> InferenceResult<Self> {
        validate_architecture::<N>(experiment)?;

        let initial_score = validate_parameter_f64(
            ParameterKind::BoostingInitialScore,
            0,
            initial_score,
        )?;

        let learning_rate = validate_learning_rate(learning_rate)?;

        let threshold = DecisionThreshold::try_new(threshold)?;

        let tree_count = trees.len();

        if tree_count == 0 {
            return Err(InferenceError::InvalidTreeCount {
                actual: tree_count,
            });
        }

        validate_resource_limit(
            ResourceKind::TreeCount,
            tree_count,
            limits.max_trees,
        )?;

        // Validate logical resource requirements before
        // constructing the validated ensemble.

        let mut node_count = 0;

        for (tree, nodes) in trees.iter().enumerate() {
            if nodes.is_empty() {
                return Err(InferenceError::InvalidNodeCount {
                    tree,
                    actual: 0,
                });
            }

            validate_resource_limit(
                ResourceKind::TreeNodeCount,
                nodes.len(),
                limits.max_nodes_per_tree,
            )?;

            node_count = checked_resource_add(
                ResourceKind::EnsembleNodeCount,
                node_count,
                nodes.len(),
            )?;
        }

        validate_resource_limit(
            ResourceKind::EnsembleNodeCount,
            node_count,
            limits.max_total_nodes,
        )?;

        let numerical_parameter_count = checked_resource_add(
            ResourceKind::ParameterCount,
            node_count,
            BOOSTING_GLOBAL_PARAMETER_COUNT,
        )?;

        let numerical_parameter_bytes = checked_resource_mul(
            ResourceKind::ParameterBytes,
            numerical_parameter_count,
            F64_BYTES,
        )?;

        let mut validated = Vec::new();

        validated.try_reserve_exact(tree_count)?;

        let mut split_count = 0;
        let mut leaf_count = 0;
        let mut maximum_depth = 0;

        for (index, nodes) in trees.into_iter().enumerate() {
            let tree = RegressionTree::try_new_at(index, nodes, N, limits)?;

            split_count += tree.split_count();
            leaf_count += tree.leaf_count();

            maximum_depth = maximum_depth.max(tree.maximum_depth());

            validated.push(tree);
        }

        let statistics = BoostingStatistics {
            tree_count,
            node_count,
            split_count,
            leaf_count,
            maximum_depth,
        };

        Ok(Self {
            experiment,
            trees: validated,
            initial_score,
            learning_rate,
            threshold,
            statistics,
            numerical_parameter_count,
            numerical_parameter_bytes,
        })
    }

    // ============================================================
    // Architecture Metadata
    // ============================================================

    /// Returns the canonical experimental identity.
    #[must_use]
    pub const fn experiment(&self) -> ExperimentId {
        self.experiment
    }

    /// Returns the canonical experimental architecture.
    #[must_use]
    pub const fn schema(&self) -> ExperimentSchema {
        ExperimentSchema::new(self.experiment)
    }

    /// Returns the mathematical model family.
    #[must_use]
    pub const fn model_family(&self) -> ModelFamily {
        ModelFamily::GradientBoosting
    }

    /// Returns the canonical handcrafted representation.
    #[must_use]
    pub fn representation(&self) -> RepresentationKind {
        self.experiment.representation()
    }

    /// Returns the canonical numerical input dimension.
    #[must_use]
    pub const fn feature_count(&self) -> usize {
        N
    }

    /// Returns validated ensemble statistics.
    #[must_use]
    pub const fn statistics(&self) -> BoostingStatistics {
        self.statistics
    }

    /// Returns the number of regression trees.
    #[must_use]
    pub const fn tree_count(&self) -> usize {
        self.statistics.tree_count()
    }

    /// Returns the total number of nodes.
    #[must_use]
    pub const fn node_count(&self) -> usize {
        self.statistics.node_count()
    }

    /// Returns the total number of internal split nodes.
    #[must_use]
    pub const fn split_count(&self) -> usize {
        self.statistics.split_count()
    }

    /// Returns the total number of terminal leaves.
    #[must_use]
    pub const fn leaf_count(&self) -> usize {
        self.statistics.leaf_count()
    }

    /// Returns the maximum depth across the ensemble.
    #[must_use]
    pub const fn maximum_depth(&self) -> usize {
        self.statistics.maximum_depth()
    }

    /// Returns the canonical absolute parity tolerance.
    #[must_use]
    pub const fn parity_tolerance(&self) -> f64 {
        BOOSTING_PARITY_TOLERANCE
    }

    /// Returns whether the source representation route is enabled.
    #[must_use]
    pub fn is_representation_enabled(&self) -> bool {
        self.representation().is_enabled()
    }

    // ============================================================
    // Numerical Parameter Metadata
    // ============================================================

    /// Returns the number of floating-point model parameters.
    ///
    /// Includes the initial score, learning rate, split thresholds
    /// and leaf regression values.
    ///
    /// Excludes integer tree topology and decision threshold.
    #[must_use]
    pub const fn parameter_count(&self) -> usize {
        self.numerical_parameter_count
    }

    /// Returns the raw floating-point parameter payload size.
    ///
    /// This is not the complete serialized model size because
    /// integer topology and artifact metadata are excluded.
    #[must_use]
    pub const fn parameter_payload_bytes(&self) -> usize {
        self.numerical_parameter_bytes
    }

    /// Returns the numerical payload including the threshold.
    ///
    /// # Errors
    ///
    /// Returns a size-overflow error.
    pub fn numerical_payload_bytes(&self) -> InferenceResult<usize> {
        checked_resource_add(
            ResourceKind::ParameterBytes,
            self.parameter_payload_bytes(),
            F64_BYTES,
        )
    }

    /// Returns the initialized native tree-node storage size.
    ///
    /// Excludes vector metadata, unused capacity, allocator
    /// overhead and ensemble-level metadata.
    ///
    /// # Errors
    ///
    /// Returns a size-overflow error.
    pub fn native_node_bytes(&self) -> InferenceResult<usize> {
        checked_resource_mul(
            ResourceKind::ParameterBytes,
            self.node_count(),
            size_of::<TreeNode>(),
        )
    }

    // ============================================================
    // Parameter Access
    // ============================================================

    /// Returns the initial raw ensemble score.
    #[must_use]
    pub const fn initial_score(&self) -> f64 {
        self.initial_score
    }

    /// Returns the validated ensemble learning rate.
    #[must_use]
    pub const fn learning_rate(&self) -> f64 {
        self.learning_rate
    }

    /// Returns the validated decision threshold.
    #[must_use]
    pub const fn threshold(&self) -> DecisionThreshold {
        self.threshold
    }

    /// Returns the raw numerical decision threshold.
    #[must_use]
    pub const fn threshold_value(&self) -> f64 {
        self.threshold.value()
    }

    /// Borrows the complete validated regression-tree ensemble.
    #[must_use]
    pub fn trees(&self) -> &[RegressionTree] {
        &self.trees
    }

    /// Returns the validated tree at the supplied index.
    #[must_use]
    pub fn tree(&self, index: usize) -> Option<&RegressionTree> {
        self.trees.get(index)
    }

    // ============================================================
    // Input Validation
    // ============================================================

    /// Validates the semantic representation identity.
    ///
    /// Equal-dimensional lexical and structural representations
    /// are not interchangeable.
    ///
    /// # Errors
    ///
    /// Returns a representation mismatch error.
    pub fn validate_representation(
        &self,
        actual: RepresentationKind,
    ) -> InferenceResult<()> {
        let expected = self.representation();

        if actual != expected {
            return Err(InferenceError::RepresentationMismatch {
                expected,
                actual,
            });
        }

        Ok(())
    }

    /// Validates availability of the required source route.
    ///
    /// # Errors
    ///
    /// Returns a disabled representation error.
    pub fn validate_representation_route(&self) -> InferenceResult<()> {
        validate_representation_enabled(self.representation())
    }

    /// Validates and converts canonical handcrafted features.
    ///
    /// Validation occurs in the original double-precision
    /// numerical domain before single-precision conversion.
    ///
    /// # Errors
    ///
    /// Returns an input cardinality, numerical domain or
    /// conversion error.
    pub fn prepare_input(&self, features: &[f64]) -> InferenceResult<[f32; N]> {
        convert_feature_slice_f32(self.representation(), features)
    }

    // ============================================================
    // Internal Ensemble Execution
    // ============================================================

    fn accumulate<F>(
        &self,
        features: &[f32; N],
        mut observe: F,
    ) -> InferenceResult<f64>
    where
        F: FnMut(TreeContribution),
    {
        let mut logit = self.initial_score;

        for (index, tree) in self.trees.iter().enumerate() {
            let output = tree.evaluate_validated(index, features)?;

            let scaled_value = validate_computation_f64(
                ComputationStage::BoostingTreeContribution,
                Some(index),
                self.learning_rate * output.value(),
            )?;

            logit = validate_computation_f64(
                ComputationStage::BoostingAccumulation,
                Some(index),
                logit + scaled_value,
            )?;

            observe(TreeContribution {
                tree_index: index,
                output,
                scaled_value,
                accumulated_logit: logit,
            });
        }

        Ok(logit)
    }

    fn prediction_from_logit(
        &self,
        logit: f64,
    ) -> InferenceResult<BoostingOutput> {
        let score = PredictionScore::try_new(sigmoid_f64(logit)?)?;

        let prediction =
            Prediction::new(self.experiment, score, self.threshold);

        Ok(BoostingOutput { logit, prediction })
    }

    // ============================================================
    // Numerical Inference
    // ============================================================

    /// Computes the raw additive ensemble score.
    ///
    /// The caller is responsible for semantic feature ordering
    /// when using the raw numerical interface.
    ///
    /// # Errors
    ///
    /// Returns an input, traversal or numerical computation error.
    pub fn logit(&self, features: &[f64]) -> InferenceResult<f64> {
        let features = self.prepare_input(features)?;

        self.accumulate(&features, |_| {})
    }

    /// Computes the logit from a fixed-dimensional array.
    ///
    /// # Errors
    ///
    /// Returns a numerical inference error.
    pub fn logit_array(&self, features: &[f64; N]) -> InferenceResult<f64> {
        self.logit(features)
    }

    /// Computes the logit with explicit representation identity.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn logit_for_representation(
        &self,
        representation: RepresentationKind,
        features: &[f64],
    ) -> InferenceResult<f64> {
        self.validate_representation(representation)?;

        self.logit(features)
    }

    /// Computes the validated sigmoid classification score.
    ///
    /// The score is not necessarily a calibrated probability.
    ///
    /// # Errors
    ///
    /// Returns a numerical inference error.
    pub fn score(&self, features: &[f64]) -> InferenceResult<PredictionScore> {
        PredictionScore::try_new(sigmoid_f64(self.logit(features)?)?)
    }

    /// Executes the complete gradient boosting forward pass.
    ///
    /// Returns the raw ensemble logit and validated prediction.
    ///
    /// # Errors
    ///
    /// Returns an input, traversal or numerical computation error.
    pub fn forward(&self, features: &[f64]) -> InferenceResult<BoostingOutput> {
        let logit = self.logit(features)?;

        self.prediction_from_logit(logit)
    }

    /// Executes inference over a fixed-dimensional array.
    ///
    /// # Errors
    ///
    /// Returns a numerical inference error.
    pub fn forward_array(
        &self,
        features: &[f64; N],
    ) -> InferenceResult<BoostingOutput> {
        self.forward(features)
    }

    /// Executes inference with explicit representation identity.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn forward_for_representation(
        &self,
        representation: RepresentationKind,
        features: &[f64],
    ) -> InferenceResult<BoostingOutput> {
        self.validate_representation(representation)?;

        self.forward(features)
    }

    // ============================================================
    // Diagnostic Inference
    // ============================================================

    /// Executes inference while observing individual tree results.
    ///
    /// The observer receives each validated contribution in its
    /// original ensemble order.
    ///
    /// The caller controls diagnostic storage.
    ///
    /// Previously observed contributions remain visible if a later
    /// tree produces a numerical error.
    ///
    /// # Errors
    ///
    /// Returns an input, traversal or numerical computation error.
    pub fn forward_with_observer<F>(
        &self,
        features: &[f64],
        observe: F,
    ) -> InferenceResult<BoostingOutput>
    where
        F: FnMut(TreeContribution),
    {
        let features = self.prepare_input(features)?;

        let logit = self.accumulate(&features, observe)?;

        self.prediction_from_logit(logit)
    }

    // ============================================================
    // Prediction Operations
    // ============================================================

    /// Produces a complete validated binary prediction.
    ///
    /// # Errors
    ///
    /// Returns a numerical inference error.
    pub fn predict(&self, features: &[f64]) -> InferenceResult<Prediction> {
        Ok(self.forward(features)?.prediction())
    }

    /// Produces a prediction from a fixed-dimensional array.
    ///
    /// # Errors
    ///
    /// Returns a numerical inference error.
    pub fn predict_array(
        &self,
        features: &[f64; N],
    ) -> InferenceResult<Prediction> {
        self.predict(features)
    }

    /// Produces a prediction with explicit representation identity.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn predict_for_representation(
        &self,
        representation: RepresentationKind,
        features: &[f64],
    ) -> InferenceResult<Prediction> {
        Ok(self
            .forward_for_representation(representation, features)?
            .prediction())
    }

    /// Produces the predicted binary classification.
    ///
    /// # Errors
    ///
    /// Returns a numerical inference error.
    pub fn classify(&self, features: &[f64]) -> InferenceResult<BinaryClass> {
        Ok(self.predict(features)?.class())
    }

    // ============================================================
    // Explicit Threshold Replacement
    // ============================================================

    /// Consumes the model and replaces its decision threshold.
    ///
    /// Tree parameters and experimental identity remain unchanged.
    ///
    /// This operation does not optimize or select a threshold.
    #[must_use]
    pub fn with_threshold(mut self, threshold: DecisionThreshold) -> Self {
        self.threshold = threshold;

        self
    }

    /// Validates and replaces the decision threshold.
    ///
    /// # Errors
    ///
    /// Returns an invalid threshold error.
    pub fn try_with_threshold(self, threshold: f64) -> InferenceResult<Self> {
        Ok(self.with_threshold(DecisionThreshold::try_new(threshold)?))
    }
}

impl<const N: usize> fmt::Debug for GradientBoosting<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GradientBoosting")
            .field("experiment", &self.experiment)
            .field("feature_count", &N)
            .field("statistics", &self.statistics)
            .field("parameter_count", &self.parameter_count())
            .field("parameter_payload_bytes", &self.parameter_payload_bytes())
            .field("threshold", &self.threshold)
            .finish_non_exhaustive()
    }
}

// ================================================================
// Canonical Model Specializations
// ================================================================

/// Gradient boosting over canonical lexical features.
///
/// Corresponds to experiment E02.
pub type LexicalGradientBoosting = GradientBoosting<LEXICAL_FEATURE_COUNT>;

/// Gradient boosting over canonical structural features.
///
/// Corresponds to experiment E05.
pub type StructuralGradientBoosting =
    GradientBoosting<STRUCTURAL_FEATURE_COUNT>;

/// Gradient boosting over canonical hybrid features.
///
/// Corresponds to experiment E08.
pub type HybridGradientBoosting = GradientBoosting<HYBRID_FEATURE_COUNT>;

// ================================================================
// Canonical Model Constructors
// ================================================================

/// Constructs the canonical lexical gradient boosting model.
///
/// # Errors
///
/// Returns an ensemble validation error.
pub fn lexical_gradient_boosting(
    trees: Vec<Vec<TreeNode>>,
    initial_score: f64,
    learning_rate: f64,
    threshold: f64,
    limits: BoostingLimits,
) -> InferenceResult<LexicalGradientBoosting> {
    GradientBoosting::try_new(
        ExperimentId::E02,
        trees,
        initial_score,
        learning_rate,
        threshold,
        limits,
    )
}

/// Constructs the canonical structural gradient boosting model.
///
/// # Errors
///
/// Returns an ensemble validation error.
pub fn structural_gradient_boosting(
    trees: Vec<Vec<TreeNode>>,
    initial_score: f64,
    learning_rate: f64,
    threshold: f64,
    limits: BoostingLimits,
) -> InferenceResult<StructuralGradientBoosting> {
    GradientBoosting::try_new(
        ExperimentId::E05,
        trees,
        initial_score,
        learning_rate,
        threshold,
        limits,
    )
}

/// Constructs the canonical hybrid gradient boosting model.
///
/// # Errors
///
/// Returns an ensemble validation error.
pub fn hybrid_gradient_boosting(
    trees: Vec<Vec<TreeNode>>,
    initial_score: f64,
    learning_rate: f64,
    threshold: f64,
    limits: BoostingLimits,
) -> InferenceResult<HybridGradientBoosting> {
    GradientBoosting::try_new(
        ExperimentId::E08,
        trees,
        initial_score,
        learning_rate,
        threshold,
        limits,
    )
}

// ================================================================
// Canonical Representation Integration
// ================================================================

#[cfg(any(feature = "lexical", feature = "structural", feature = "hybrid",))]
impl<const N: usize> GradientBoosting<N> {
    fn numerical_features<'a>(
        &self,
        input: &'a aivora_representation::ModelInput,
    ) -> InferenceResult<&'a [f64]> {
        self.validate_representation(input.kind())?;

        self.validate_representation_route()?;

        input
            .as_features()
            .ok_or(InferenceError::UnsupportedConfiguration {
                model: ModelFamily::GradientBoosting,
                representation: input.kind(),
            })
    }

    /// Executes inference over a canonical representation.
    ///
    /// # Errors
    ///
    /// Returns a representation, route or numerical inference
    /// error.
    pub fn forward_input(
        &self,
        input: &aivora_representation::ModelInput,
    ) -> InferenceResult<BoostingOutput> {
        self.forward(self.numerical_features(input)?)
    }

    /// Produces a prediction over a canonical representation.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn predict_input(
        &self,
        input: &aivora_representation::ModelInput,
    ) -> InferenceResult<Prediction> {
        Ok(self.forward_input(input)?.prediction())
    }

    /// Executes canonical inference with tree observations.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn forward_input_with_observer<F>(
        &self,
        input: &aivora_representation::ModelInput,
        observe: F,
    ) -> InferenceResult<BoostingOutput>
    where
        F: FnMut(TreeContribution),
    {
        self.forward_with_observer(self.numerical_features(input)?, observe)
    }
}

// ================================================================
// Unit Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: f64 = 1e-14;

    fn assert_close(actual: f64, expected: f64) {
        assert!(
            (actual - expected).abs() <= TOLERANCE,
            "actual={actual}, expected={expected}"
        );
    }

    fn stump(
        feature: usize,
        threshold: f64,
        left: f64,
        right: f64,
    ) -> Vec<TreeNode> {
        vec![
            TreeNode::split(feature, threshold, 1, 2),
            TreeNode::leaf(left),
            TreeNode::leaf(right),
        ]
    }

    fn constant_tree(value: f64) -> Vec<TreeNode> {
        vec![TreeNode::leaf(value)]
    }

    fn analytical_trees() -> Vec<Vec<TreeNode>> {
        vec![
            stump(0, 0.5, -2.0, 2.0),
            stump(1, 0.25, -1.0, 1.0),
            constant_tree(0.5),
        ]
    }

    fn analytical_model() -> LexicalGradientBoosting {
        lexical_gradient_boosting(
            analytical_trees(),
            -0.25,
            0.5,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap()
    }

    fn analytical_features() -> [f64; 11] {
        let mut features = [0.0; 11];

        features[0] = 0.75;
        features[1] = 0.125;

        features
    }

    fn validate_fixture(
        nodes: Vec<TreeNode>,
    ) -> InferenceResult<RegressionTree> {
        RegressionTree::try_new(nodes, 11, BoostingLimits::default())
    }

    fn assert_structure_error(
        result: InferenceResult<RegressionTree>,
        expected: TreeViolation,
    ) {
        assert!(matches!(
            result,
            Err(InferenceError::InvalidTreeStructure {
                violation,
                ..
            }) if violation == expected
        ));
    }

    // ============================================================
    // Canonical Architecture
    // ============================================================

    #[test]
    fn canonical_experiments_are_correct() {
        assert_eq!(
            BOOSTING_EXPERIMENTS,
            [ExperimentId::E02, ExperimentId::E05, ExperimentId::E08,],
        );

        for experiment in BOOSTING_EXPERIMENTS {
            assert_eq!(
                experiment.model_family(),
                ModelFamily::GradientBoosting,
            );
        }
    }

    #[test]
    fn research_limits_are_correct() {
        let limits = BoostingLimits::default();

        assert_eq!(limits.max_trees, 128);
        assert_eq!(limits.max_depth, 4);
        assert_eq!(limits.max_nodes_per_tree, 31);
        assert_eq!(limits.max_total_nodes, 3968);
    }

    #[test]
    fn lexical_model_has_canonical_identity() {
        let model = analytical_model();

        assert_eq!(model.experiment(), ExperimentId::E02);

        assert_eq!(model.representation(), RepresentationKind::Lexical,);

        assert_eq!(model.feature_count(), 11);
    }

    #[test]
    fn structural_model_has_canonical_identity() {
        let model = structural_gradient_boosting(
            analytical_trees(),
            0.0,
            0.1,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert_eq!(model.experiment(), ExperimentId::E05);

        assert_eq!(model.representation(), RepresentationKind::Structural,);

        assert_eq!(model.feature_count(), 11);
    }

    #[test]
    fn hybrid_model_has_canonical_identity() {
        let model = hybrid_gradient_boosting(
            analytical_trees(),
            0.0,
            0.1,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert_eq!(model.experiment(), ExperimentId::E08);

        assert_eq!(model.representation(), RepresentationKind::Hybrid,);

        assert_eq!(model.feature_count(), 22);
    }

    #[test]
    fn nonboosting_experiments_are_rejected() {
        for experiment in ExperimentId::ALL {
            if experiment.model_family() != ModelFamily::GradientBoosting {
                assert!(matches!(
                    GradientBoosting::<11>::try_new(
                        experiment,
                        analytical_trees(),
                        0.0,
                        0.1,
                        0.5,
                        BoostingLimits::default(),
                    ),
                    Err(InferenceError::ModelFamilyMismatch { .. })
                ));
            }
        }
    }

    #[test]
    fn incorrect_canonical_dimension_is_rejected() {
        assert!(matches!(
            GradientBoosting::<22>::try_new(
                ExperimentId::E02,
                analytical_trees(),
                0.0,
                0.1,
                0.5,
                BoostingLimits::default(),
            ),
            Err(InferenceError::InvalidInputCount {
                expected: 11,
                actual: 22,
                ..
            })
        ));
    }

    // ============================================================
    // Node Contracts
    // ============================================================

    #[test]
    fn split_node_exposes_correct_metadata() {
        let node = TreeNode::split(3, 0.25, 1, 2);

        assert!(node.is_split());
        assert!(!node.is_leaf());

        assert_eq!(node.feature(), Some(3));
        assert_eq!(node.threshold(), Some(0.25));
        assert_eq!(node.children(), Some((1, 2)));
        assert_eq!(node.leaf_value(), None);
    }

    #[test]
    fn leaf_node_exposes_correct_metadata() {
        let node = TreeNode::leaf(-2.0);

        assert!(node.is_leaf());
        assert!(!node.is_split());

        assert_eq!(node.leaf_value(), Some(-2.0));
        assert_eq!(node.feature(), None);
        assert_eq!(node.threshold(), None);
        assert_eq!(node.children(), None);
    }

    #[test]
    fn node_debug_redacts_numerical_parameters() {
        let leaf = TreeNode::leaf(12345.125);

        let split = TreeNode::split(0, 98765.25, 1, 2);

        assert!(!format!("{leaf:?}").contains("12345.125"));
        assert!(!format!("{split:?}").contains("98765.25"));
    }

    // ============================================================
    // Valid Tree Construction
    // ============================================================

    #[test]
    fn single_leaf_tree_is_valid() {
        let tree = validate_fixture(constant_tree(2.0)).unwrap();

        assert_eq!(tree.node_count(), 1);
        assert_eq!(tree.leaf_count(), 1);
        assert_eq!(tree.split_count(), 0);
        assert_eq!(tree.maximum_depth(), 0);
    }

    #[test]
    fn decision_stump_is_valid() {
        let tree = validate_fixture(stump(0, 0.5, -1.0, 1.0)).unwrap();

        assert_eq!(tree.node_count(), 3);
        assert_eq!(tree.leaf_count(), 2);
        assert_eq!(tree.split_count(), 1);
        assert_eq!(tree.maximum_depth(), 1);
    }

    #[test]
    fn unbalanced_binary_tree_is_valid() {
        let tree = validate_fixture(vec![
            TreeNode::split(0, 0.5, 1, 2),
            TreeNode::split(1, 0.25, 3, 4),
            TreeNode::leaf(2.0),
            TreeNode::leaf(-2.0),
            TreeNode::leaf(-1.0),
        ])
        .unwrap();

        assert_eq!(tree.node_count(), 5);
        assert_eq!(tree.split_count(), 2);
        assert_eq!(tree.leaf_count(), 3);
        assert_eq!(tree.maximum_depth(), 2);
    }

    #[test]
    fn valid_tree_does_not_require_preorder_storage() {
        let tree = validate_fixture(vec![
            TreeNode::split(0, 0.5, 3, 1),
            TreeNode::leaf(2.0),
            TreeNode::leaf(-2.0),
            TreeNode::split(1, 0.5, 4, 2),
            TreeNode::leaf(-1.0),
        ])
        .unwrap();

        assert_eq!(tree.maximum_depth(), 2);
        assert_eq!(tree.leaf_count(), 3);
    }

    #[test]
    fn full_research_depth_is_supported() {
        let nodes: Vec<_> = (0..31)
            .map(|index| {
                if index < 15 {
                    TreeNode::split(0, 0.5, index * 2 + 1, index * 2 + 2)
                } else {
                    TreeNode::leaf(1.0)
                }
            })
            .collect();

        let tree = validate_fixture(nodes).unwrap();

        assert_eq!(tree.maximum_depth(), 4);
        assert_eq!(tree.node_count(), 31);
        assert_eq!(tree.leaf_count(), 16);
    }

    #[test]
    fn tree_statistics_report_numerical_parameter_count() {
        let tree = validate_fixture(stump(0, 0.5, -1.0, 1.0)).unwrap();

        assert_eq!(tree.statistics().numerical_parameter_count(), 3,);
    }

    // ============================================================
    // Invalid Tree Construction
    // ============================================================

    #[test]
    fn empty_tree_is_rejected() {
        assert!(matches!(
            validate_fixture(Vec::new()),
            Err(InferenceError::InvalidNodeCount { tree: 0, actual: 0 })
        ));
    }

    #[test]
    fn invalid_left_child_is_rejected() {
        assert!(matches!(
            validate_fixture(vec![
                TreeNode::split(0, 0.5, 9, 2),
                TreeNode::leaf(-1.0),
                TreeNode::leaf(1.0),
            ]),
            Err(InferenceError::InvalidChildIndex {
                tree: 0,
                node: 0,
                child: 9,
            })
        ));
    }

    #[test]
    fn invalid_right_child_is_rejected() {
        assert!(matches!(
            validate_fixture(vec![
                TreeNode::split(0, 0.5, 1, usize::MAX),
                TreeNode::leaf(-1.0),
                TreeNode::leaf(1.0),
            ]),
            Err(InferenceError::InvalidChildIndex {
                node: 0,
                child: usize::MAX,
                ..
            })
        ));
    }

    #[test]
    fn self_reference_is_rejected() {
        assert_structure_error(
            validate_fixture(vec![
                TreeNode::split(0, 0.5, 0, 1),
                TreeNode::leaf(1.0),
            ]),
            TreeViolation::SelfReference,
        );
    }

    #[test]
    fn duplicate_children_are_rejected() {
        assert_structure_error(
            validate_fixture(vec![
                TreeNode::split(0, 0.5, 1, 1),
                TreeNode::leaf(1.0),
            ]),
            TreeViolation::DuplicateChildren,
        );
    }

    #[test]
    fn edge_returning_to_root_is_rejected() {
        assert_structure_error(
            validate_fixture(vec![
                TreeNode::split(0, 0.5, 1, 2),
                TreeNode::split(1, 0.5, 0, 3),
                TreeNode::leaf(1.0),
                TreeNode::leaf(-1.0),
            ]),
            TreeViolation::MissingRoot,
        );
    }

    #[test]
    fn multiple_parents_are_rejected() {
        assert_structure_error(
            validate_fixture(vec![
                TreeNode::split(0, 0.5, 1, 2),
                TreeNode::split(1, 0.5, 3, 4),
                TreeNode::split(2, 0.5, 3, 5),
                TreeNode::leaf(-1.0),
                TreeNode::leaf(0.0),
                TreeNode::leaf(1.0),
            ]),
            TreeViolation::MultipleParents,
        );
    }

    #[test]
    fn disconnected_leaf_is_rejected() {
        assert_structure_error(
            validate_fixture(vec![TreeNode::leaf(1.0), TreeNode::leaf(2.0)]),
            TreeViolation::UnreachableNode,
        );
    }

    #[test]
    fn disconnected_cycle_is_rejected() {
        assert_structure_error(
            validate_fixture(vec![
                TreeNode::leaf(1.0),
                TreeNode::split(0, 0.5, 2, 3),
                TreeNode::split(1, 0.5, 1, 4),
                TreeNode::leaf(-1.0),
                TreeNode::leaf(2.0),
            ]),
            TreeViolation::UnreachableNode,
        );
    }

    #[test]
    fn invalid_feature_index_is_rejected() {
        assert!(matches!(
            validate_fixture(stump(11, 0.5, -1.0, 1.0),),
            Err(InferenceError::InvalidFeatureIndex {
                tree: 0,
                node: 0,
                feature: 11,
                feature_count: 11,
            })
        ));
    }

    #[test]
    fn maximum_integer_feature_index_is_rejected() {
        assert!(validate_fixture(stump(usize::MAX, 0.5, -1.0, 1.0),).is_err());
    }

    #[test]
    fn nonfinite_threshold_is_rejected() {
        for threshold in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                validate_fixture(stump(0, threshold, -1.0, 1.0),),
                Err(InferenceError::NonFiniteParameter {
                    parameter: ParameterKind::TreeThresholds,
                    index: 0,
                })
            ));
        }
    }

    #[test]
    fn nonfinite_leaf_value_is_rejected() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                validate_fixture(stump(0, 0.5, -1.0, value),),
                Err(InferenceError::NonFiniteParameter {
                    parameter: ParameterKind::TreeLeafValues,
                    index: 2,
                })
            ));
        }
    }

    #[test]
    fn excessive_tree_depth_is_rejected() {
        let limits = BoostingLimits {
            max_depth: 0,
            ..BoostingLimits::default()
        };

        assert!(matches!(
            RegressionTree::try_new(stump(0, 0.5, -1.0, 1.0), 11, limits,),
            Err(InferenceError::TreeDepthExceeded {
                tree: 0,
                maximum: 0,
                actual: 1,
            })
        ));
    }

    #[test]
    fn excessive_node_count_is_rejected() {
        let limits = BoostingLimits {
            max_nodes_per_tree: 2,
            ..BoostingLimits::default()
        };

        assert!(matches!(
            RegressionTree::try_new(stump(0, 0.5, -1.0, 1.0), 11, limits,),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::TreeNodeCount,
                maximum: 2,
                actual: 3,
            })
        ));
    }

    // ============================================================
    // Regression Tree Traversal
    // ============================================================

    #[test]
    fn root_leaf_returns_constant_value() {
        let tree = validate_fixture(constant_tree(2.5)).unwrap();

        let output = tree.evaluate(&[0.0; 11]).unwrap();

        assert_eq!(output.value(), 2.5);
        assert_eq!(output.leaf_index(), 0);
        assert_eq!(output.depth(), 0);
    }

    #[test]
    fn value_below_split_selects_left_child() {
        let tree = validate_fixture(stump(0, 0.5, -2.0, 2.0)).unwrap();

        let output = tree.evaluate(&[0.25; 11]).unwrap();

        assert_eq!(output.value(), -2.0);
        assert_eq!(output.leaf_index(), 1);
        assert_eq!(output.depth(), 1);
    }

    #[test]
    fn value_equal_to_split_selects_left_child() {
        let tree = validate_fixture(stump(0, 0.5, -2.0, 2.0)).unwrap();

        let output = tree.evaluate(&[0.5; 11]).unwrap();

        assert_eq!(output.value(), -2.0);
        assert_eq!(output.leaf_index(), 1);
    }

    #[test]
    fn value_above_split_selects_right_child() {
        let tree = validate_fixture(stump(0, 0.5, -2.0, 2.0)).unwrap();

        let output = tree.evaluate(&[0.75; 11]).unwrap();

        assert_eq!(output.value(), 2.0);
        assert_eq!(output.leaf_index(), 2);
    }

    #[test]
    fn nested_tree_visits_correct_terminal_node() {
        let tree = validate_fixture(vec![
            TreeNode::split(0, 0.5, 1, 2),
            TreeNode::split(1, 0.25, 3, 4),
            TreeNode::leaf(2.0),
            TreeNode::leaf(-2.0),
            TreeNode::leaf(-1.0),
        ])
        .unwrap();

        let mut features = [0.0_f32; 11];

        features[0] = 0.25;
        features[1] = 0.75;

        let output = tree.evaluate(&features).unwrap();

        assert_eq!(output.leaf_index(), 4);
        assert_eq!(output.value(), -1.0);
        assert_eq!(output.depth(), 2);
    }

    #[test]
    fn standalone_tree_rejects_nonfinite_input() {
        let tree = validate_fixture(constant_tree(1.0)).unwrap();

        let mut features = [0.0_f32; 11];

        features[4] = f32::NAN;

        assert!(matches!(
            tree.evaluate(&features),
            Err(InferenceError::NonFiniteInput { index: 4 })
        ));
    }

    #[test]
    fn standalone_tree_rejects_incorrect_input_count() {
        let tree = validate_fixture(constant_tree(1.0)).unwrap();

        assert!(tree.evaluate(&[0.0; 10]).is_err());
        assert!(tree.evaluate(&[0.0; 12]).is_err());
    }

    #[test]
    fn tree_nodes_round_trip() {
        let original = stump(0, 0.5, -1.0, 1.0);

        let tree = validate_fixture(original.clone()).unwrap();

        assert_eq!(tree.into_nodes(), original);
    }

    #[test]
    fn invalid_node_access_returns_none() {
        let tree = validate_fixture(constant_tree(1.0)).unwrap();

        assert!(tree.node(1).is_none());
        assert!(tree.node(usize::MAX).is_none());
    }

    // ============================================================
    // Ensemble Parameter Validation
    // ============================================================

    #[test]
    fn empty_ensemble_is_rejected() {
        assert!(matches!(
            lexical_gradient_boosting(
                Vec::new(),
                0.0,
                0.1,
                0.5,
                BoostingLimits::default(),
            ),
            Err(InferenceError::InvalidTreeCount { actual: 0 })
        ));
    }

    #[test]
    fn nonfinite_initial_score_is_rejected() {
        for initial_score in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                lexical_gradient_boosting(
                    analytical_trees(),
                    initial_score,
                    0.1,
                    0.5,
                    BoostingLimits::default(),
                ),
                Err(InferenceError::NonFiniteParameter {
                    parameter: ParameterKind::BoostingInitialScore,
                    index: 0,
                })
            ));
        }
    }

    #[test]
    fn positive_learning_rates_are_valid() {
        for rate in [f64::from_bits(1), 0.05, 0.1, 1.0, 2.0] {
            assert_eq!(validate_learning_rate(rate).unwrap(), rate,);
        }
    }

    #[test]
    fn invalid_learning_rates_are_rejected() {
        for rate in
            [-1.0, -0.0, 0.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        {
            assert!(matches!(
                validate_learning_rate(rate),
                Err(InferenceError::InvalidLearningRate)
            ));
        }
    }

    #[test]
    fn invalid_threshold_is_rejected() {
        for threshold in [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        {
            assert!(matches!(
                lexical_gradient_boosting(
                    analytical_trees(),
                    0.0,
                    0.1,
                    threshold,
                    BoostingLimits::default(),
                ),
                Err(InferenceError::InvalidThreshold)
            ));
        }
    }

    #[test]
    fn tree_count_limit_is_enforced() {
        let limits = BoostingLimits {
            max_trees: 2,
            ..BoostingLimits::default()
        };

        assert!(matches!(
            lexical_gradient_boosting(
                analytical_trees(),
                0.0,
                0.1,
                0.5,
                limits,
            ),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::TreeCount,
                maximum: 2,
                actual: 3,
            })
        ));
    }

    #[test]
    fn aggregate_node_limit_is_enforced() {
        let limits = BoostingLimits {
            max_total_nodes: 6,
            ..BoostingLimits::default()
        };

        assert!(matches!(
            lexical_gradient_boosting(
                analytical_trees(),
                0.0,
                0.1,
                0.5,
                limits,
            ),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::EnsembleNodeCount,
                maximum: 6,
                actual: 7,
            })
        ));
    }

    #[test]
    fn exact_resource_limits_are_accepted() {
        let limits = BoostingLimits {
            max_trees: 3,
            max_nodes_per_tree: 3,
            max_total_nodes: 7,
            max_depth: 1,
        };

        assert!(
            lexical_gradient_boosting(
                analytical_trees(),
                0.0,
                0.1,
                0.5,
                limits,
            )
            .is_ok()
        );
    }

    #[test]
    fn structural_error_preserves_ensemble_tree_index() {
        let trees = vec![
            constant_tree(1.0),
            constant_tree(2.0),
            stump(11, 0.5, -1.0, 1.0),
        ];

        assert!(matches!(
            lexical_gradient_boosting(
                trees,
                0.0,
                0.1,
                0.5,
                BoostingLimits::default(),
            ),
            Err(InferenceError::InvalidFeatureIndex {
                tree: 2,
                node: 0,
                feature: 11,
                feature_count: 11,
            })
        ));
    }

    #[test]
    fn empty_later_tree_preserves_tree_index() {
        let trees = vec![constant_tree(1.0), Vec::new()];

        assert!(matches!(
            lexical_gradient_boosting(
                trees,
                0.0,
                0.1,
                0.5,
                BoostingLimits::default(),
            ),
            Err(InferenceError::InvalidNodeCount { tree: 1, actual: 0 })
        ));
    }

    // ============================================================
    // Ensemble Statistics
    // ============================================================

    #[test]
    fn ensemble_statistics_are_exact() {
        let model = analytical_model();

        assert_eq!(model.tree_count(), 3);
        assert_eq!(model.node_count(), 7);
        assert_eq!(model.split_count(), 2);
        assert_eq!(model.leaf_count(), 5);
        assert_eq!(model.maximum_depth(), 1);
    }

    #[test]
    fn numerical_parameter_count_is_exact() {
        let model = analytical_model();

        assert_eq!(model.parameter_count(), 9);
        assert_eq!(model.parameter_payload_bytes(), 72);

        assert_eq!(model.numerical_payload_bytes().unwrap(), 80,);
    }

    #[test]
    fn native_node_storage_is_reported_separately() {
        let model = analytical_model();

        let expected: usize = model
            .trees()
            .iter()
            .map(RegressionTree::native_node_bytes)
            .sum();

        assert_eq!(model.native_node_bytes().unwrap(), expected,);
    }

    #[test]
    fn invalid_tree_access_returns_none() {
        let model = analytical_model();

        assert!(model.tree(3).is_none());
        assert!(model.tree(usize::MAX).is_none());
    }

    #[test]
    fn schema_preserves_variable_parameter_contract() {
        let model = analytical_model();

        assert_eq!(model.schema().parameter_count(), None);

        assert_eq!(model.schema().parameter_payload_bytes(), None,);
    }

    // ============================================================
    // Numerical Input Validation
    // ============================================================

    #[test]
    fn model_rejects_short_input() {
        assert!(matches!(
            analytical_model().forward(&[0.0; 10]),
            Err(InferenceError::InvalidInputCount {
                expected: 11,
                actual: 10,
                ..
            })
        ));
    }

    #[test]
    fn model_rejects_long_input() {
        assert!(matches!(
            analytical_model().forward(&[0.0; 12]),
            Err(InferenceError::InvalidInputCount {
                expected: 11,
                actual: 12,
                ..
            })
        ));
    }

    #[test]
    fn nonfinite_features_are_rejected_at_every_position() {
        let model = analytical_model();

        for index in 0..11 {
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut features = [0.0; 11];

                features[index] = value;

                assert!(matches!(
                    model.forward(&features),
                    Err(InferenceError::NonFiniteInput {
                        index: actual,
                    }) if actual == index
                ));
            }
        }
    }

    #[test]
    fn out_of_domain_features_are_rejected() {
        let model = analytical_model();

        for value in [-0.1, 1.1] {
            let mut features = [0.0; 11];

            features[3] = value;

            assert!(matches!(
                model.forward(&features),
                Err(InferenceError::InvalidInputValue { index: 3 })
            ));
        }
    }

    #[test]
    fn validation_precedes_single_precision_conversion() {
        let model = analytical_model();

        let mut features = [0.0; 11];

        features[0] = f64::from_bits(1.0_f64.to_bits() + 1);

        assert_eq!(features[0] as f32, 1.0);

        assert!(matches!(
            model.forward(&features),
            Err(InferenceError::InvalidInputValue { index: 0 })
        ));
    }

    #[test]
    fn semantic_representation_mismatch_is_rejected() {
        let model = analytical_model();

        assert!(matches!(
            model.forward_for_representation(
                RepresentationKind::Structural,
                &[0.0; 11],
            ),
            Err(InferenceError::RepresentationMismatch {
                expected: RepresentationKind::Lexical,
                actual: RepresentationKind::Structural,
            })
        ));
    }

    #[test]
    fn representation_validation_precedes_numeric_validation() {
        let model = analytical_model();

        assert!(matches!(
            model.forward_for_representation(
                RepresentationKind::Structural,
                &[f64::NAN],
            ),
            Err(InferenceError::RepresentationMismatch { .. })
        ));
    }

    // ============================================================
    // Reference-Compatible Split Precision
    // ============================================================

    #[test]
    fn split_comparison_uses_converted_f32_input() {
        let model = lexical_gradient_boosting(
            vec![stump(0, 0.5, -1.0, 1.0)],
            0.0,
            1.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        let mut features = [0.0; 11];

        features[0] = f64::from_bits(0.5_f64.to_bits() + 1);

        assert!(features[0] > 0.5);
        assert_eq!(features[0] as f32, 0.5);

        assert_eq!(model.logit(&features).unwrap(), -1.0);
    }

    #[test]
    fn split_threshold_retains_double_precision() {
        let threshold = f64::from_bits(0.5_f64.to_bits() - 1);

        let model = lexical_gradient_boosting(
            vec![stump(0, threshold, -1.0, 1.0)],
            0.0,
            1.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert_eq!(threshold as f32, 0.5);

        assert_eq!(model.logit(&[0.5; 11]).unwrap(), 1.0);
    }

    #[test]
    fn next_representable_f32_above_split_selects_right() {
        let model = lexical_gradient_boosting(
            vec![stump(0, 0.5, -1.0, 1.0)],
            0.0,
            1.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        let value = f32::from_bits(0.5_f32.to_bits() + 1);

        let features = [f64::from(value); 11];

        assert_eq!(model.logit(&features).unwrap(), 1.0);
    }

    // ============================================================
    // Analytical Forward Pass
    // ============================================================

    #[test]
    fn analytical_ensemble_logit_is_correct() {
        let model = analytical_model();

        let output = model.forward(&analytical_features()).unwrap();

        // F = -0.25 + 0.5(2) + 0.5(-1) + 0.5(0.5)
        // F = 0.5

        assert_eq!(output.logit(), 0.5);

        assert_close(output.score_value(), 0.622_459_331_201_854_6);

        assert!(output.is_positive());
    }

    #[test]
    fn learning_rate_is_applied_exactly_once() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(4.0)],
            0.0,
            0.25,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert_eq!(model.logit(&[0.0; 11]).unwrap(), 1.0,);
    }

    #[test]
    fn initial_raw_score_is_not_scaled() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(0.0)],
            2.0,
            0.1,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert_eq!(model.logit(&[0.0; 11]).unwrap(), 2.0,);
    }

    #[test]
    fn every_tree_contributes_to_ensemble_score() {
        let trees =
            vec![constant_tree(1.0), constant_tree(2.0), constant_tree(3.0)];

        let model = lexical_gradient_boosting(
            trees,
            0.0,
            0.5,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert_eq!(model.logit(&[0.0; 11]).unwrap(), 3.0,);
    }

    #[test]
    fn ensemble_preserves_original_accumulation_order() {
        let trees = vec![
            constant_tree(1e16),
            constant_tree(1.0),
            constant_tree(-1e16),
        ];

        let model = lexical_gradient_boosting(
            trees,
            0.0,
            1.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert_eq!(model.logit(&[0.0; 11]).unwrap(), 0.0,);
    }

    #[test]
    fn initial_score_precedes_tree_contributions() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(1e16), constant_tree(-1e16)],
            1.0,
            1.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert_eq!(model.logit(&[0.0; 11]).unwrap(), 0.0,);
    }

    #[test]
    fn every_lexical_feature_can_control_a_split() {
        for feature in 0..11 {
            let model = lexical_gradient_boosting(
                vec![stump(feature, 0.5, -1.0, 1.0)],
                0.0,
                1.0,
                0.5,
                BoostingLimits::default(),
            )
            .unwrap();

            let mut features = [0.0; 11];

            features[feature] = 1.0;

            assert_eq!(model.logit(&features).unwrap(), 1.0,);
        }
    }

    #[test]
    fn every_hybrid_feature_can_control_a_split() {
        for feature in 0..22 {
            let model = hybrid_gradient_boosting(
                vec![stump(feature, 0.5, -1.0, 1.0)],
                0.0,
                1.0,
                0.5,
                BoostingLimits::default(),
            )
            .unwrap();

            let mut features = [0.0; 22];

            features[feature] = 1.0;

            assert_eq!(model.logit(&features).unwrap(), 1.0,);
        }
    }

    // ============================================================
    // Numerical Integrity
    // ============================================================

    #[test]
    fn scaled_tree_contribution_overflow_is_rejected() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(f64::MAX)],
            0.0,
            2.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert!(matches!(
            model.forward(&[0.0; 11]),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::BoostingTreeContribution,
                index: Some(0),
            })
        ));
    }

    #[test]
    fn ensemble_accumulation_overflow_is_rejected() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(f64::MAX)],
            f64::MAX,
            1.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert!(matches!(
            model.forward(&[0.0; 11]),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::BoostingAccumulation,
                index: Some(0),
            })
        ));
    }

    #[test]
    fn later_tree_overflow_preserves_tree_index() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(0.0), constant_tree(f64::MAX)],
            0.0,
            2.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert!(matches!(
            model.forward(&[0.0; 11]),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::BoostingTreeContribution,
                index: Some(1),
            })
        ));
    }

    #[test]
    fn maximum_finite_ensemble_score_is_valid() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(0.0)],
            f64::MAX,
            1.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), f64::MAX);
        assert_eq!(output.score_value(), 1.0);
    }

    #[test]
    fn minimum_finite_ensemble_score_is_valid() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(0.0)],
            f64::MIN,
            1.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), f64::MIN);
        assert_eq!(output.score_value(), 0.0);
    }

    // ============================================================
    // Classification Contract
    // ============================================================

    #[test]
    fn score_equal_to_threshold_is_positive() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(0.0)],
            0.0,
            0.1,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), 0.0);
        assert_eq!(output.score_value(), 0.5);
        assert_eq!(output.class(), BinaryClass::Positive);

        assert!(output.prediction().is_on_boundary());
    }

    #[test]
    fn negative_logit_produces_negative_classification() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(-2.0)],
            0.0,
            1.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), -2.0);
        assert!(output.is_negative());
    }

    #[test]
    fn threshold_replacement_preserves_logit_and_score() {
        let model = analytical_model();

        let features = analytical_features();

        let original = model.forward(&features).unwrap();

        let changed = model.with_threshold(DecisionThreshold::MAX);

        let modified = changed.forward(&features).unwrap();

        assert_eq!(original.logit(), modified.logit());
        assert_eq!(original.score(), modified.score());

        assert!(original.is_positive());
        assert!(modified.is_negative());
    }

    #[test]
    fn invalid_replacement_threshold_is_rejected() {
        assert!(matches!(
            analytical_model().try_with_threshold(f64::NAN),
            Err(InferenceError::InvalidThreshold)
        ));
    }

    #[test]
    fn zero_threshold_accepts_saturated_zero_score() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(-1000.0)],
            0.0,
            1.0,
            0.0,
            BoostingLimits::default(),
        )
        .unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.score_value(), 0.0);
        assert!(output.is_positive());
    }

    #[test]
    fn unit_threshold_accepts_saturated_unit_score() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(1000.0)],
            0.0,
            1.0,
            1.0,
            BoostingLimits::default(),
        )
        .unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.score_value(), 1.0);
        assert!(output.is_positive());
    }

    // ============================================================
    // Diagnostic Observations
    // ============================================================

    #[test]
    fn observer_receives_every_tree_in_original_order() {
        let model = analytical_model();

        let mut observations = Vec::new();

        let output = model
            .forward_with_observer(&analytical_features(), |contribution| {
                observations.push(contribution)
            })
            .unwrap();

        assert_eq!(observations.len(), 3);

        for (index, contribution) in observations.iter().enumerate() {
            assert_eq!(contribution.tree_index(), index);
        }

        assert_eq!(observations[2].accumulated_logit(), output.logit(),);
    }

    #[test]
    fn observer_preserves_raw_and_scaled_values() {
        let model = analytical_model();

        let mut observations = Vec::new();

        model
            .forward_with_observer(&analytical_features(), |contribution| {
                observations.push(contribution)
            })
            .unwrap();

        assert_eq!(observations[0].raw_value(), 2.0);
        assert_eq!(observations[0].scaled_value(), 1.0);

        assert_eq!(observations[0].output().leaf_index(), 2,);

        assert_eq!(observations[1].raw_value(), -1.0);
        assert_eq!(observations[1].scaled_value(), -0.5);

        assert_eq!(observations[1].output().leaf_index(), 1,);

        assert_eq!(observations[2].raw_value(), 0.5);
        assert_eq!(observations[2].scaled_value(), 0.25);
    }

    #[test]
    fn observer_preserves_intermediate_ensemble_scores() {
        let model = analytical_model();

        let mut scores = Vec::new();

        model
            .forward_with_observer(&analytical_features(), |contribution| {
                scores.push(contribution.accumulated_logit());
            })
            .unwrap();

        assert_eq!(scores, vec![0.75, 0.25, 0.5]);
    }

    #[test]
    fn observer_does_not_change_numerical_execution() {
        let model = analytical_model();

        let features = analytical_features();

        let observed = model.forward_with_observer(&features, |_| {}).unwrap();

        assert_eq!(observed, model.forward(&features).unwrap(),);
    }

    #[test]
    fn invalid_input_does_not_invoke_observer() {
        let model = analytical_model();

        let mut count = 0;

        let result =
            model.forward_with_observer(&[f64::NAN; 11], |_| count += 1);

        assert!(result.is_err());
        assert_eq!(count, 0);
    }

    #[test]
    fn observer_preserves_prior_valid_contributions_on_error() {
        let model = lexical_gradient_boosting(
            vec![constant_tree(1.0), constant_tree(f64::MAX)],
            0.0,
            2.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        let mut observations = Vec::new();

        let result = model.forward_with_observer(&[0.0; 11], |contribution| {
            observations.push(contribution)
        });

        assert!(result.is_err());

        assert_eq!(observations.len(), 1);

        assert_eq!(observations[0].accumulated_logit(), 2.0,);
    }

    // ============================================================
    // Public Prediction Integration
    // ============================================================

    #[test]
    fn public_forward_operations_agree() {
        let model = analytical_model();

        let features = analytical_features();

        let output = model.forward(&features).unwrap();

        assert_eq!(output.logit(), model.logit(&features).unwrap(),);

        assert_eq!(output.score(), model.score(&features).unwrap(),);

        assert_eq!(output.prediction(), model.predict(&features).unwrap(),);

        assert_eq!(output.class(), model.classify(&features).unwrap(),);
    }

    #[test]
    fn fixed_array_and_slice_operations_agree() {
        let model = analytical_model();

        let features = analytical_features();

        assert_eq!(
            model.logit_array(&features).unwrap(),
            model.logit(&features).unwrap(),
        );

        assert_eq!(
            model.forward_array(&features).unwrap(),
            model.forward(&features).unwrap(),
        );

        assert_eq!(
            model.predict_array(&features).unwrap(),
            model.predict(&features).unwrap(),
        );
    }

    #[test]
    fn forward_output_preserves_experiment_identity() {
        let model = analytical_model();

        let output = model.forward(&analytical_features()).unwrap();

        assert_eq!(output.experiment(), ExperimentId::E02);

        assert_eq!(
            output.prediction().model_family(),
            ModelFamily::GradientBoosting,
        );

        assert_eq!(
            output.prediction().representation(),
            RepresentationKind::Lexical,
        );
    }

    #[test]
    fn output_converts_to_validated_prediction() {
        let output =
            analytical_model().forward(&analytical_features()).unwrap();

        assert_eq!(Prediction::from(output), output.prediction(),);
    }

    #[test]
    fn analytical_prediction_satisfies_parity_contract() {
        let output =
            analytical_model().forward(&analytical_features()).unwrap();

        let reference = Prediction::try_new(
            ExperimentId::E02,
            0.622_459_331_201_854_6,
            0.5,
        )
        .unwrap();

        let parity = output.prediction().compare(reference).unwrap();

        assert!(parity.is_complete());
    }

    #[test]
    fn model_uses_canonical_parity_tolerance() {
        let model = analytical_model();

        assert_eq!(model.parity_tolerance(), 1e-8);

        assert_eq!(
            model.schema().parity_tolerance(),
            Some(model.parity_tolerance()),
        );
    }

    // ============================================================
    // Independent Mathematical Execution
    // ============================================================

    #[test]
    fn raw_inference_requires_no_extraction_route() {
        let model = analytical_model();

        assert!(model.forward(&[0.5; 11]).is_ok());
    }

    #[test]
    fn route_availability_matches_schema() {
        let model = analytical_model();

        assert_eq!(
            model.validate_representation_route().is_ok(),
            model.is_representation_enabled(),
        );
    }

    // ============================================================
    // Canonical Representation Integration
    // ============================================================

    #[cfg(feature = "lexical")]
    #[test]
    fn canonical_lexical_input_matches_raw_inference() {
        let model = analytical_model();

        let features = analytical_features();

        let input = aivora_representation::ModelInput::try_from_features(
            RepresentationKind::Lexical,
            &features,
        )
        .unwrap();

        assert_eq!(
            model.forward_input(&input).unwrap(),
            model.forward(&features).unwrap(),
        );
    }

    #[cfg(feature = "structural")]
    #[test]
    fn canonical_structural_input_matches_raw_inference() {
        let model = structural_gradient_boosting(
            analytical_trees(),
            -0.25,
            0.5,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        let features = analytical_features();

        let input = aivora_representation::ModelInput::try_from_features(
            RepresentationKind::Structural,
            &features,
        )
        .unwrap();

        assert_eq!(
            model.predict_input(&input).unwrap(),
            model.predict(&features).unwrap(),
        );
    }

    #[cfg(feature = "hybrid")]
    #[test]
    fn canonical_hybrid_input_matches_raw_inference() {
        let model = hybrid_gradient_boosting(
            analytical_trees(),
            -0.25,
            0.5,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        let features = [0.5; 22];

        let input = aivora_representation::ModelInput::try_from_features(
            RepresentationKind::Hybrid,
            &features,
        )
        .unwrap();

        assert_eq!(
            model.forward_input(&input).unwrap(),
            model.forward(&features).unwrap(),
        );
    }

    #[cfg(feature = "structural")]
    #[test]
    fn typed_structural_input_is_rejected_by_lexical_model() {
        let model = analytical_model();

        let input = aivora_representation::ModelInput::try_from_features(
            RepresentationKind::Structural,
            &[0.5; 11],
        )
        .unwrap();

        assert!(matches!(
            model.forward_input(&input),
            Err(InferenceError::RepresentationMismatch {
                expected: RepresentationKind::Lexical,
                actual: RepresentationKind::Structural,
            })
        ));
    }

    // ============================================================
    // Determinism and Thread Safety
    // ============================================================

    #[test]
    fn model_supports_thread_safe_ownership() {
        fn assert_type<T: Send + Sync>() {}

        assert_type::<TreeNode>();
        assert_type::<RegressionTree>();
        assert_type::<GradientBoosting<11>>();
        assert_type::<GradientBoosting<22>>();
        assert_type::<BoostingOutput>();
    }

    #[test]
    fn repeated_inference_preserves_numerical_bits() {
        let model = analytical_model();

        let features = analytical_features();

        let expected = model.forward(&features).unwrap();

        for _ in 0..1000 {
            let actual = model.forward(&features).unwrap();

            assert_eq!(actual.logit().to_bits(), expected.logit().to_bits(),);

            assert_eq!(actual.score().to_bits(), expected.score().to_bits(),);

            assert_eq!(actual.class(), expected.class());
        }
    }

    #[test]
    fn concurrent_inference_preserves_results() {
        let model = std::sync::Arc::new(analytical_model());

        let features = analytical_features();

        let expected = model.forward(&features).unwrap();

        let handles: Vec<_> = (0..8)
            .map(|_| {
                let model = std::sync::Arc::clone(&model);

                std::thread::spawn(move || model.forward(&features).unwrap())
            })
            .collect();

        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected,);
        }
    }

    #[test]
    fn maximum_research_tree_count_is_supported() {
        let trees: Vec<_> = (0..128).map(|_| constant_tree(0.0)).collect();

        let model = lexical_gradient_boosting(
            trees,
            0.0,
            0.1,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert_eq!(model.tree_count(), 128);

        assert_eq!(model.logit(&[0.0; 11]).unwrap(), 0.0,);
    }

    #[test]
    fn maximum_research_ensemble_is_supported() {
        let full_tree: Vec<_> = (0..31)
            .map(|index| {
                if index < 15 {
                    TreeNode::split(0, 0.5, index * 2 + 1, index * 2 + 2)
                } else {
                    TreeNode::leaf(1.0)
                }
            })
            .collect();

        let trees = vec![full_tree; 128];

        let model = lexical_gradient_boosting(
            trees,
            0.0,
            0.125,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        assert_eq!(model.tree_count(), 128);
        assert_eq!(model.node_count(), 3968);
        assert_eq!(model.split_count(), 1920);
        assert_eq!(model.leaf_count(), 2048);
        assert_eq!(model.maximum_depth(), 4);

        assert_eq!(model.parameter_count(), 3970);
        assert_eq!(model.parameter_payload_bytes(), 31760);

        assert_eq!(model.logit(&[0.0; 11]).unwrap(), 16.0,);
    }
}
