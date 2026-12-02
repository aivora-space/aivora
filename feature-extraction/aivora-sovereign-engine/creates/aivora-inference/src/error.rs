//! Typed errors for native machine learning inference.
//!
//! This module defines the common diagnostic contract used by all
//! inference algorithms and model artifact loaders.
//!
//! Errors distinguish invalid configuration, incompatible model
//! representations, malformed parameters, numerical failures,
//! invalid tree structures, artifact failures and resource limits.
//!
//! Diagnostic codes are independent of human-readable error messages.
//! They may be used by consuming applications for structured logging,
//! automated error classification and reproducible failure reporting.
//!
//! Error formatting intentionally avoids exposing arbitrary model
//! contents, source-code fragments and filesystem paths.

use std::collections::TryReserveError;
use std::error::Error;
use std::fmt;
use std::io;

use aivora_representation::{
    ExperimentId, ModelFamily, RepresentationError, RepresentationKind,
};

// ================================================================
// Stable Diagnostic Codes
// ================================================================

/// An upstream representation operation failed.
pub const REPRESENTATION_ERROR_CODE: &str = "INFERENCE_REPRESENTATION_ERROR";

/// The requested model family is disabled.
pub const DISABLED_MODEL_CODE: &str = "INFERENCE_DISABLED_MODEL";

/// The required representation route is disabled.
pub const DISABLED_REPRESENTATION_CODE: &str =
    "INFERENCE_DISABLED_REPRESENTATION";

/// The supplied model family does not match the experiment.
pub const MODEL_FAMILY_MISMATCH_CODE: &str = "INFERENCE_MODEL_FAMILY_MISMATCH";

/// The supplied representation does not match the model.
pub const REPRESENTATION_MISMATCH_CODE: &str =
    "INFERENCE_REPRESENTATION_MISMATCH";

/// An unsupported model and representation configuration was supplied.
pub const UNSUPPORTED_CONFIGURATION_CODE: &str =
    "INFERENCE_UNSUPPORTED_CONFIGURATION";

/// A model parameter collection has an incorrect dimension.
pub const INVALID_PARAMETER_COUNT_CODE: &str =
    "INFERENCE_INVALID_PARAMETER_COUNT";

/// A model input has an incorrect numerical dimension.
pub const INVALID_INPUT_COUNT_CODE: &str = "INFERENCE_INVALID_INPUT_COUNT";

/// A model parameter is not finite.
pub const NONFINITE_PARAMETER_CODE: &str = "INFERENCE_NONFINITE_PARAMETER";

/// A numerical input is not finite.
pub const NONFINITE_INPUT_CODE: &str = "INFERENCE_NONFINITE_INPUT";

/// A numerical input lies outside its supported domain.
pub const INVALID_INPUT_VALUE_CODE: &str = "INFERENCE_INVALID_INPUT_VALUE";

/// A numerical computation produced a non-finite result.
pub const NONFINITE_COMPUTATION_CODE: &str = "INFERENCE_NONFINITE_COMPUTATION";

/// A classification score is outside its supported domain.
pub const INVALID_SCORE_CODE: &str = "INFERENCE_INVALID_SCORE";

/// A classification threshold is outside its supported domain.
pub const INVALID_THRESHOLD_CODE: &str = "INFERENCE_INVALID_THRESHOLD";

/// A binary classification identifier is invalid.
pub const INVALID_CLASS_CODE: &str = "INFERENCE_INVALID_CLASS";

/// A tensor has an incorrect dimension.
pub const INVALID_TENSOR_DIMENSION_CODE: &str =
    "INFERENCE_INVALID_TENSOR_DIMENSION";

/// A model contains an invalid tree count.
pub const INVALID_TREE_COUNT_CODE: &str = "INFERENCE_INVALID_TREE_COUNT";

/// A decision tree contains an invalid node count.
pub const INVALID_NODE_COUNT_CODE: &str = "INFERENCE_INVALID_NODE_COUNT";

/// A decision tree contains an invalid child reference.
pub const INVALID_CHILD_INDEX_CODE: &str = "INFERENCE_INVALID_CHILD_INDEX";

/// A decision node references an invalid feature.
pub const INVALID_FEATURE_INDEX_CODE: &str = "INFERENCE_INVALID_FEATURE_INDEX";

/// A decision tree contains an invalid structural relationship.
pub const INVALID_TREE_STRUCTURE_CODE: &str =
    "INFERENCE_INVALID_TREE_STRUCTURE";

/// A decision tree exceeds the permitted depth.
pub const TREE_DEPTH_EXCEEDED_CODE: &str = "INFERENCE_TREE_DEPTH_EXCEEDED";

/// A gradient boosting learning rate is invalid.
pub const INVALID_LEARNING_RATE_CODE: &str = "INFERENCE_INVALID_LEARNING_RATE";

/// A sequence uses an incompatible vocabulary.
pub const VOCABULARY_MISMATCH_CODE: &str = "INFERENCE_VOCABULARY_MISMATCH";

/// A neural padding embedding contains a nonzero value.
pub const INVALID_PADDING_EMBEDDING_CODE: &str =
    "INFERENCE_INVALID_PADDING_EMBEDDING";

/// A model artifact contains an invalid magic identifier.
pub const INVALID_ARTIFACT_MAGIC_CODE: &str =
    "INFERENCE_INVALID_ARTIFACT_MAGIC";

/// A model artifact uses an unsupported format version.
pub const UNSUPPORTED_ARTIFACT_VERSION_CODE: &str =
    "INFERENCE_UNSUPPORTED_ARTIFACT_VERSION";

/// A model artifact contains unsupported metadata.
pub const INVALID_ARTIFACT_METADATA_CODE: &str =
    "INFERENCE_INVALID_ARTIFACT_METADATA";

/// A model artifact contains an unsupported numerical encoding.
pub const UNSUPPORTED_NUMERIC_ENCODING_CODE: &str =
    "INFERENCE_UNSUPPORTED_NUMERIC_ENCODING";

/// A model artifact ended before a required field was available.
pub const TRUNCATED_ARTIFACT_CODE: &str = "INFERENCE_TRUNCATED_ARTIFACT";

/// A model artifact contains an invalid payload range.
pub const INVALID_ARTIFACT_RANGE_CODE: &str =
    "INFERENCE_INVALID_ARTIFACT_RANGE";

/// A model artifact contains unexpected trailing bytes.
pub const TRAILING_ARTIFACT_DATA_CODE: &str =
    "INFERENCE_TRAILING_ARTIFACT_DATA";

/// A model artifact does not match its expected integrity digest.
pub const INTEGRITY_MISMATCH_CODE: &str = "INFERENCE_INTEGRITY_MISMATCH";

/// A checked size calculation exceeded the integer domain.
pub const SIZE_OVERFLOW_CODE: &str = "INFERENCE_SIZE_OVERFLOW";

/// A resource requirement exceeded its configured limit.
pub const RESOURCE_LIMIT_CODE: &str = "INFERENCE_RESOURCE_LIMIT";

/// A fallible memory reservation failed.
pub const ALLOCATION_FAILED_CODE: &str = "INFERENCE_ALLOCATION_FAILED";

/// An artifact input or output operation failed.
pub const ARTIFACT_IO_CODE: &str = "INFERENCE_ARTIFACT_IO";

// ================================================================
// Result Alias
// ================================================================

/// Result type returned by fallible inference operations.
///
/// # Examples
///
/// ```
/// use aivora_inference::error::{
///     InferenceError,
///     InferenceResult,
/// };
///
/// fn validate_score(score: f64) -> InferenceResult<f64> {
///     if score.is_finite() && (0.0..=1.0).contains(&score) {
///         Ok(score)
///     } else {
///         Err(InferenceError::InvalidScore)
///     }
/// }
///
/// assert_eq!(validate_score(0.5).unwrap(), 0.5);
/// assert!(validate_score(f64::NAN).is_err());
/// ```
pub type InferenceResult<T> = Result<T, InferenceError>;

// ================================================================
// Diagnostic Categories
// ================================================================

/// High-level classification of inference failures.
///
/// Categories describe the principal failure domain rather than
/// prescribing whether a consuming application should retry an
/// operation.
///
/// Stable category names are available through [`Self::name`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorCategory {
    /// Failure originating in the representation layer.
    Representation,

    /// Invalid or unavailable model configuration.
    Configuration,

    /// Invalid model parameters or parameter dimensions.
    Parameter,

    /// Invalid numerical model input.
    Input,

    /// Invalid intermediate numerical computation.
    Numerical,

    /// Invalid score, threshold or classification.
    Prediction,

    /// Invalid decision tree or ensemble structure.
    Tree,

    /// Vocabulary identity or embedding incompatibility.
    Vocabulary,

    /// Invalid model artifact encoding or metadata.
    Artifact,

    /// Model artifact integrity verification failure.
    Integrity,

    /// Resource limit or integer capacity failure.
    Resource,

    /// External input or output failure.
    Io,
}

impl ErrorCategory {
    /// Returns the stable diagnostic category name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Representation => "representation",
            Self::Configuration => "configuration",
            Self::Parameter => "parameter",
            Self::Input => "input",
            Self::Numerical => "numerical",
            Self::Prediction => "prediction",
            Self::Tree => "tree",
            Self::Vocabulary => "vocabulary",
            Self::Artifact => "artifact",
            Self::Integrity => "integrity",
            Self::Resource => "resource",
            Self::Io => "io",
        }
    }
}

impl fmt::Display for ErrorCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ================================================================
// Parameter Identifiers
// ================================================================

/// Identifies a numerical model parameter collection.
///
/// These identifiers describe semantic parameter groups. They do not
/// establish binary artifact offsets, tensor identifiers or serialized
/// field ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ParameterKind {
    /// Logistic regression weight vector.
    LogisticWeights,

    /// Logistic regression scalar bias.
    LogisticBias,

    /// Gradient boosting initial raw decision score.
    BoostingInitialScore,

    /// Gradient boosting learning rate.
    BoostingLearningRate,

    /// Decision tree split thresholds.
    TreeThresholds,

    /// Decision tree terminal leaf values.
    TreeLeafValues,

    /// First multilayer perceptron weight matrix.
    MlpFirstWeights,

    /// First multilayer perceptron bias vector.
    MlpFirstBias,

    /// Second multilayer perceptron weight matrix.
    MlpSecondWeights,

    /// Second multilayer perceptron bias vector.
    MlpSecondBias,

    /// Multilayer perceptron output weight vector.
    MlpOutputWeights,

    /// Multilayer perceptron scalar output bias.
    MlpOutputBias,

    /// Siamese convolutional network embedding matrix.
    CnnEmbedding,

    /// Shared convolutional filter weights.
    CnnConvolutionWeights,

    /// Shared convolutional filter biases.
    CnnConvolutionBias,

    /// Neural classification head weight vector.
    CnnHeadWeights,

    /// Neural classification head scalar bias.
    CnnHeadBias,
}

impl ParameterKind {
    /// Returns the stable semantic name of the parameter group.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::LogisticWeights => "logistic_weights",
            Self::LogisticBias => "logistic_bias",
            Self::BoostingInitialScore => "boosting_initial_score",
            Self::BoostingLearningRate => "boosting_learning_rate",
            Self::TreeThresholds => "tree_thresholds",
            Self::TreeLeafValues => "tree_leaf_values",
            Self::MlpFirstWeights => "mlp_first_weights",
            Self::MlpFirstBias => "mlp_first_bias",
            Self::MlpSecondWeights => "mlp_second_weights",
            Self::MlpSecondBias => "mlp_second_bias",
            Self::MlpOutputWeights => "mlp_output_weights",
            Self::MlpOutputBias => "mlp_output_bias",
            Self::CnnEmbedding => "cnn_embedding",
            Self::CnnConvolutionWeights => "cnn_convolution_weights",
            Self::CnnConvolutionBias => "cnn_convolution_bias",
            Self::CnnHeadWeights => "cnn_head_weights",
            Self::CnnHeadBias => "cnn_head_bias",
        }
    }

    /// Returns the model family owning this parameter group.
    #[must_use]
    pub const fn model_family(self) -> ModelFamily {
        match self {
            Self::LogisticWeights | Self::LogisticBias => {
                ModelFamily::LogisticRegression
            }

            Self::BoostingInitialScore
            | Self::BoostingLearningRate
            | Self::TreeThresholds
            | Self::TreeLeafValues => ModelFamily::GradientBoosting,

            Self::MlpFirstWeights
            | Self::MlpFirstBias
            | Self::MlpSecondWeights
            | Self::MlpSecondBias
            | Self::MlpOutputWeights
            | Self::MlpOutputBias => ModelFamily::MultilayerPerceptron,

            Self::CnnEmbedding
            | Self::CnnConvolutionWeights
            | Self::CnnConvolutionBias
            | Self::CnnHeadWeights
            | Self::CnnHeadBias => ModelFamily::SiameseCnn,
        }
    }
}

impl fmt::Display for ParameterKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ================================================================
// Numerical Computation Stages
// ================================================================

/// Identifies the mathematical stage at which a computation failed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ComputationStage {
    /// Stable sigmoid activation.
    Sigmoid,

    /// Rectified linear activation.
    Relu,

    /// Logistic regression weighted sum.
    LogisticWeightedSum,

    /// Gradient boosting tree contribution.
    BoostingTreeContribution,

    /// Gradient boosting ensemble accumulation.
    BoostingAccumulation,

    /// Conversion of handcrafted features to neural precision.
    InputConversion,

    /// First multilayer perceptron hidden layer.
    MlpFirstLayer,

    /// Second multilayer perceptron hidden layer.
    MlpSecondLayer,

    /// Multilayer perceptron output layer.
    MlpOutputLayer,

    /// Neural embedding lookup.
    CnnEmbedding,

    /// Neural convolution.
    CnnConvolution,

    /// Neural global maximum pooling.
    CnnPooling,

    /// Siamese element-wise absolute difference.
    CnnDifference,

    /// Neural classification head.
    CnnClassificationHead,
}

impl ComputationStage {
    /// Returns the stable computation-stage name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Sigmoid => "sigmoid",
            Self::Relu => "relu",
            Self::LogisticWeightedSum => "logistic_weighted_sum",
            Self::BoostingTreeContribution => "boosting_tree_contribution",
            Self::BoostingAccumulation => "boosting_accumulation",
            Self::InputConversion => "input_conversion",
            Self::MlpFirstLayer => "mlp_first_layer",
            Self::MlpSecondLayer => "mlp_second_layer",
            Self::MlpOutputLayer => "mlp_output_layer",
            Self::CnnEmbedding => "cnn_embedding",
            Self::CnnConvolution => "cnn_convolution",
            Self::CnnPooling => "cnn_pooling",
            Self::CnnDifference => "cnn_difference",
            Self::CnnClassificationHead => "cnn_classification_head",
        }
    }
}

impl fmt::Display for ComputationStage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ================================================================
// Tree Structure Diagnostics
// ================================================================

/// Identifies an invalid decision tree structural relationship.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TreeViolation {
    /// The tree does not contain a valid root.
    MissingRoot,

    /// A node references itself.
    SelfReference,

    /// Traversal encounters a structural cycle.
    Cycle,

    /// A node is reachable through multiple parent relationships.
    MultipleParents,

    /// A node cannot be reached from the root.
    UnreachableNode,

    /// A split references the same node for both branches.
    DuplicateChildren,

    /// A terminal node contains incompatible child relationships.
    LeafHasChildren,

    /// An internal node lacks a required child relationship.
    MissingChild,

    /// Traversal did not terminate within its validated bound.
    TraversalLimit,
}

impl TreeViolation {
    /// Returns the stable structural violation name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::MissingRoot => "missing_root",
            Self::SelfReference => "self_reference",
            Self::Cycle => "cycle",
            Self::MultipleParents => "multiple_parents",
            Self::UnreachableNode => "unreachable_node",
            Self::DuplicateChildren => "duplicate_children",
            Self::LeafHasChildren => "leaf_has_children",
            Self::MissingChild => "missing_child",
            Self::TraversalLimit => "traversal_limit",
        }
    }
}

impl fmt::Display for TreeViolation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ================================================================
// Artifact Metadata Diagnostics
// ================================================================

/// Identifies a semantic model artifact metadata field.
///
/// These identifiers do not define the binary artifact format.
/// Serialized identifiers, byte widths and offsets must be established
/// by the approved model export contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ArtifactField {
    /// Canonical experiment identity.
    Experiment,

    /// Canonical model family.
    ModelFamily,

    /// Canonical input representation.
    Representation,

    /// Representation specification identity.
    RepresentationSpecification,

    /// Model architecture identity.
    Architecture,

    /// Numerical parameter encoding.
    NumericEncoding,

    /// Parameter dimensionality.
    Dimensions,

    /// Number of numerical parameters.
    ParameterCount,

    /// Serialized tensor ordering.
    TensorLayout,

    /// Serialized decision tree structure.
    TreeLayout,

    /// Classification threshold.
    Threshold,

    /// Frozen vocabulary identity.
    VocabularyDigest,

    /// Serialized parameter payload position.
    PayloadOffset,

    /// Serialized parameter payload length.
    PayloadLength,

    /// Complete artifact length.
    ArtifactLength,
}

impl ArtifactField {
    /// Returns the stable artifact metadata field name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Experiment => "experiment",
            Self::ModelFamily => "model_family",
            Self::Representation => "representation",
            Self::RepresentationSpecification => "representation_specification",
            Self::Architecture => "architecture",
            Self::NumericEncoding => "numeric_encoding",
            Self::Dimensions => "dimensions",
            Self::ParameterCount => "parameter_count",
            Self::TensorLayout => "tensor_layout",
            Self::TreeLayout => "tree_layout",
            Self::Threshold => "threshold",
            Self::VocabularyDigest => "vocabulary_digest",
            Self::PayloadOffset => "payload_offset",
            Self::PayloadLength => "payload_length",
            Self::ArtifactLength => "artifact_length",
        }
    }
}

impl fmt::Display for ArtifactField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ================================================================
// Resource Diagnostics
// ================================================================

/// Identifies a resource governed by inference validation limits.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ResourceKind {
    /// Total serialized artifact bytes.
    ArtifactBytes,

    /// Serialized parameter payload bytes.
    ParameterBytes,

    /// Number of numerical model parameters.
    ParameterCount,

    /// Number of trees in an ensemble.
    TreeCount,

    /// Number of nodes in an individual tree.
    TreeNodeCount,

    /// Aggregate number of nodes across an ensemble.
    EnsembleNodeCount,

    /// Maximum structural decision tree depth.
    TreeDepth,

    /// Number of numerical values in a tensor.
    TensorElements,

    /// Temporary inference working storage.
    WorkingMemory,
}

impl ResourceKind {
    /// Returns the stable resource identifier.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::ArtifactBytes => "artifact_bytes",
            Self::ParameterBytes => "parameter_bytes",
            Self::ParameterCount => "parameter_count",
            Self::TreeCount => "tree_count",
            Self::TreeNodeCount => "tree_node_count",
            Self::EnsembleNodeCount => "ensemble_node_count",
            Self::TreeDepth => "tree_depth",
            Self::TensorElements => "tensor_elements",
            Self::WorkingMemory => "working_memory",
        }
    }
}

impl fmt::Display for ResourceKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ================================================================
// Canonical Inference Error
// ================================================================

/// Failure encountered during model construction or native inference.
///
/// The error preserves structured diagnostic metadata without retaining
/// arbitrary numerical model parameters or source-code contents.
///
/// Upstream representation, allocation and I/O errors are retained as
/// standard error sources.
///
/// Ordinary `Display` and `Debug` formatting do not print those
/// upstream error messages.
///
/// Consumers explicitly traversing the error source chain are
/// responsible for applying their own diagnostic redaction policies.
///
/// # Examples
///
/// ```
/// use aivora_inference::error::{
///     ErrorCategory,
///     InferenceError,
///     ParameterKind,
/// };
///
/// let error = InferenceError::InvalidParameterCount {
///     parameter: ParameterKind::LogisticWeights,
///     expected: 11,
///     actual: 10,
/// };
///
/// assert_eq!(error.category(), ErrorCategory::Parameter);
/// assert_eq!(error.parameter_counts(), Some((11, 10)));
/// ```
#[non_exhaustive]
pub enum InferenceError {
    /// An upstream canonical representation operation failed.
    Representation(RepresentationError),

    /// The requested model family is unavailable.
    DisabledModel {
        /// Requested model family.
        model: ModelFamily,
    },

    /// The required representation route is unavailable.
    DisabledRepresentation {
        /// Required representation identity.
        representation: RepresentationKind,
    },

    /// A model family does not match the canonical experiment.
    ModelFamilyMismatch {
        /// Experiment being configured.
        experiment: ExperimentId,

        /// Required model family.
        expected: ModelFamily,

        /// Supplied model family.
        actual: ModelFamily,
    },

    /// A representation does not match the model input contract.
    RepresentationMismatch {
        /// Required representation.
        expected: RepresentationKind,

        /// Supplied representation.
        actual: RepresentationKind,
    },

    /// The model and representation combination is unsupported.
    UnsupportedConfiguration {
        /// Requested model family.
        model: ModelFamily,

        /// Requested representation.
        representation: RepresentationKind,
    },

    /// A model parameter collection has an incorrect length.
    InvalidParameterCount {
        /// Semantic parameter group.
        parameter: ParameterKind,

        /// Required number of numerical values.
        expected: usize,

        /// Supplied number of numerical values.
        actual: usize,
    },

    /// A model input has an incorrect numerical length.
    InvalidInputCount {
        /// Required representation.
        representation: RepresentationKind,

        /// Expected input count.
        expected: usize,

        /// Supplied input count.
        actual: usize,
    },

    /// A model parameter is NaN or infinite.
    NonFiniteParameter {
        /// Semantic parameter group.
        parameter: ParameterKind,

        /// Zero-based parameter position within the group.
        index: usize,
    },

    /// A numerical model input is NaN or infinite.
    NonFiniteInput {
        /// Zero-based numerical input position.
        index: usize,
    },

    /// A numerical input is outside its supported domain.
    InvalidInputValue {
        /// Zero-based numerical input position.
        index: usize,
    },

    /// A mathematical computation produced a non-finite value.
    NonFiniteComputation {
        /// Stage at which the computation failed.
        stage: ComputationStage,

        /// Output position when one is available.
        index: Option<usize>,
    },

    /// A score is non-finite or outside the interval from zero to one.
    InvalidScore,

    /// A decision threshold is outside its supported domain.
    InvalidThreshold,

    /// An unsupported binary classification identifier was supplied.
    InvalidClass {
        /// Supplied classification identifier.
        actual: u8,
    },

    /// A tensor axis does not have its expected dimension.
    InvalidTensorDimension {
        /// Semantic parameter group.
        parameter: ParameterKind,

        /// Zero-based tensor axis.
        axis: usize,

        /// Required dimension.
        expected: usize,

        /// Supplied dimension.
        actual: usize,
    },

    /// An ensemble contains an invalid number of decision trees.
    InvalidTreeCount {
        /// Supplied tree count.
        actual: usize,
    },

    /// A decision tree contains an invalid number of nodes.
    InvalidNodeCount {
        /// Zero-based tree position within the ensemble.
        tree: usize,

        /// Supplied node count.
        actual: usize,
    },

    /// A decision tree references an invalid child node.
    InvalidChildIndex {
        /// Zero-based tree position.
        tree: usize,

        /// Parent node position.
        node: usize,

        /// Invalid child node position.
        child: usize,
    },

    /// A decision node references an unavailable input feature.
    InvalidFeatureIndex {
        /// Zero-based tree position.
        tree: usize,

        /// Decision node position.
        node: usize,

        /// Invalid feature position.
        feature: usize,

        /// Available numerical feature count.
        feature_count: usize,
    },

    /// A decision tree violates a structural invariant.
    InvalidTreeStructure {
        /// Zero-based tree position.
        tree: usize,

        /// Associated node position, when available.
        node: Option<usize>,

        /// Structural invariant that was violated.
        violation: TreeViolation,
    },

    /// A decision tree exceeds its supported structural depth.
    TreeDepthExceeded {
        /// Zero-based tree position.
        tree: usize,

        /// Maximum permitted depth.
        maximum: usize,

        /// Observed structural depth.
        actual: usize,
    },

    /// A gradient boosting learning rate is invalid.
    InvalidLearningRate,

    /// An encoded sequence uses an incompatible vocabulary identity.
    VocabularyMismatch,

    /// A padding embedding contains a nonzero numerical value.
    InvalidPaddingEmbedding {
        /// Zero-based embedding channel.
        channel: usize,
    },

    /// A model artifact has an invalid magic identifier.
    InvalidArtifactMagic,

    /// A model artifact uses an unsupported format version.
    UnsupportedArtifactVersion {
        /// Supplied artifact format version.
        actual: u32,
    },

    /// A model artifact contains incompatible semantic metadata.
    InvalidArtifactMetadata {
        /// Invalid metadata field.
        field: ArtifactField,
    },

    /// A model artifact uses an unsupported numerical encoding.
    UnsupportedNumericEncoding {
        /// Supplied numerical encoding identifier.
        actual: u8,
    },

    /// A model artifact ended before a required byte range was available.
    TruncatedArtifact {
        /// Starting byte offset.
        offset: usize,

        /// Required number of bytes.
        required: usize,

        /// Available number of bytes from the offset.
        available: usize,
    },

    /// A model artifact contains an invalid byte range.
    InvalidArtifactRange {
        /// Starting byte offset.
        offset: usize,

        /// Requested range length.
        length: usize,

        /// Complete artifact length.
        artifact_length: usize,
    },

    /// A model artifact contains unexpected trailing bytes.
    TrailingArtifactData {
        /// Number of unexpected bytes.
        count: usize,
    },

    /// A model artifact failed integrity verification.
    IntegrityMismatch,

    /// A checked resource size calculation overflowed.
    SizeOverflow {
        /// Resource being calculated.
        resource: ResourceKind,
    },

    /// A resource requirement exceeded its configured limit.
    ResourceLimit {
        /// Resource governed by the limit.
        resource: ResourceKind,

        /// Maximum permitted quantity.
        maximum: usize,

        /// Requested quantity.
        actual: usize,
    },

    /// A fallible memory reservation failed.
    AllocationFailed(TryReserveError),

    /// An external artifact I/O operation failed.
    ArtifactIo(io::Error),
}

// ================================================================
// Diagnostic Code Resolution
// ================================================================

impl InferenceError {
    /// Returns the stable machine-readable diagnostic code.
    ///
    /// Diagnostic codes should be preferred over parsing human-readable
    /// error messages.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::Representation(_) => REPRESENTATION_ERROR_CODE,

            Self::DisabledModel { .. } => DISABLED_MODEL_CODE,

            Self::DisabledRepresentation { .. } => DISABLED_REPRESENTATION_CODE,

            Self::ModelFamilyMismatch { .. } => MODEL_FAMILY_MISMATCH_CODE,

            Self::RepresentationMismatch { .. } => REPRESENTATION_MISMATCH_CODE,

            Self::UnsupportedConfiguration { .. } => {
                UNSUPPORTED_CONFIGURATION_CODE
            }

            Self::InvalidParameterCount { .. } => INVALID_PARAMETER_COUNT_CODE,

            Self::InvalidInputCount { .. } => INVALID_INPUT_COUNT_CODE,

            Self::NonFiniteParameter { .. } => NONFINITE_PARAMETER_CODE,

            Self::NonFiniteInput { .. } => NONFINITE_INPUT_CODE,

            Self::InvalidInputValue { .. } => INVALID_INPUT_VALUE_CODE,

            Self::NonFiniteComputation { .. } => NONFINITE_COMPUTATION_CODE,

            Self::InvalidScore => INVALID_SCORE_CODE,

            Self::InvalidThreshold => INVALID_THRESHOLD_CODE,

            Self::InvalidClass { .. } => INVALID_CLASS_CODE,

            Self::InvalidTensorDimension { .. } => {
                INVALID_TENSOR_DIMENSION_CODE
            }

            Self::InvalidTreeCount { .. } => INVALID_TREE_COUNT_CODE,

            Self::InvalidNodeCount { .. } => INVALID_NODE_COUNT_CODE,

            Self::InvalidChildIndex { .. } => INVALID_CHILD_INDEX_CODE,

            Self::InvalidFeatureIndex { .. } => INVALID_FEATURE_INDEX_CODE,

            Self::InvalidTreeStructure { .. } => INVALID_TREE_STRUCTURE_CODE,

            Self::TreeDepthExceeded { .. } => TREE_DEPTH_EXCEEDED_CODE,

            Self::InvalidLearningRate => INVALID_LEARNING_RATE_CODE,

            Self::VocabularyMismatch => VOCABULARY_MISMATCH_CODE,

            Self::InvalidPaddingEmbedding { .. } => {
                INVALID_PADDING_EMBEDDING_CODE
            }

            Self::InvalidArtifactMagic => INVALID_ARTIFACT_MAGIC_CODE,

            Self::UnsupportedArtifactVersion { .. } => {
                UNSUPPORTED_ARTIFACT_VERSION_CODE
            }

            Self::InvalidArtifactMetadata { .. } => {
                INVALID_ARTIFACT_METADATA_CODE
            }

            Self::UnsupportedNumericEncoding { .. } => {
                UNSUPPORTED_NUMERIC_ENCODING_CODE
            }

            Self::TruncatedArtifact { .. } => TRUNCATED_ARTIFACT_CODE,

            Self::InvalidArtifactRange { .. } => INVALID_ARTIFACT_RANGE_CODE,

            Self::TrailingArtifactData { .. } => TRAILING_ARTIFACT_DATA_CODE,

            Self::IntegrityMismatch => INTEGRITY_MISMATCH_CODE,

            Self::SizeOverflow { .. } => SIZE_OVERFLOW_CODE,

            Self::ResourceLimit { .. } => RESOURCE_LIMIT_CODE,

            Self::AllocationFailed(_) => ALLOCATION_FAILED_CODE,

            Self::ArtifactIo(_) => ARTIFACT_IO_CODE,
        }
    }

    /// Returns the principal diagnostic category.
    #[must_use]
    pub const fn category(&self) -> ErrorCategory {
        match self {
            Self::Representation(_) => ErrorCategory::Representation,

            Self::DisabledModel { .. }
            | Self::DisabledRepresentation { .. }
            | Self::ModelFamilyMismatch { .. }
            | Self::RepresentationMismatch { .. }
            | Self::UnsupportedConfiguration { .. } => {
                ErrorCategory::Configuration
            }

            Self::InvalidParameterCount { .. }
            | Self::NonFiniteParameter { .. }
            | Self::InvalidTensorDimension { .. }
            | Self::InvalidLearningRate => ErrorCategory::Parameter,

            Self::InvalidInputCount { .. }
            | Self::NonFiniteInput { .. }
            | Self::InvalidInputValue { .. } => ErrorCategory::Input,

            Self::NonFiniteComputation { .. } => ErrorCategory::Numerical,

            Self::InvalidScore
            | Self::InvalidThreshold
            | Self::InvalidClass { .. } => ErrorCategory::Prediction,

            Self::InvalidTreeCount { .. }
            | Self::InvalidNodeCount { .. }
            | Self::InvalidChildIndex { .. }
            | Self::InvalidFeatureIndex { .. }
            | Self::InvalidTreeStructure { .. }
            | Self::TreeDepthExceeded { .. } => ErrorCategory::Tree,

            Self::VocabularyMismatch | Self::InvalidPaddingEmbedding { .. } => {
                ErrorCategory::Vocabulary
            }

            Self::InvalidArtifactMagic
            | Self::UnsupportedArtifactVersion { .. }
            | Self::InvalidArtifactMetadata { .. }
            | Self::UnsupportedNumericEncoding { .. }
            | Self::TruncatedArtifact { .. }
            | Self::InvalidArtifactRange { .. }
            | Self::TrailingArtifactData { .. } => ErrorCategory::Artifact,

            Self::IntegrityMismatch => ErrorCategory::Integrity,

            Self::SizeOverflow { .. }
            | Self::ResourceLimit { .. }
            | Self::AllocationFailed(_) => ErrorCategory::Resource,

            Self::ArtifactIo(_) => ErrorCategory::Io,
        }
    }

    /// Returns whether the failure originated in representation.
    #[must_use]
    pub const fn is_representation_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Representation)
    }

    /// Returns whether the failure concerns model configuration.
    #[must_use]
    pub const fn is_configuration_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Configuration)
    }

    /// Returns whether the failure concerns model parameters.
    #[must_use]
    pub const fn is_parameter_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Parameter)
    }

    /// Returns whether the failure concerns numerical input.
    #[must_use]
    pub const fn is_input_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Input)
    }

    /// Returns whether a mathematical computation failed.
    #[must_use]
    pub const fn is_numerical_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Numerical)
    }

    /// Returns whether the failure concerns prediction metadata.
    #[must_use]
    pub const fn is_prediction_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Prediction)
    }

    /// Returns whether the failure concerns a decision tree.
    #[must_use]
    pub const fn is_tree_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Tree)
    }

    /// Returns whether the failure concerns vocabulary compatibility.
    #[must_use]
    pub const fn is_vocabulary_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Vocabulary)
    }

    /// Returns whether the failure concerns artifact encoding.
    #[must_use]
    pub const fn is_artifact_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Artifact)
    }

    /// Returns whether integrity verification failed.
    #[must_use]
    pub const fn is_integrity_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Integrity)
    }

    /// Returns whether the failure concerns resource capacity.
    #[must_use]
    pub const fn is_resource_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Resource)
    }

    /// Returns whether an external I/O operation failed.
    #[must_use]
    pub const fn is_io_error(&self) -> bool {
        matches!(self.category(), ErrorCategory::Io)
    }

    /// Returns whether an implementation is disabled at compile time.
    #[must_use]
    pub const fn is_disabled_configuration(&self) -> bool {
        matches!(
            self,
            Self::DisabledModel { .. } | Self::DisabledRepresentation { .. }
        )
    }
}

// ================================================================
// Structured Diagnostic Metadata
// ================================================================

impl InferenceError {
    /// Returns the associated parameter group, when available.
    #[must_use]
    pub const fn parameter(&self) -> Option<ParameterKind> {
        match self {
            Self::InvalidParameterCount { parameter, .. }
            | Self::NonFiniteParameter { parameter, .. }
            | Self::InvalidTensorDimension { parameter, .. } => {
                Some(*parameter)
            }

            Self::InvalidLearningRate => {
                Some(ParameterKind::BoostingLearningRate)
            }

            Self::InvalidPaddingEmbedding { .. } => {
                Some(ParameterKind::CnnEmbedding)
            }

            _ => None,
        }
    }

    /// Returns the associated model family, when available.
    ///
    /// For family mismatches, the returned family is the supplied
    /// family rather than the expected family.
    #[must_use]
    pub const fn model_family(&self) -> Option<ModelFamily> {
        match self {
            Self::DisabledModel { model }
            | Self::UnsupportedConfiguration { model, .. } => Some(*model),

            Self::ModelFamilyMismatch { actual, .. } => Some(*actual),

            Self::InvalidTreeCount { .. }
            | Self::InvalidNodeCount { .. }
            | Self::InvalidChildIndex { .. }
            | Self::InvalidFeatureIndex { .. }
            | Self::InvalidTreeStructure { .. }
            | Self::TreeDepthExceeded { .. } => {
                Some(ModelFamily::GradientBoosting)
            }

            Self::VocabularyMismatch => Some(ModelFamily::SiameseCnn),

            _ => match self.parameter() {
                Some(parameter) => Some(parameter.model_family()),
                None => None,
            },
        }
    }

    /// Returns the associated experiment identity, when available.
    #[must_use]
    pub const fn experiment(&self) -> Option<ExperimentId> {
        match self {
            Self::ModelFamilyMismatch { experiment, .. } => Some(*experiment),
            _ => None,
        }
    }

    /// Returns the associated representation identity.
    ///
    /// Representation mismatches return the required representation.
    #[must_use]
    pub const fn representation(&self) -> Option<RepresentationKind> {
        match self {
            Self::DisabledRepresentation { representation }
            | Self::UnsupportedConfiguration { representation, .. }
            | Self::InvalidInputCount { representation, .. } => {
                Some(*representation)
            }

            Self::RepresentationMismatch { expected, .. } => Some(*expected),

            _ => None,
        }
    }

    /// Returns expected and actual model families for a mismatch.
    #[must_use]
    pub const fn model_family_mismatch(
        &self,
    ) -> Option<(ModelFamily, ModelFamily)> {
        match self {
            Self::ModelFamilyMismatch {
                expected, actual, ..
            } => Some((*expected, *actual)),

            _ => None,
        }
    }

    /// Returns expected and actual representations for a mismatch.
    #[must_use]
    pub const fn representation_mismatch(
        &self,
    ) -> Option<(RepresentationKind, RepresentationKind)> {
        match self {
            Self::RepresentationMismatch { expected, actual } => {
                Some((*expected, *actual))
            }

            _ => None,
        }
    }

    /// Returns expected and actual parameter counts.
    #[must_use]
    pub const fn parameter_counts(&self) -> Option<(usize, usize)> {
        match self {
            Self::InvalidParameterCount {
                expected, actual, ..
            } => Some((*expected, *actual)),

            _ => None,
        }
    }

    /// Returns expected and actual numerical input counts.
    #[must_use]
    pub const fn input_counts(&self) -> Option<(usize, usize)> {
        match self {
            Self::InvalidInputCount {
                expected, actual, ..
            } => Some((*expected, *actual)),

            _ => None,
        }
    }

    /// Returns the tensor axis, expected dimension and actual dimension.
    #[must_use]
    pub const fn tensor_dimensions(&self) -> Option<(usize, usize, usize)> {
        match self {
            Self::InvalidTensorDimension {
                axis,
                expected,
                actual,
                ..
            } => Some((*axis, *expected, *actual)),

            _ => None,
        }
    }

    /// Returns the numerical position associated with a failure.
    ///
    /// This accessor does not return tree indices or artifact offsets.
    #[must_use]
    pub const fn numerical_index(&self) -> Option<usize> {
        match self {
            Self::NonFiniteParameter { index, .. }
            | Self::NonFiniteInput { index }
            | Self::InvalidInputValue { index } => Some(*index),

            Self::NonFiniteComputation { index, .. } => *index,

            Self::InvalidPaddingEmbedding { channel } => Some(*channel),

            _ => None,
        }
    }

    /// Returns the mathematical stage associated with a failure.
    #[must_use]
    pub const fn computation_stage(&self) -> Option<ComputationStage> {
        match self {
            Self::NonFiniteComputation { stage, .. } => Some(*stage),
            _ => None,
        }
    }

    /// Returns the associated decision tree position.
    #[must_use]
    pub const fn tree_index(&self) -> Option<usize> {
        match self {
            Self::InvalidNodeCount { tree, .. }
            | Self::InvalidChildIndex { tree, .. }
            | Self::InvalidFeatureIndex { tree, .. }
            | Self::InvalidTreeStructure { tree, .. }
            | Self::TreeDepthExceeded { tree, .. } => Some(*tree),

            _ => None,
        }
    }

    /// Returns the associated decision tree node position.
    #[must_use]
    pub const fn node_index(&self) -> Option<usize> {
        match self {
            Self::InvalidChildIndex { node, .. }
            | Self::InvalidFeatureIndex { node, .. } => Some(*node),

            Self::InvalidTreeStructure { node, .. } => *node,

            _ => None,
        }
    }

    /// Returns the invalid child node position.
    #[must_use]
    pub const fn child_index(&self) -> Option<usize> {
        match self {
            Self::InvalidChildIndex { child, .. } => Some(*child),
            _ => None,
        }
    }

    /// Returns the invalid feature position and available feature count.
    #[must_use]
    pub const fn feature_index(&self) -> Option<(usize, usize)> {
        match self {
            Self::InvalidFeatureIndex {
                feature,
                feature_count,
                ..
            } => Some((*feature, *feature_count)),

            _ => None,
        }
    }

    /// Returns the associated decision tree structural violation.
    #[must_use]
    pub const fn tree_violation(&self) -> Option<TreeViolation> {
        match self {
            Self::InvalidTreeStructure { violation, .. } => Some(*violation),

            _ => None,
        }
    }

    /// Returns the associated artifact metadata field.
    #[must_use]
    pub const fn artifact_field(&self) -> Option<ArtifactField> {
        match self {
            Self::InvalidArtifactMetadata { field } => Some(*field),

            Self::UnsupportedNumericEncoding { .. } => {
                Some(ArtifactField::NumericEncoding)
            }

            _ => None,
        }
    }

    /// Returns the associated artifact byte offset.
    #[must_use]
    pub const fn artifact_offset(&self) -> Option<usize> {
        match self {
            Self::TruncatedArtifact { offset, .. }
            | Self::InvalidArtifactRange { offset, .. } => Some(*offset),

            _ => None,
        }
    }

    /// Returns the associated resource identifier.
    #[must_use]
    pub const fn resource(&self) -> Option<ResourceKind> {
        match self {
            Self::SizeOverflow { resource }
            | Self::ResourceLimit { resource, .. } => Some(*resource),

            Self::TreeDepthExceeded { .. } => Some(ResourceKind::TreeDepth),

            _ => None,
        }
    }

    /// Returns maximum and actual quantities for a resource violation.
    #[must_use]
    pub const fn resource_counts(&self) -> Option<(usize, usize)> {
        match self {
            Self::ResourceLimit {
                maximum, actual, ..
            }
            | Self::TreeDepthExceeded {
                maximum, actual, ..
            } => Some((*maximum, *actual)),

            _ => None,
        }
    }
}

// ================================================================
// Upstream Error Access
// ================================================================

impl InferenceError {
    /// Returns the original representation error, when available.
    #[must_use]
    pub const fn representation_error(&self) -> Option<&RepresentationError> {
        match self {
            Self::Representation(error) => Some(error),
            _ => None,
        }
    }

    /// Returns the original fallible allocation error.
    #[must_use]
    pub const fn allocation_error(&self) -> Option<&TryReserveError> {
        match self {
            Self::AllocationFailed(error) => Some(error),
            _ => None,
        }
    }

    /// Returns the original artifact I/O error.
    ///
    /// The original error may contain external diagnostic text.
    /// Consumers should avoid logging it directly when artifact paths
    /// or other external details must remain confidential.
    #[must_use]
    pub const fn io_error(&self) -> Option<&io::Error> {
        match self {
            Self::ArtifactIo(error) => Some(error),
            _ => None,
        }
    }

    /// Returns the original artifact I/O error kind.
    #[must_use]
    pub fn io_error_kind(&self) -> Option<io::ErrorKind> {
        self.io_error().map(io::Error::kind)
    }

    /// Returns the upstream representation diagnostic code.
    #[must_use]
    pub fn upstream_representation_code(&self) -> Option<&'static str> {
        self.representation_error().map(RepresentationError::code)
    }
}

// ================================================================
// Human-Readable Diagnostics
// ================================================================

impl fmt::Display for InferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: ", self.code())?;

        match self {
            Self::Representation(error) => {
                write!(f, "canonical representation failed ({})", error.code())
            }

            Self::DisabledModel { model } => {
                write!(f, "model family {model} is disabled")
            }

            Self::DisabledRepresentation { representation } => {
                write!(f, "representation {representation} is disabled")
            }

            Self::ModelFamilyMismatch {
                experiment,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "experiment {experiment} requires model \
                     {expected}, received {actual}"
                )
            }

            Self::RepresentationMismatch { expected, actual } => {
                write!(
                    f,
                    "expected representation {expected}, \
                     received {actual}"
                )
            }

            Self::UnsupportedConfiguration {
                model,
                representation,
            } => {
                write!(
                    f,
                    "model {model} does not support \
                     representation {representation}"
                )
            }

            Self::InvalidParameterCount {
                parameter,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "parameter group {parameter} requires \
                     {expected} values, received {actual}"
                )
            }

            Self::InvalidInputCount {
                representation,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "representation {representation} requires \
                     {expected} numerical inputs, received {actual}"
                )
            }

            Self::NonFiniteParameter { parameter, index } => {
                write!(
                    f,
                    "non-finite parameter in {parameter} \
                     at position {index}"
                )
            }

            Self::NonFiniteInput { index } => {
                write!(f, "non-finite input at position {index}")
            }

            Self::InvalidInputValue { index } => {
                write!(
                    f,
                    "input at position {index} is outside \
                     its supported domain"
                )
            }

            Self::NonFiniteComputation { stage, index } => match index {
                Some(index) => {
                    write!(
                        f,
                        "non-finite computation in {stage} \
                             at position {index}"
                    )
                }

                None => {
                    write!(f, "non-finite computation in {stage}")
                }
            },

            Self::InvalidScore => f.write_str(
                "classification score is outside \
                     its supported numerical domain",
            ),

            Self::InvalidThreshold => f.write_str(
                "decision threshold is outside \
                     its supported numerical domain",
            ),

            Self::InvalidClass { actual } => {
                write!(f, "invalid binary classification {actual}")
            }

            Self::InvalidTensorDimension {
                parameter,
                axis,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "tensor {parameter} axis {axis} requires \
                     dimension {expected}, received {actual}"
                )
            }

            Self::InvalidTreeCount { actual } => {
                write!(f, "invalid ensemble tree count {actual}")
            }

            Self::InvalidNodeCount { tree, actual } => {
                write!(f, "tree {tree} has invalid node count {actual}")
            }

            Self::InvalidChildIndex { tree, node, child } => {
                write!(
                    f,
                    "tree {tree}, node {node}, \
                     references invalid child {child}"
                )
            }

            Self::InvalidFeatureIndex {
                tree,
                node,
                feature,
                feature_count,
            } => {
                write!(
                    f,
                    "tree {tree}, node {node}, references feature \
                     {feature} outside {feature_count} available inputs"
                )
            }

            Self::InvalidTreeStructure {
                tree,
                node,
                violation,
            } => match node {
                Some(node) => {
                    write!(
                        f,
                        "tree {tree}, node {node}, \
                             violates {violation}"
                    )
                }

                None => {
                    write!(f, "tree {tree} violates {violation}")
                }
            },

            Self::TreeDepthExceeded {
                tree,
                maximum,
                actual,
            } => {
                write!(
                    f,
                    "tree {tree} depth {actual} \
                     exceeds maximum {maximum}"
                )
            }

            Self::InvalidLearningRate => {
                f.write_str("invalid gradient boosting learning rate")
            }

            Self::VocabularyMismatch => f.write_str(
                "encoded vocabulary identity does not \
                     match the model vocabulary",
            ),

            Self::InvalidPaddingEmbedding { channel } => {
                write!(f, "padding embedding channel {channel} is nonzero")
            }

            Self::InvalidArtifactMagic => {
                f.write_str("invalid model artifact magic identifier")
            }

            Self::UnsupportedArtifactVersion { actual } => {
                write!(f, "unsupported artifact version {actual}")
            }

            Self::InvalidArtifactMetadata { field } => {
                write!(f, "invalid artifact metadata field {field}")
            }

            Self::UnsupportedNumericEncoding { actual } => {
                write!(f, "unsupported numerical encoding {actual}")
            }

            Self::TruncatedArtifact {
                offset,
                required,
                available,
            } => {
                write!(
                    f,
                    "artifact offset {offset} requires \
                     {required} bytes, only {available} available"
                )
            }

            Self::InvalidArtifactRange {
                offset,
                length,
                artifact_length,
            } => {
                write!(
                    f,
                    "artifact range at offset {offset} with \
                     length {length} is outside artifact \
                     length {artifact_length}"
                )
            }

            Self::TrailingArtifactData { count } => {
                write!(f, "artifact contains {count} unexpected bytes")
            }

            Self::IntegrityMismatch => {
                f.write_str("model artifact integrity verification failed")
            }

            Self::SizeOverflow { resource } => {
                write!(f, "size calculation overflow for {resource}")
            }

            Self::ResourceLimit {
                resource,
                maximum,
                actual,
            } => {
                write!(
                    f,
                    "resource {resource} requires {actual}, \
                     exceeding maximum {maximum}"
                )
            }

            Self::AllocationFailed(_) => {
                f.write_str("model memory reservation failed")
            }

            Self::ArtifactIo(error) => {
                write!(
                    f,
                    "artifact input or output failed ({:?})",
                    error.kind()
                )
            }
        }
    }
}

// ================================================================
// Redacted Debug Representation
// ================================================================

impl fmt::Debug for InferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InferenceError")
            .field("code", &self.code())
            .field("category", &self.category())
            .field("diagnostic", &format_args!("{self}"))
            .finish()
    }
}

// ================================================================
// Standard Error Integration
// ================================================================

impl Error for InferenceError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Representation(error) => Some(error),
            Self::AllocationFailed(error) => Some(error),
            Self::ArtifactIo(error) => Some(error),
            _ => None,
        }
    }
}

impl From<RepresentationError> for InferenceError {
    fn from(error: RepresentationError) -> Self {
        Self::Representation(error)
    }
}

impl From<TryReserveError> for InferenceError {
    fn from(error: TryReserveError) -> Self {
        Self::AllocationFailed(error)
    }
}

impl From<io::Error> for InferenceError {
    fn from(error: io::Error) -> Self {
        Self::ArtifactIo(error)
    }
}

// ================================================================
// Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const PARAMETERS: [ParameterKind; 17] = [
        ParameterKind::LogisticWeights,
        ParameterKind::LogisticBias,
        ParameterKind::BoostingInitialScore,
        ParameterKind::BoostingLearningRate,
        ParameterKind::TreeThresholds,
        ParameterKind::TreeLeafValues,
        ParameterKind::MlpFirstWeights,
        ParameterKind::MlpFirstBias,
        ParameterKind::MlpSecondWeights,
        ParameterKind::MlpSecondBias,
        ParameterKind::MlpOutputWeights,
        ParameterKind::MlpOutputBias,
        ParameterKind::CnnEmbedding,
        ParameterKind::CnnConvolutionWeights,
        ParameterKind::CnnConvolutionBias,
        ParameterKind::CnnHeadWeights,
        ParameterKind::CnnHeadBias,
    ];

    const CATEGORIES: [ErrorCategory; 12] = [
        ErrorCategory::Representation,
        ErrorCategory::Configuration,
        ErrorCategory::Parameter,
        ErrorCategory::Input,
        ErrorCategory::Numerical,
        ErrorCategory::Prediction,
        ErrorCategory::Tree,
        ErrorCategory::Vocabulary,
        ErrorCategory::Artifact,
        ErrorCategory::Integrity,
        ErrorCategory::Resource,
        ErrorCategory::Io,
    ];

    const STAGES: [ComputationStage; 14] = [
        ComputationStage::Sigmoid,
        ComputationStage::Relu,
        ComputationStage::LogisticWeightedSum,
        ComputationStage::BoostingTreeContribution,
        ComputationStage::BoostingAccumulation,
        ComputationStage::InputConversion,
        ComputationStage::MlpFirstLayer,
        ComputationStage::MlpSecondLayer,
        ComputationStage::MlpOutputLayer,
        ComputationStage::CnnEmbedding,
        ComputationStage::CnnConvolution,
        ComputationStage::CnnPooling,
        ComputationStage::CnnDifference,
        ComputationStage::CnnClassificationHead,
    ];

    const TREE_VIOLATIONS: [TreeViolation; 9] = [
        TreeViolation::MissingRoot,
        TreeViolation::SelfReference,
        TreeViolation::Cycle,
        TreeViolation::MultipleParents,
        TreeViolation::UnreachableNode,
        TreeViolation::DuplicateChildren,
        TreeViolation::LeafHasChildren,
        TreeViolation::MissingChild,
        TreeViolation::TraversalLimit,
    ];

    const ARTIFACT_FIELDS: [ArtifactField; 15] = [
        ArtifactField::Experiment,
        ArtifactField::ModelFamily,
        ArtifactField::Representation,
        ArtifactField::RepresentationSpecification,
        ArtifactField::Architecture,
        ArtifactField::NumericEncoding,
        ArtifactField::Dimensions,
        ArtifactField::ParameterCount,
        ArtifactField::TensorLayout,
        ArtifactField::TreeLayout,
        ArtifactField::Threshold,
        ArtifactField::VocabularyDigest,
        ArtifactField::PayloadOffset,
        ArtifactField::PayloadLength,
        ArtifactField::ArtifactLength,
    ];

    const RESOURCES: [ResourceKind; 9] = [
        ResourceKind::ArtifactBytes,
        ResourceKind::ParameterBytes,
        ResourceKind::ParameterCount,
        ResourceKind::TreeCount,
        ResourceKind::TreeNodeCount,
        ResourceKind::EnsembleNodeCount,
        ResourceKind::TreeDepth,
        ResourceKind::TensorElements,
        ResourceKind::WorkingMemory,
    ];

    fn allocation_error() -> TryReserveError {
        let mut values = Vec::<u64>::new();

        values
            .try_reserve(usize::MAX)
            .expect_err("reservation must exceed representable capacity")
    }

    fn fixture_errors() -> Vec<(InferenceError, &'static str, ErrorCategory)> {
        vec![
            (
                RepresentationError::InvalidExperiment.into(),
                REPRESENTATION_ERROR_CODE,
                ErrorCategory::Representation,
            ),
            (
                InferenceError::DisabledModel {
                    model: ModelFamily::LogisticRegression,
                },
                DISABLED_MODEL_CODE,
                ErrorCategory::Configuration,
            ),
            (
                InferenceError::DisabledRepresentation {
                    representation: RepresentationKind::Lexical,
                },
                DISABLED_REPRESENTATION_CODE,
                ErrorCategory::Configuration,
            ),
            (
                InferenceError::ModelFamilyMismatch {
                    experiment: ExperimentId::E01,
                    expected: ModelFamily::LogisticRegression,
                    actual: ModelFamily::GradientBoosting,
                },
                MODEL_FAMILY_MISMATCH_CODE,
                ErrorCategory::Configuration,
            ),
            (
                InferenceError::RepresentationMismatch {
                    expected: RepresentationKind::Lexical,
                    actual: RepresentationKind::Structural,
                },
                REPRESENTATION_MISMATCH_CODE,
                ErrorCategory::Configuration,
            ),
            (
                InferenceError::UnsupportedConfiguration {
                    model: ModelFamily::SiameseCnn,
                    representation: RepresentationKind::Hybrid,
                },
                UNSUPPORTED_CONFIGURATION_CODE,
                ErrorCategory::Configuration,
            ),
            (
                InferenceError::InvalidParameterCount {
                    parameter: ParameterKind::LogisticWeights,
                    expected: 11,
                    actual: 10,
                },
                INVALID_PARAMETER_COUNT_CODE,
                ErrorCategory::Parameter,
            ),
            (
                InferenceError::InvalidInputCount {
                    representation: RepresentationKind::Lexical,
                    expected: 11,
                    actual: 10,
                },
                INVALID_INPUT_COUNT_CODE,
                ErrorCategory::Input,
            ),
            (
                InferenceError::NonFiniteParameter {
                    parameter: ParameterKind::LogisticWeights,
                    index: 3,
                },
                NONFINITE_PARAMETER_CODE,
                ErrorCategory::Parameter,
            ),
            (
                InferenceError::NonFiniteInput { index: 3 },
                NONFINITE_INPUT_CODE,
                ErrorCategory::Input,
            ),
            (
                InferenceError::InvalidInputValue { index: 4 },
                INVALID_INPUT_VALUE_CODE,
                ErrorCategory::Input,
            ),
            (
                InferenceError::NonFiniteComputation {
                    stage: ComputationStage::Sigmoid,
                    index: None,
                },
                NONFINITE_COMPUTATION_CODE,
                ErrorCategory::Numerical,
            ),
            (
                InferenceError::InvalidScore,
                INVALID_SCORE_CODE,
                ErrorCategory::Prediction,
            ),
            (
                InferenceError::InvalidThreshold,
                INVALID_THRESHOLD_CODE,
                ErrorCategory::Prediction,
            ),
            (
                InferenceError::InvalidClass { actual: 2 },
                INVALID_CLASS_CODE,
                ErrorCategory::Prediction,
            ),
            (
                InferenceError::InvalidTensorDimension {
                    parameter: ParameterKind::MlpFirstWeights,
                    axis: 0,
                    expected: 16,
                    actual: 15,
                },
                INVALID_TENSOR_DIMENSION_CODE,
                ErrorCategory::Parameter,
            ),
            (
                InferenceError::InvalidTreeCount { actual: 0 },
                INVALID_TREE_COUNT_CODE,
                ErrorCategory::Tree,
            ),
            (
                InferenceError::InvalidNodeCount { tree: 0, actual: 0 },
                INVALID_NODE_COUNT_CODE,
                ErrorCategory::Tree,
            ),
            (
                InferenceError::InvalidChildIndex {
                    tree: 0,
                    node: 0,
                    child: 9,
                },
                INVALID_CHILD_INDEX_CODE,
                ErrorCategory::Tree,
            ),
            (
                InferenceError::InvalidFeatureIndex {
                    tree: 0,
                    node: 0,
                    feature: 11,
                    feature_count: 11,
                },
                INVALID_FEATURE_INDEX_CODE,
                ErrorCategory::Tree,
            ),
            (
                InferenceError::InvalidTreeStructure {
                    tree: 0,
                    node: Some(1),
                    violation: TreeViolation::Cycle,
                },
                INVALID_TREE_STRUCTURE_CODE,
                ErrorCategory::Tree,
            ),
            (
                InferenceError::TreeDepthExceeded {
                    tree: 0,
                    maximum: 4,
                    actual: 5,
                },
                TREE_DEPTH_EXCEEDED_CODE,
                ErrorCategory::Tree,
            ),
            (
                InferenceError::InvalidLearningRate,
                INVALID_LEARNING_RATE_CODE,
                ErrorCategory::Parameter,
            ),
            (
                InferenceError::VocabularyMismatch,
                VOCABULARY_MISMATCH_CODE,
                ErrorCategory::Vocabulary,
            ),
            (
                InferenceError::InvalidPaddingEmbedding { channel: 3 },
                INVALID_PADDING_EMBEDDING_CODE,
                ErrorCategory::Vocabulary,
            ),
            (
                InferenceError::InvalidArtifactMagic,
                INVALID_ARTIFACT_MAGIC_CODE,
                ErrorCategory::Artifact,
            ),
            (
                InferenceError::UnsupportedArtifactVersion { actual: 99 },
                UNSUPPORTED_ARTIFACT_VERSION_CODE,
                ErrorCategory::Artifact,
            ),
            (
                InferenceError::InvalidArtifactMetadata {
                    field: ArtifactField::Experiment,
                },
                INVALID_ARTIFACT_METADATA_CODE,
                ErrorCategory::Artifact,
            ),
            (
                InferenceError::UnsupportedNumericEncoding { actual: 255 },
                UNSUPPORTED_NUMERIC_ENCODING_CODE,
                ErrorCategory::Artifact,
            ),
            (
                InferenceError::TruncatedArtifact {
                    offset: 10,
                    required: 8,
                    available: 2,
                },
                TRUNCATED_ARTIFACT_CODE,
                ErrorCategory::Artifact,
            ),
            (
                InferenceError::InvalidArtifactRange {
                    offset: 100,
                    length: 10,
                    artifact_length: 50,
                },
                INVALID_ARTIFACT_RANGE_CODE,
                ErrorCategory::Artifact,
            ),
            (
                InferenceError::TrailingArtifactData { count: 4 },
                TRAILING_ARTIFACT_DATA_CODE,
                ErrorCategory::Artifact,
            ),
            (
                InferenceError::IntegrityMismatch,
                INTEGRITY_MISMATCH_CODE,
                ErrorCategory::Integrity,
            ),
            (
                InferenceError::SizeOverflow {
                    resource: ResourceKind::ParameterBytes,
                },
                SIZE_OVERFLOW_CODE,
                ErrorCategory::Resource,
            ),
            (
                InferenceError::ResourceLimit {
                    resource: ResourceKind::ArtifactBytes,
                    maximum: 100,
                    actual: 101,
                },
                RESOURCE_LIMIT_CODE,
                ErrorCategory::Resource,
            ),
            (
                allocation_error().into(),
                ALLOCATION_FAILED_CODE,
                ErrorCategory::Resource,
            ),
            (
                io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "private fixture message",
                )
                .into(),
                ARTIFACT_IO_CODE,
                ErrorCategory::Io,
            ),
        ]
    }

    // ============================================================
    // Type Contract
    // ============================================================

    #[test]
    fn error_implements_standard_error() {
        fn assert_error<T: Error + 'static>() {}

        assert_error::<InferenceError>();
    }

    #[test]
    fn error_supports_thread_safe_transfer() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<InferenceError>();
    }

    #[test]
    fn diagnostic_metadata_supports_copy_semantics() {
        fn assert_copy<T: Copy + Send + Sync>() {}

        assert_copy::<ErrorCategory>();
        assert_copy::<ParameterKind>();
        assert_copy::<ComputationStage>();
        assert_copy::<TreeViolation>();
        assert_copy::<ArtifactField>();
        assert_copy::<ResourceKind>();
    }

    #[test]
    fn result_alias_preserves_success() {
        let result: InferenceResult<u32> = Ok(42);

        assert!(matches!(result, Ok(42)));
    }

    #[test]
    fn result_alias_preserves_failure() {
        let result: InferenceResult<()> = Err(InferenceError::InvalidScore);

        assert!(matches!(result, Err(InferenceError::InvalidScore)));
    }

    // ============================================================
    // Diagnostic Identity
    // ============================================================

    #[test]
    fn every_error_has_expected_code() {
        for (error, expected, _) in fixture_errors() {
            assert_eq!(error.code(), expected);
        }
    }

    #[test]
    fn every_error_has_expected_category() {
        for (error, _, expected) in fixture_errors() {
            assert_eq!(error.category(), expected);
        }
    }

    #[test]
    fn diagnostic_codes_are_unique() {
        let mut codes = HashSet::new();

        for (error, _, _) in fixture_errors() {
            assert!(codes.insert(error.code()));
        }
    }

    #[test]
    fn diagnostic_codes_use_canonical_prefix() {
        for (error, _, _) in fixture_errors() {
            assert!(error.code().starts_with("INFERENCE_"));
        }
    }

    #[test]
    fn diagnostic_codes_use_canonical_ascii_characters() {
        for (error, _, _) in fixture_errors() {
            assert!(error.code().bytes().all(|byte| {
                byte.is_ascii_uppercase()
                    || byte.is_ascii_digit()
                    || byte == b'_'
            }));
        }
    }

    #[test]
    fn every_category_is_represented_by_an_error() {
        let observed: HashSet<_> = fixture_errors()
            .into_iter()
            .map(|(error, _, _)| error.category())
            .collect();

        for category in CATEGORIES {
            assert!(observed.contains(&category));
        }
    }

    #[test]
    fn category_names_are_unique() {
        let names: HashSet<_> =
            CATEGORIES.iter().map(|category| category.name()).collect();

        assert_eq!(names.len(), CATEGORIES.len());
    }

    #[test]
    fn category_display_matches_name() {
        for category in CATEGORIES {
            assert_eq!(category.to_string(), category.name());
        }
    }

    #[test]
    fn category_predicates_are_mutually_exclusive() {
        for (error, _, _) in fixture_errors() {
            let predicates = [
                error.is_representation_error(),
                error.is_configuration_error(),
                error.is_parameter_error(),
                error.is_input_error(),
                error.is_numerical_error(),
                error.is_prediction_error(),
                error.is_tree_error(),
                error.is_vocabulary_error(),
                error.is_artifact_error(),
                error.is_integrity_error(),
                error.is_resource_error(),
                error.is_io_error(),
            ];

            assert_eq!(
                predicates.into_iter().filter(|value| *value).count(),
                1
            );
        }
    }

    #[test]
    fn disabled_configuration_predicate_is_exact() {
        for (error, _, _) in fixture_errors() {
            let expected = matches!(
                error,
                InferenceError::DisabledModel { .. }
                    | InferenceError::DisabledRepresentation { .. }
            );

            assert_eq!(error.is_disabled_configuration(), expected);
        }
    }

    // ============================================================
    // Metadata Identity
    // ============================================================

    #[test]
    fn parameter_names_are_unique() {
        let names: HashSet<_> = PARAMETERS
            .iter()
            .map(|parameter| parameter.name())
            .collect();

        assert_eq!(names.len(), PARAMETERS.len());
    }

    #[test]
    fn parameter_display_matches_name() {
        for parameter in PARAMETERS {
            assert_eq!(parameter.to_string(), parameter.name());
        }
    }

    #[test]
    fn logistic_parameters_have_correct_family() {
        for parameter in &PARAMETERS[..2] {
            assert_eq!(
                parameter.model_family(),
                ModelFamily::LogisticRegression
            );
        }
    }

    #[test]
    fn boosting_parameters_have_correct_family() {
        for parameter in &PARAMETERS[2..6] {
            assert_eq!(parameter.model_family(), ModelFamily::GradientBoosting);
        }
    }

    #[test]
    fn mlp_parameters_have_correct_family() {
        for parameter in &PARAMETERS[6..12] {
            assert_eq!(
                parameter.model_family(),
                ModelFamily::MultilayerPerceptron
            );
        }
    }

    #[test]
    fn cnn_parameters_have_correct_family() {
        for parameter in &PARAMETERS[12..] {
            assert_eq!(parameter.model_family(), ModelFamily::SiameseCnn);
        }
    }

    #[test]
    fn computation_stage_names_are_unique() {
        let names: HashSet<_> =
            STAGES.iter().map(|stage| stage.name()).collect();

        assert_eq!(names.len(), STAGES.len());
    }

    #[test]
    fn computation_stage_display_matches_name() {
        for stage in STAGES {
            assert_eq!(stage.to_string(), stage.name());
        }
    }

    #[test]
    fn tree_violation_names_are_unique() {
        let names: HashSet<_> = TREE_VIOLATIONS
            .iter()
            .map(|violation| violation.name())
            .collect();

        assert_eq!(names.len(), TREE_VIOLATIONS.len());
    }

    #[test]
    fn tree_violation_display_matches_name() {
        for violation in TREE_VIOLATIONS {
            assert_eq!(violation.to_string(), violation.name());
        }
    }

    #[test]
    fn artifact_field_names_are_unique() {
        let names: HashSet<_> =
            ARTIFACT_FIELDS.iter().map(|field| field.name()).collect();

        assert_eq!(names.len(), ARTIFACT_FIELDS.len());
    }

    #[test]
    fn artifact_field_display_matches_name() {
        for field in ARTIFACT_FIELDS {
            assert_eq!(field.to_string(), field.name());
        }
    }

    #[test]
    fn resource_names_are_unique() {
        let names: HashSet<_> =
            RESOURCES.iter().map(|resource| resource.name()).collect();

        assert_eq!(names.len(), RESOURCES.len());
    }

    #[test]
    fn resource_display_matches_name() {
        for resource in RESOURCES {
            assert_eq!(resource.to_string(), resource.name());
        }
    }

    // ============================================================
    // Parameter Diagnostics
    // ============================================================

    #[test]
    fn parameter_count_error_preserves_dimensions() {
        let error = InferenceError::InvalidParameterCount {
            parameter: ParameterKind::LogisticWeights,
            expected: 22,
            actual: 11,
        };

        assert_eq!(error.parameter_counts(), Some((22, 11)));
    }

    #[test]
    fn parameter_count_error_preserves_parameter_identity() {
        let error = InferenceError::InvalidParameterCount {
            parameter: ParameterKind::LogisticWeights,
            expected: 22,
            actual: 11,
        };

        assert_eq!(error.parameter(), Some(ParameterKind::LogisticWeights));
    }

    #[test]
    fn parameter_count_error_preserves_maximum_integer() {
        let error = InferenceError::InvalidParameterCount {
            parameter: ParameterKind::LogisticWeights,
            expected: 22,
            actual: usize::MAX,
        };

        assert_eq!(error.parameter_counts(), Some((22, usize::MAX)));
    }

    #[test]
    fn every_nonfinite_parameter_preserves_identity() {
        for parameter in PARAMETERS {
            let error = InferenceError::NonFiniteParameter {
                parameter,
                index: 7,
            };

            assert_eq!(error.parameter(), Some(parameter));
            assert_eq!(error.numerical_index(), Some(7));

            assert_eq!(error.model_family(), Some(parameter.model_family()));
        }
    }

    #[test]
    fn every_tensor_error_preserves_parameter_identity() {
        for parameter in PARAMETERS {
            let error = InferenceError::InvalidTensorDimension {
                parameter,
                axis: 2,
                expected: 16,
                actual: 15,
            };

            assert_eq!(error.parameter(), Some(parameter));
            assert_eq!(error.tensor_dimensions(), Some((2, 16, 15)));
        }
    }

    #[test]
    fn invalid_learning_rate_preserves_parameter_identity() {
        let error = InferenceError::InvalidLearningRate;

        assert_eq!(
            error.parameter(),
            Some(ParameterKind::BoostingLearningRate)
        );

        assert_eq!(error.model_family(), Some(ModelFamily::GradientBoosting));
    }

    #[test]
    fn padding_embedding_preserves_parameter_identity() {
        let error = InferenceError::InvalidPaddingEmbedding { channel: 5 };

        assert_eq!(error.parameter(), Some(ParameterKind::CnnEmbedding));

        assert_eq!(error.model_family(), Some(ModelFamily::SiameseCnn));

        assert_eq!(error.numerical_index(), Some(5));
    }

    // ============================================================
    // Configuration Diagnostics
    // ============================================================

    #[test]
    fn disabled_model_preserves_model_family() {
        for model in ModelFamily::ALL {
            let error = InferenceError::DisabledModel { model };

            assert_eq!(error.model_family(), Some(model));
            assert!(error.is_disabled_configuration());
        }
    }

    #[test]
    fn disabled_representation_preserves_identity() {
        for representation in RepresentationKind::ALL {
            let error =
                InferenceError::DisabledRepresentation { representation };

            assert_eq!(error.representation(), Some(representation));

            assert!(error.is_disabled_configuration());
        }
    }

    #[test]
    fn family_mismatch_preserves_experiment() {
        let error = InferenceError::ModelFamilyMismatch {
            experiment: ExperimentId::E01,
            expected: ModelFamily::LogisticRegression,
            actual: ModelFamily::MultilayerPerceptron,
        };

        assert_eq!(error.experiment(), Some(ExperimentId::E01));
    }

    #[test]
    fn family_mismatch_preserves_both_families() {
        let error = InferenceError::ModelFamilyMismatch {
            experiment: ExperimentId::E01,
            expected: ModelFamily::LogisticRegression,
            actual: ModelFamily::MultilayerPerceptron,
        };

        assert_eq!(
            error.model_family_mismatch(),
            Some((
                ModelFamily::LogisticRegression,
                ModelFamily::MultilayerPerceptron
            ))
        );
    }

    #[test]
    fn family_mismatch_reports_supplied_model() {
        let error = InferenceError::ModelFamilyMismatch {
            experiment: ExperimentId::E01,
            expected: ModelFamily::LogisticRegression,
            actual: ModelFamily::GradientBoosting,
        };

        assert_eq!(error.model_family(), Some(ModelFamily::GradientBoosting));
    }

    #[test]
    fn representation_mismatch_preserves_both_routes() {
        for expected in RepresentationKind::ALL {
            for actual in RepresentationKind::ALL {
                let error =
                    InferenceError::RepresentationMismatch { expected, actual };

                assert_eq!(
                    error.representation_mismatch(),
                    Some((expected, actual))
                );

                assert_eq!(error.representation(), Some(expected));
            }
        }
    }

    #[test]
    fn unsupported_configuration_preserves_both_identities() {
        let error = InferenceError::UnsupportedConfiguration {
            model: ModelFamily::SiameseCnn,
            representation: RepresentationKind::Hybrid,
        };

        assert_eq!(error.model_family(), Some(ModelFamily::SiameseCnn));

        assert_eq!(error.representation(), Some(RepresentationKind::Hybrid));
    }

    // ============================================================
    // Input and Numerical Diagnostics
    // ============================================================

    #[test]
    fn invalid_input_count_preserves_dimensions() {
        let error = InferenceError::InvalidInputCount {
            representation: RepresentationKind::Hybrid,
            expected: 22,
            actual: 11,
        };

        assert_eq!(error.input_counts(), Some((22, 11)));
    }

    #[test]
    fn invalid_input_count_preserves_representation() {
        let error = InferenceError::InvalidInputCount {
            representation: RepresentationKind::Structural,
            expected: 11,
            actual: 0,
        };

        assert_eq!(
            error.representation(),
            Some(RepresentationKind::Structural)
        );
    }

    #[test]
    fn nonfinite_input_preserves_numerical_position() {
        let error = InferenceError::NonFiniteInput { index: 10 };

        assert_eq!(error.numerical_index(), Some(10));
    }

    #[test]
    fn invalid_input_preserves_numerical_position() {
        let error = InferenceError::InvalidInputValue { index: 3 };

        assert_eq!(error.numerical_index(), Some(3));
    }

    #[test]
    fn every_computation_failure_preserves_stage() {
        for stage in STAGES {
            let error =
                InferenceError::NonFiniteComputation { stage, index: None };

            assert_eq!(error.computation_stage(), Some(stage));
        }
    }

    #[test]
    fn computation_failure_preserves_index() {
        for stage in STAGES {
            let error = InferenceError::NonFiniteComputation {
                stage,
                index: Some(5),
            };

            assert_eq!(error.numerical_index(), Some(5));
        }
    }

    #[test]
    fn scalar_computation_failure_has_no_index() {
        let error = InferenceError::NonFiniteComputation {
            stage: ComputationStage::Sigmoid,
            index: None,
        };

        assert_eq!(error.numerical_index(), None);
    }

    #[test]
    fn maximum_numerical_index_is_preserved() {
        let error = InferenceError::NonFiniteInput { index: usize::MAX };

        assert_eq!(error.numerical_index(), Some(usize::MAX));
    }

    #[test]
    fn computation_failure_is_not_invalid_input() {
        let error = InferenceError::NonFiniteComputation {
            stage: ComputationStage::CnnConvolution,
            index: Some(3),
        };

        assert!(error.is_numerical_error());
        assert!(!error.is_input_error());
    }

    // ============================================================
    // Prediction Diagnostics
    // ============================================================

    #[test]
    fn invalid_score_has_prediction_category() {
        assert!(InferenceError::InvalidScore.is_prediction_error());
    }

    #[test]
    fn invalid_threshold_has_prediction_category() {
        assert!(InferenceError::InvalidThreshold.is_prediction_error());
    }

    #[test]
    fn score_and_threshold_codes_are_distinct() {
        assert_ne!(
            InferenceError::InvalidScore.code(),
            InferenceError::InvalidThreshold.code()
        );
    }

    #[test]
    fn invalid_class_diagnostic_preserves_identifier() {
        for actual in 2..=u8::MAX {
            let error = InferenceError::InvalidClass { actual };

            assert!(error.is_prediction_error());
            assert_eq!(error.code(), INVALID_CLASS_CODE);
            assert!(error.to_string().ends_with(&actual.to_string()));
        }
    }

    // ============================================================
    // Tree Diagnostics
    // ============================================================

    #[test]
    fn node_count_error_preserves_tree_position() {
        let error = InferenceError::InvalidNodeCount { tree: 3, actual: 0 };

        assert_eq!(error.tree_index(), Some(3));
    }

    #[test]
    fn invalid_child_preserves_complete_relationship() {
        let error = InferenceError::InvalidChildIndex {
            tree: 4,
            node: 2,
            child: 10,
        };

        assert_eq!(error.tree_index(), Some(4));
        assert_eq!(error.node_index(), Some(2));
        assert_eq!(error.child_index(), Some(10));
    }

    #[test]
    fn invalid_feature_preserves_feature_dimension() {
        let error = InferenceError::InvalidFeatureIndex {
            tree: 2,
            node: 7,
            feature: 22,
            feature_count: 22,
        };

        assert_eq!(error.tree_index(), Some(2));
        assert_eq!(error.node_index(), Some(7));
        assert_eq!(error.feature_index(), Some((22, 22)));
    }

    #[test]
    fn all_tree_violations_preserve_identity() {
        for violation in TREE_VIOLATIONS {
            let error = InferenceError::InvalidTreeStructure {
                tree: 4,
                node: Some(5),
                violation,
            };

            assert_eq!(error.tree_violation(), Some(violation));
            assert_eq!(error.tree_index(), Some(4));
            assert_eq!(error.node_index(), Some(5));
        }
    }

    #[test]
    fn tree_violation_without_node_is_supported() {
        let error = InferenceError::InvalidTreeStructure {
            tree: 1,
            node: None,
            violation: TreeViolation::MissingRoot,
        };

        assert_eq!(error.tree_index(), Some(1));
        assert_eq!(error.node_index(), None);
    }

    #[test]
    fn tree_depth_error_preserves_resource_identity() {
        let error = InferenceError::TreeDepthExceeded {
            tree: 7,
            maximum: 4,
            actual: 5,
        };

        assert_eq!(error.resource(), Some(ResourceKind::TreeDepth));
        assert_eq!(error.resource_counts(), Some((4, 5)));
    }

    #[test]
    fn tree_depth_error_preserves_tree_position() {
        let error = InferenceError::TreeDepthExceeded {
            tree: 7,
            maximum: 4,
            actual: 5,
        };

        assert_eq!(error.tree_index(), Some(7));
    }

    #[test]
    fn tree_errors_identify_boosting_model_family() {
        for (error, _, category) in fixture_errors() {
            if category == ErrorCategory::Tree {
                assert_eq!(
                    error.model_family(),
                    Some(ModelFamily::GradientBoosting)
                );
            }
        }
    }

    #[test]
    fn tree_position_is_not_numerical_position() {
        let error = InferenceError::InvalidChildIndex {
            tree: 1,
            node: 2,
            child: 3,
        };

        assert_eq!(error.numerical_index(), None);
    }

    // ============================================================
    // Vocabulary Diagnostics
    // ============================================================

    #[test]
    fn vocabulary_mismatch_identifies_cnn_model() {
        assert_eq!(
            InferenceError::VocabularyMismatch.model_family(),
            Some(ModelFamily::SiameseCnn)
        );
    }

    #[test]
    fn vocabulary_mismatch_is_not_artifact_integrity_failure() {
        let error = InferenceError::VocabularyMismatch;

        assert!(error.is_vocabulary_error());
        assert!(!error.is_integrity_error());
    }

    #[test]
    fn padding_error_preserves_channel() {
        for channel in 0..16 {
            let error = InferenceError::InvalidPaddingEmbedding { channel };

            assert_eq!(error.numerical_index(), Some(channel));
        }
    }

    // ============================================================
    // Artifact Diagnostics
    // ============================================================

    #[test]
    fn every_artifact_metadata_error_preserves_field() {
        for field in ARTIFACT_FIELDS {
            let error = InferenceError::InvalidArtifactMetadata { field };

            assert_eq!(error.artifact_field(), Some(field));
        }
    }

    #[test]
    fn unsupported_numeric_encoding_preserves_field() {
        let error = InferenceError::UnsupportedNumericEncoding { actual: 255 };

        assert_eq!(
            error.artifact_field(),
            Some(ArtifactField::NumericEncoding)
        );
    }

    #[test]
    fn unsupported_artifact_version_has_distinct_code() {
        let error =
            InferenceError::UnsupportedArtifactVersion { actual: u32::MAX };

        assert_eq!(error.code(), UNSUPPORTED_ARTIFACT_VERSION_CODE);
    }

    #[test]
    fn truncated_artifact_preserves_byte_offset() {
        let error = InferenceError::TruncatedArtifact {
            offset: 10,
            required: 8,
            available: 2,
        };

        assert_eq!(error.artifact_offset(), Some(10));
    }

    #[test]
    fn invalid_artifact_range_preserves_byte_offset() {
        let error = InferenceError::InvalidArtifactRange {
            offset: usize::MAX,
            length: 8,
            artifact_length: 16,
        };

        assert_eq!(error.artifact_offset(), Some(usize::MAX));
    }

    #[test]
    fn invalid_artifact_range_formatting_does_not_overflow() {
        let error = InferenceError::InvalidArtifactRange {
            offset: usize::MAX,
            length: usize::MAX,
            artifact_length: 0,
        };

        assert!(!error.to_string().is_empty());
        assert!(!format!("{error:?}").is_empty());
    }

    #[test]
    fn trailing_data_is_distinct_from_truncated_data() {
        let trailing = InferenceError::TrailingArtifactData { count: 1 };

        let truncated = InferenceError::TruncatedArtifact {
            offset: 0,
            required: 2,
            available: 1,
        };

        assert_ne!(trailing.code(), truncated.code());
    }

    #[test]
    fn artifact_offset_is_not_numerical_position() {
        let error = InferenceError::TruncatedArtifact {
            offset: 10,
            required: 8,
            available: 0,
        };

        assert_eq!(error.numerical_index(), None);
    }

    #[test]
    fn integrity_failure_is_not_artifact_encoding_failure() {
        let error = InferenceError::IntegrityMismatch;

        assert!(error.is_integrity_error());
        assert!(!error.is_artifact_error());
    }

    // ============================================================
    // Resource Diagnostics
    // ============================================================

    #[test]
    fn every_resource_limit_preserves_resource_identity() {
        for resource in RESOURCES {
            let error = InferenceError::ResourceLimit {
                resource,
                maximum: 100,
                actual: 101,
            };

            assert_eq!(error.resource(), Some(resource));
            assert_eq!(error.resource_counts(), Some((100, 101)));
        }
    }

    #[test]
    fn every_size_overflow_preserves_resource_identity() {
        for resource in RESOURCES {
            let error = InferenceError::SizeOverflow { resource };

            assert_eq!(error.resource(), Some(resource));
            assert!(error.is_resource_error());
        }
    }

    #[test]
    fn size_overflow_does_not_invent_resource_counts() {
        let error = InferenceError::SizeOverflow {
            resource: ResourceKind::TensorElements,
        };

        assert_eq!(error.resource_counts(), None);
    }

    #[test]
    fn maximum_resource_requirement_is_preserved() {
        let error = InferenceError::ResourceLimit {
            resource: ResourceKind::ArtifactBytes,
            maximum: 100,
            actual: usize::MAX,
        };

        assert_eq!(error.resource_counts(), Some((100, usize::MAX)));
    }

    // ============================================================
    // Standard Error Conversion
    // ============================================================

    #[test]
    fn representation_error_converts_automatically() {
        let original = RepresentationError::InvalidExperiment;
        let error: InferenceError = original.into();

        assert!(error.is_representation_error());
        assert!(error.representation_error().is_some());
    }

    #[test]
    fn representation_conversion_preserves_original_error() {
        let error: InferenceError =
            RepresentationError::InvalidExperiment.into();

        assert!(matches!(
            error.representation_error(),
            Some(RepresentationError::InvalidExperiment)
        ));
    }

    #[test]
    fn upstream_representation_code_is_preserved() {
        let original = RepresentationError::InvalidExperiment;
        let expected = original.code();
        let error: InferenceError = original.into();

        assert_eq!(error.upstream_representation_code(), Some(expected));
    }

    #[test]
    fn representation_error_supports_question_mark_propagation() {
        fn upstream() -> Result<(), RepresentationError> {
            Err(RepresentationError::InvalidExperiment)
        }

        fn operation() -> InferenceResult<()> {
            upstream()?;
            Ok(())
        }

        assert!(matches!(
            operation(),
            Err(InferenceError::Representation(_))
        ));
    }

    #[test]
    fn allocation_error_converts_automatically() {
        let error: InferenceError = allocation_error().into();

        assert!(error.is_resource_error());
        assert!(error.allocation_error().is_some());
    }

    #[test]
    fn allocation_error_supports_question_mark_propagation() {
        fn operation() -> InferenceResult<()> {
            let mut values = Vec::<u64>::new();

            values.try_reserve(usize::MAX)?;

            Ok(())
        }

        assert!(matches!(
            operation(),
            Err(InferenceError::AllocationFailed(_))
        ));
    }

    #[test]
    fn io_error_converts_automatically() {
        let error: InferenceError =
            io::Error::from(io::ErrorKind::NotFound).into();

        assert!(error.is_io_error());
        assert!(error.io_error().is_some());
    }

    #[test]
    fn io_conversion_preserves_original_error_kind() {
        let kinds = [
            io::ErrorKind::NotFound,
            io::ErrorKind::PermissionDenied,
            io::ErrorKind::InvalidData,
            io::ErrorKind::UnexpectedEof,
            io::ErrorKind::Interrupted,
            io::ErrorKind::Other,
        ];

        for kind in kinds {
            let error: InferenceError = io::Error::from(kind).into();

            assert_eq!(error.io_error_kind(), Some(kind));
        }
    }

    #[test]
    fn io_error_supports_question_mark_propagation() {
        fn upstream() -> io::Result<()> {
            Err(io::Error::from(io::ErrorKind::PermissionDenied))
        }

        fn operation() -> InferenceResult<()> {
            upstream()?;
            Ok(())
        }

        assert!(matches!(operation(), Err(InferenceError::ArtifactIo(_))));
    }

    #[test]
    fn standard_error_source_preserves_upstream_types() {
        let representation: InferenceError =
            RepresentationError::InvalidExperiment.into();

        let allocation: InferenceError = allocation_error().into();

        let io: InferenceError =
            io::Error::from(io::ErrorKind::NotFound).into();

        assert!(
            representation
                .source()
                .is_some_and(|source| { source.is::<RepresentationError>() })
        );

        assert!(
            allocation
                .source()
                .is_some_and(|source| source.is::<TryReserveError>())
        );

        assert!(
            io.source()
                .is_some_and(|source| source.is::<std::io::Error>())
        );
    }

    #[test]
    fn local_errors_do_not_invent_upstream_sources() {
        for (error, _, _) in fixture_errors() {
            if !matches!(
                error,
                InferenceError::Representation(_)
                    | InferenceError::AllocationFailed(_)
                    | InferenceError::ArtifactIo(_)
            ) {
                assert!(error.source().is_none());
            }
        }
    }

    // ============================================================
    // Diagnostic Formatting and Redaction
    // ============================================================

    #[test]
    fn every_display_diagnostic_contains_stable_code() {
        for (error, _, _) in fixture_errors() {
            assert!(error.to_string().starts_with(error.code()));
        }
    }

    #[test]
    fn every_debug_diagnostic_contains_stable_code() {
        for (error, _, _) in fixture_errors() {
            assert!(format!("{error:?}").contains(error.code()));
        }
    }

    #[test]
    fn alternate_debug_preserves_stable_code() {
        for (error, _, _) in fixture_errors() {
            assert!(format!("{error:#?}").contains(error.code()));
        }
    }

    #[test]
    fn display_redacts_arbitrary_io_messages() {
        let secret = "PRIVATE_ARTIFACT_PATH_DO_NOT_LOG";

        let error: InferenceError =
            io::Error::new(io::ErrorKind::PermissionDenied, secret).into();

        assert!(!error.to_string().contains(secret));
    }

    #[test]
    fn debug_redacts_arbitrary_io_messages() {
        let secret = "PRIVATE_ARTIFACT_PATH_DO_NOT_LOG";

        let error: InferenceError =
            io::Error::new(io::ErrorKind::PermissionDenied, secret).into();

        assert!(!format!("{error:?}").contains(secret));
        assert!(!format!("{error:#?}").contains(secret));
    }

    #[test]
    fn original_io_error_remains_explicitly_accessible() {
        let secret = "PRIVATE_ARTIFACT_PATH_DO_NOT_LOG";

        let error: InferenceError =
            io::Error::new(io::ErrorKind::PermissionDenied, secret).into();

        assert!(
            error.io_error().is_some_and(|original| {
                original.to_string().contains(secret)
            })
        );
    }

    #[test]
    fn representation_display_preserves_upstream_code() {
        let original = RepresentationError::InvalidExperiment;
        let expected = original.code();

        let error: InferenceError = original.into();

        assert!(error.to_string().contains(expected));
    }

    #[test]
    fn display_preserves_parameter_group_and_dimension() {
        let error = InferenceError::InvalidParameterCount {
            parameter: ParameterKind::LogisticWeights,
            expected: 22,
            actual: 11,
        };

        let message = error.to_string();

        assert!(message.contains("logistic_weights"));
        assert!(message.contains("22"));
        assert!(message.contains("11"));
    }

    #[test]
    fn numerical_diagnostic_preserves_computation_stage() {
        let error = InferenceError::NonFiniteComputation {
            stage: ComputationStage::CnnConvolution,
            index: Some(7),
        };

        let message = error.to_string();

        assert!(message.contains("cnn_convolution"));
        assert!(message.contains("7"));
    }

    // ============================================================
    // Unrelated Metadata
    // ============================================================

    #[test]
    fn unrelated_prediction_error_has_no_parameter_metadata() {
        let error = InferenceError::InvalidScore;

        assert_eq!(error.parameter(), None);
        assert_eq!(error.parameter_counts(), None);
        assert_eq!(error.tensor_dimensions(), None);
    }

    #[test]
    fn unrelated_prediction_error_has_no_model_metadata() {
        let error = InferenceError::InvalidScore;

        assert_eq!(error.model_family(), None);
        assert_eq!(error.experiment(), None);
        assert_eq!(error.representation(), None);
        assert_eq!(error.model_family_mismatch(), None);
        assert_eq!(error.representation_mismatch(), None);
    }

    #[test]
    fn unrelated_prediction_error_has_no_tree_metadata() {
        let error = InferenceError::InvalidScore;

        assert_eq!(error.tree_index(), None);
        assert_eq!(error.node_index(), None);
        assert_eq!(error.child_index(), None);
        assert_eq!(error.feature_index(), None);
        assert_eq!(error.tree_violation(), None);
    }

    #[test]
    fn unrelated_prediction_error_has_no_artifact_metadata() {
        let error = InferenceError::InvalidScore;

        assert_eq!(error.artifact_field(), None);
        assert_eq!(error.artifact_offset(), None);
    }

    #[test]
    fn unrelated_prediction_error_has_no_numerical_metadata() {
        let error = InferenceError::InvalidScore;

        assert_eq!(error.input_counts(), None);
        assert_eq!(error.numerical_index(), None);
        assert_eq!(error.computation_stage(), None);
    }

    #[test]
    fn unrelated_prediction_error_has_no_resource_metadata() {
        let error = InferenceError::InvalidScore;

        assert_eq!(error.resource(), None);
        assert_eq!(error.resource_counts(), None);
    }

    #[test]
    fn unrelated_prediction_error_has_no_upstream_metadata() {
        let error = InferenceError::InvalidScore;

        assert!(error.representation_error().is_none());
        assert!(error.allocation_error().is_none());
        assert!(error.io_error().is_none());
        assert!(error.source().is_none());
        assert_eq!(error.io_error_kind(), None);
        assert_eq!(error.upstream_representation_code(), None);
    }

    #[test]
    fn unrelated_error_categories_do_not_claim_disabled_models() {
        assert!(!InferenceError::InvalidScore.is_disabled_configuration());

        assert!(!InferenceError::IntegrityMismatch.is_disabled_configuration());
    }
}
