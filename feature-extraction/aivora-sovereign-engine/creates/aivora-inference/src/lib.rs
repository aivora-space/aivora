//! Native machine learning inference for the Aivora Sovereign Engine.
//!
//! This crate provides validated native model execution over
//! canonical numerical representations.
//!
//! # Architecture
//!
//! The inference layer separates numerical validation,
//! mathematical operations, model execution, unified dispatch
//! and prediction construction into independently maintained
//! modules.
//!
//! Canonical experiment identities and representation contracts
//! originate from `aivora-representation`.
//!
//! # Mathematical Models
//!
//! The inference architecture supports four model families:
//!
//! - Logistic regression.
//! - Gradient boosting.
//! - Multilayer perceptron.
//! - Siamese convolutional neural network.
//!
//! These families implement ten canonical experimental
//! configurations across handcrafted and learned representations.
//!
//! # Unified Inference
//!
//! A unified model interface coordinates ownership and execution
//! across enabled mathematical model families.
//!
//! Native mathematical engines remain independently accessible.
//!
//! The unified interface preserves canonical experiment identity,
//! semantic representation identity and original numerical logit
//! precision.
//!
//! Raw numerical execution does not require source representation
//! extraction to be enabled.
//!
//! # Numerical Integrity
//!
//! Model parameters and numerical inputs are validated before
//! execution.
//!
//! Non-finite intermediate computations are rejected explicitly
//! rather than converted into valid-looking predictions.
//!
//! Model parameters remain immutable after construction.
//!
//! # Feature Configuration
//!
//! Mathematical model families are independently controlled
//! through Cargo features.
//!
//! Common numerical infrastructure remains available without
//! enabled model families or source representation routes.
//!
//! The convolutional model requires the canonical sequence
//! representation infrastructure.
//!
//! The unified model interface is available whenever at least
//! one mathematical model family is enabled.
//!
//! # Architectural Boundaries
//!
//! Model training, parameter fitting, threshold optimization,
//! source-code extraction and experimental evaluation are
//! maintained outside the native inference layer.
//!
//! Prediction scores are not necessarily calibrated probabilities.
//!
//! Binary classifications do not independently establish
//! plagiarism, authorship or semantic equivalence.

#![forbid(unsafe_code)]
#![deny(missing_docs)]

// ================================================================
// AIVORA AI
// Sovereign Engine / Research Division
//
// Native Machine Learning Inference
// ================================================================

// ================================================================
// Common Infrastructure Modules
// ================================================================

pub mod activation;
pub mod error;
pub mod parameters;
pub mod prediction;
pub mod schema;

// ================================================================
// Mathematical Model Modules
// ================================================================

#[cfg(feature = "logistic")]
pub mod logistic;

#[cfg(feature = "boosting")]
pub mod boosting;

#[cfg(feature = "mlp")]
pub mod mlp;

#[cfg(feature = "cnn")]
pub mod cnn;

// ================================================================
// Unified Model Interface
// ================================================================

#[cfg(feature = "artifact")]
pub mod artifact;
#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
))]
pub mod model;

// ================================================================
// Canonical Representation Identities
// ================================================================

pub use aivora_representation::{
    ExperimentId, ModelFamily, RepresentationKind,
};

// ================================================================
// Public Error Contract
// ================================================================

pub use error::{
    ArtifactField, ComputationStage, ErrorCategory, InferenceError,
    InferenceResult, ParameterKind, ResourceKind, TreeViolation,
};

// ================================================================
// Stable Diagnostic Codes
// ================================================================

pub use error::{
    ALLOCATION_FAILED_CODE, ARTIFACT_IO_CODE, DISABLED_MODEL_CODE,
    DISABLED_REPRESENTATION_CODE, INTEGRITY_MISMATCH_CODE,
    INVALID_ARTIFACT_MAGIC_CODE, INVALID_ARTIFACT_METADATA_CODE,
    INVALID_ARTIFACT_RANGE_CODE, INVALID_CHILD_INDEX_CODE, INVALID_CLASS_CODE,
    INVALID_FEATURE_INDEX_CODE, INVALID_INPUT_COUNT_CODE,
    INVALID_INPUT_VALUE_CODE, INVALID_LEARNING_RATE_CODE,
    INVALID_NODE_COUNT_CODE, INVALID_PADDING_EMBEDDING_CODE,
    INVALID_PARAMETER_COUNT_CODE, INVALID_SCORE_CODE,
    INVALID_TENSOR_DIMENSION_CODE, INVALID_THRESHOLD_CODE,
    INVALID_TREE_COUNT_CODE, INVALID_TREE_STRUCTURE_CODE,
    MODEL_FAMILY_MISMATCH_CODE, NONFINITE_COMPUTATION_CODE,
    NONFINITE_INPUT_CODE, NONFINITE_PARAMETER_CODE, REPRESENTATION_ERROR_CODE,
    REPRESENTATION_MISMATCH_CODE, RESOURCE_LIMIT_CODE, SIZE_OVERFLOW_CODE,
    TRAILING_ARTIFACT_DATA_CODE, TREE_DEPTH_EXCEEDED_CODE,
    TRUNCATED_ARTIFACT_CODE, UNSUPPORTED_ARTIFACT_VERSION_CODE,
    UNSUPPORTED_CONFIGURATION_CODE, UNSUPPORTED_NUMERIC_ENCODING_CODE,
    VOCABULARY_MISMATCH_CODE,
};

// ================================================================
// Public Activation Functions
// ================================================================

pub use activation::{relu_f32, relu_f64, sigmoid_f32, sigmoid_f64};

// ================================================================
// Public Inference Schema
// ================================================================

pub use schema::{
    ExperimentSchema, InputEncoding, NumericPrecision, ParameterSpec,
    TensorLayout, TensorShape,
};

// ================================================================
// Inference Schema Identity
// ================================================================

pub use schema::{INFERENCE_SCHEMA_ID, INFERENCE_SCHEMA_VERSION};

// ================================================================
// Numerical Architecture Constants
// ================================================================

pub use schema::{
    F32_BYTES, F64_BYTES, MAX_TENSOR_RANK, REFERENCE_THRESHOLD, SCORE_MAX,
    SCORE_MIN, THRESHOLD_MAX, THRESHOLD_MIN,
};

// ================================================================
// Canonical Parameter Group Constants
// ================================================================

pub use schema::{
    BOOSTING_PARAMETER_GROUPS, CNN_PARAMETER_GROUP_COUNT, CNN_PARAMETER_GROUPS,
    LOGISTIC_PARAMETER_GROUP_COUNT, LOGISTIC_PARAMETER_GROUPS,
    MLP_PARAMETER_GROUP_COUNT, MLP_PARAMETER_GROUPS,
};

// ================================================================
// Model and Experiment Availability
// ================================================================

pub use schema::{
    enabled_experiment_count, enabled_experiment_schemas, enabled_experiments,
    enabled_model_families, enabled_model_family_count, is_artifact_enabled,
    is_experiment_enabled, is_model_enabled, model_cargo_feature,
};

// ================================================================
// Model Numerical Contracts
// ================================================================

pub use schema::{
    experiment_parameter_spec, experiment_schemas, fixed_parameter_count,
    fixed_parameter_payload_bytes, fixed_parameter_specs,
    has_variable_parameters, input_encoding, parameter_groups,
    parameter_precision, parameter_spec, parity_tolerance, requires_vocabulary,
    score_precision,
};

// ================================================================
// Configuration Validation
// ================================================================

pub use schema::{
    validate_configuration, validate_experiment_enabled,
    validate_experiment_model, validate_experiment_representation,
    validate_model_enabled, validate_model_representation,
    validate_representation_enabled,
};

// ================================================================
// Public Parameter Storage
// ================================================================

pub use parameters::{FixedParametersF32, FixedParametersF64};

// ================================================================
// Checked Resource Arithmetic
// ================================================================

pub use parameters::{
    checked_resource_add, checked_resource_mul, parameter_bytes_f32,
    parameter_bytes_f64, validate_resource_limit,
};

// ================================================================
// Parameter Cardinality and Numerical Validation
// ================================================================

pub use parameters::{
    validate_finite_parameters_f32, validate_finite_parameters_f64,
    validate_input_count, validate_parameter_count, validate_parameter_f32,
    validate_parameter_f64, validate_parameter_shape, validate_parameters_f32,
    validate_parameters_f64,
};

// ================================================================
// Bounded Parameter Allocation
// ================================================================

pub use parameters::{copy_parameters_f32, copy_parameters_f64};

// ================================================================
// Canonical Numerical Feature Validation
// ================================================================

pub use parameters::{
    validate_feature_f64, validate_feature_input, validate_features_f64,
};

// ================================================================
// Feature Precision Conversion
// ================================================================

pub use parameters::{
    convert_feature_f32, convert_feature_slice_f32, convert_features_f32,
};

// ================================================================
// Intermediate Numerical Computation Validation
// ================================================================

pub use parameters::{
    validate_computation_f32, validate_computation_f64,
    validate_computations_f32, validate_computations_f64,
};

// ================================================================
// Public Prediction Contract
// ================================================================

pub use prediction::{
    BinaryClass, DecisionThreshold, Prediction, PredictionParity,
    PredictionScore,
};

// ================================================================
// Canonical Classification Constants
// ================================================================

pub use prediction::{
    BINARY_CLASS_COUNT, NEGATIVE_CLASS_ID, POSITIVE_CLASS_ID,
};

// ================================================================
// Prediction and Classification Operations
// ================================================================

pub use prediction::{
    classify, classify_f32, classify_f64, compare_predictions, validate_score,
    validate_threshold,
};

// ================================================================
// Native Logistic Regression
// ================================================================

#[cfg(feature = "logistic")]
pub use logistic::{
    HybridLogisticRegression, LexicalLogisticRegression, LogisticOutput,
    LogisticParameters, LogisticRegression, StructuralLogisticRegression,
};

// ================================================================
// Logistic Regression Architecture Constants
// ================================================================

#[cfg(feature = "logistic")]
pub use logistic::{
    HYBRID_LOGISTIC_PARAMETER_BYTES, HYBRID_LOGISTIC_PARAMETER_COUNT,
    LEXICAL_LOGISTIC_PARAMETER_BYTES, LEXICAL_LOGISTIC_PARAMETER_COUNT,
    LOGISTIC_EXPERIMENTS, STRUCTURAL_LOGISTIC_PARAMETER_BYTES,
    STRUCTURAL_LOGISTIC_PARAMETER_COUNT,
};

// ================================================================
// Canonical Logistic Regression Constructors
// ================================================================

#[cfg(feature = "logistic")]
pub use logistic::{
    hybrid_logistic_regression, lexical_logistic_regression,
    structural_logistic_regression,
};

// ================================================================
// Native Gradient Boosting
// ================================================================

#[cfg(feature = "boosting")]
pub use boosting::{
    BoostingLimits, BoostingOutput, BoostingStatistics, GradientBoosting,
    HybridGradientBoosting, LexicalGradientBoosting, RegressionTree,
    StructuralGradientBoosting, TreeContribution, TreeNode, TreeOutput,
    TreeStatistics,
};

// ================================================================
// Gradient Boosting Architecture Constants
// ================================================================

#[cfg(feature = "boosting")]
pub use boosting::{
    BOOSTING_EXPERIMENTS, BOOSTING_GLOBAL_PARAMETER_COUNT,
    DEFAULT_MAX_ENSEMBLE_NODE_COUNT, DEFAULT_MAX_TREE_COUNT,
    DEFAULT_MAX_TREE_DEPTH, DEFAULT_MAX_TREE_NODE_COUNT, TREE_ROOT_INDEX,
};

// ================================================================
// Canonical Gradient Boosting Constructors
// ================================================================

#[cfg(feature = "boosting")]
pub use boosting::{
    hybrid_gradient_boosting, lexical_gradient_boosting,
    structural_gradient_boosting, validate_learning_rate,
};

// ================================================================
// Native Multilayer Perceptron
// ================================================================

#[cfg(feature = "mlp")]
pub use mlp::{
    DenseLayer, DenseWeights, HybridMlp, LexicalMlp, MlpFirstActivations,
    MlpFirstLayer, MlpOutput, MlpOutputLayer, MlpParameterArrays,
    MlpParameterSlices, MlpParameters, MlpSecondActivations, MlpSecondLayer,
    MlpTrace, MultilayerPerceptron, StructuralMlp,
};

// ================================================================
// Multilayer Perceptron Architecture Constants
// ================================================================

#[cfg(feature = "mlp")]
pub use mlp::{
    HYBRID_MLP_PARAMETER_BYTES, HYBRID_MLP_PARAMETER_COUNT,
    LEXICAL_MLP_PARAMETER_BYTES, LEXICAL_MLP_PARAMETER_COUNT, MLP_EXPERIMENTS,
    MLP_FIXED_PARAMETER_COUNT, MLP_OUTPUT_LAYER_PARAMETER_COUNT,
    MLP_SECOND_LAYER_PARAMETER_COUNT, STRUCTURAL_MLP_PARAMETER_BYTES,
    STRUCTURAL_MLP_PARAMETER_COUNT,
};

// ================================================================
// Canonical Multilayer Perceptron Constructors
// ================================================================

#[cfg(feature = "mlp")]
pub use mlp::{
    first_layer_parameter_count, hybrid_mlp, lexical_mlp, structural_mlp,
};

// ================================================================
// Native Siamese Convolutional Neural Network
// ================================================================

#[cfg(feature = "cnn")]
pub use cnn::{
    CnnHeadWeights, CnnOutput, CnnParameterArrays, CnnParameterSlices,
    CnnParameters, CnnTrace, ConvolutionBiases, ConvolutionFilter,
    ConvolutionWeights, DifferenceFeatures, EmbeddingMatrix, PooledFeatures,
    SiameseCnn,
};

// ================================================================
// Siamese CNN Architecture Constants
// ================================================================

#[cfg(feature = "cnn")]
pub use cnn::{
    CNN_ENCODER_BRANCH_COUNT, CNN_EXPERIMENT,
    CNN_MAX_PAIR_MULTIPLICATION_COUNT, CNN_MAX_SEQUENCE_MULTIPLICATION_COUNT,
    CNN_NUMERICAL_PAYLOAD_BYTES, CNN_WINDOW_MULTIPLICATION_COUNT,
};

// ================================================================
// Canonical Siamese CNN Constructor
// ================================================================

#[cfg(feature = "cnn")]
pub use cnn::siamese_cnn;

// ================================================================
// Unified Native Inference Interface
// ================================================================

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
))]
pub use model::{InferenceInput, InferenceModel, ModelOutput, NativeLogit};
// ================================================================
// Native Model Artifact Infrastructure
// ================================================================

#[cfg(feature = "artifact")]
pub use artifact::{
    ArtifactDigest, ArtifactHeader, ArtifactLimits, ArtifactView, ModelArtifact,
};

// ================================================================
// Model Artifact Format Constants
// ================================================================

#[cfg(feature = "artifact")]
pub use artifact::{
    ARTIFACT_DIGEST_BYTES, ARTIFACT_F32_ENCODING, ARTIFACT_F64_ENCODING,
    ARTIFACT_HEADER_BYTES, ARTIFACT_LEAF_NODE_TAG, ARTIFACT_MAGIC,
    ARTIFACT_MIN_BYTES, ARTIFACT_SPLIT_NODE_TAG, ARTIFACT_TREE_NODE_BYTES,
    ARTIFACT_VERSION, DEFAULT_MAX_ARTIFACT_BYTES,
    DEFAULT_MAX_ARTIFACT_PARAMETERS,
};

// ================================================================
// Artifact Integrity and Inspection
// ================================================================

#[cfg(feature = "artifact")]
pub use artifact::{
    artifact_schema_digest, inspect_artifact, sha256_digest,
    verify_artifact_digest,
};

// ================================================================
// Native Model Serialization and Reconstruction
// ================================================================

#[cfg(all(
    feature = "artifact",
    any(
        feature = "logistic",
        feature = "boosting",
        feature = "mlp",
        feature = "cnn",
    ),
))]
pub use artifact::{
    deserialize_model, deserialize_verified_model, load_model,
    load_verified_model, serialize_model,
};
