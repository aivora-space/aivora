//! Canonical architecture metadata for native model inference.
//!
//! This module connects the representation contracts established by
//! `aivora-representation` with the native mathematical models.
//!
//! It defines inference-specific metadata for:
//!
//! - Model-family availability.
//! - Numerical precision.
//! - Parameter tensor dimensions.
//! - Parameter storage requirements.
//! - Experimental compatibility.
//! - Tensor storage ordering.
//!
//! Canonical experiment identities, representation dimensions and
//! numerical parity tolerances are imported from the representation
//! library rather than independently redefined.
//!
//! Architecture metadata remains available when all optional model
//! families and representation routes are disabled.
//!
//! This module does not establish a serialized binary artifact format.
//! Tensor ordering describes the mathematical storage contract.
//! Serialized identifiers, headers and payload offsets are governed
//! by the separately approved artifact specification.

use std::fmt;

use crate::error::{
    InferenceError, InferenceResult, ParameterKind, ResourceKind,
};

pub use aivora_representation::{
    ExperimentId, ModelFamily, RepresentationKind,
};

pub use aivora_representation::{
    BOOSTING_PARITY_TOLERANCE, CNN_CONV_BIAS_COUNT, CNN_CONV_PARAMETER_COUNT,
    CNN_CONV_WEIGHT_COUNT, CNN_EMBEDDING_DIM, CNN_EMBEDDING_PARAMETER_COUNT,
    CNN_FILTER_COUNT, CNN_HEAD_BIAS_COUNT, CNN_HEAD_INPUT_DIM,
    CNN_HEAD_PARAMETER_COUNT, CNN_HEAD_WEIGHT_COUNT, CNN_KERNEL_WIDTH,
    CNN_OUTPUT_DIM, CNN_PARAMETER_COUNT, CNN_PARAMETER_PAYLOAD_BYTES,
    CNN_PARITY_TOLERANCE, CNN_POOLED_DIM, CNN_STRIDE, CNN_WINDOW_COUNT,
    EXPERIMENT_COUNT, FEATURE_MAX_VALUE, FEATURE_MIN_VALUE,
    HANDCRAFTED_EXPERIMENT_COUNT, HYBRID_FEATURE_COUNT,
    LEARNED_EXPERIMENT_COUNT, LEXICAL_FEATURE_COUNT, LOGISTIC_PARITY_TOLERANCE,
    MLP_HIDDEN_ONE_DIM, MLP_HIDDEN_TWO_DIM, MLP_OUTPUT_DIM,
    MLP_PARITY_TOLERANCE, MODEL_FAMILY_COUNT, PAD_TOKEN_ID,
    REPRESENTATION_SCHEMA_ID, REPRESENTATION_SCHEMA_VERSION, SEQUENCE_LENGTH,
    STRUCTURAL_FEATURE_COUNT, UNK_TOKEN_ID, VOCABULARY_SIZE,
};

// ================================================================
// Inference Schema Identity
// ================================================================

/// Semantic identity of the native inference architecture.
///
/// This identifier describes the mathematical inference contract.
/// It is independent of the eventual binary artifact format.
pub const INFERENCE_SCHEMA_ID: &str = "aivora-inference-2026-11-30";

/// Version of the inference architecture schema.
pub const INFERENCE_SCHEMA_VERSION: u32 = 1;

/// Number of bytes occupied by an IEEE 754 binary32 value.
pub const F32_BYTES: usize = size_of::<f32>();

/// Number of bytes occupied by an IEEE 754 binary64 value.
pub const F64_BYTES: usize = size_of::<f64>();

/// Maximum rank of a fixed parameter tensor in the architecture.
///
/// Scalars have rank zero. Convolution weights have rank three.
pub const MAX_TENSOR_RANK: usize = 3;

/// Minimum supported classification score.
pub const SCORE_MIN: f64 = 0.0;

/// Maximum supported classification score.
pub const SCORE_MAX: f64 = 1.0;

/// Minimum supported decision threshold.
pub const THRESHOLD_MIN: f64 = 0.0;

/// Maximum supported decision threshold.
pub const THRESHOLD_MAX: f64 = 1.0;

/// Conventional decision threshold for synthetic fixtures.
///
/// Experimental thresholds must be supplied by the research
/// pipeline after validation-based threshold selection.
///
/// This constant is not an experimental threshold-selection policy.
pub const REFERENCE_THRESHOLD: f64 = 0.5;

/// Number of fixed logistic regression parameter groups.
pub const LOGISTIC_PARAMETER_GROUP_COUNT: usize = 2;

/// Number of fixed multilayer perceptron parameter groups.
pub const MLP_PARAMETER_GROUP_COUNT: usize = 6;

/// Number of fixed Siamese CNN parameter groups.
pub const CNN_PARAMETER_GROUP_COUNT: usize = 5;

// ================================================================
// Canonical Parameter Groups
// ================================================================

/// Ordered mathematical parameter groups for logistic regression.
///
/// This ordering is not a binary artifact serialization contract.
pub const LOGISTIC_PARAMETER_GROUPS: [ParameterKind;
    LOGISTIC_PARAMETER_GROUP_COUNT] =
    [ParameterKind::LogisticWeights, ParameterKind::LogisticBias];

/// Ordered mathematical parameter groups for gradient boosting.
///
/// Threshold and leaf-value cardinalities depend on the ensemble.
///
/// Tree indices and other structural metadata are not numerical
/// model parameters.
pub const BOOSTING_PARAMETER_GROUPS: [ParameterKind; 4] = [
    ParameterKind::BoostingInitialScore,
    ParameterKind::BoostingLearningRate,
    ParameterKind::TreeThresholds,
    ParameterKind::TreeLeafValues,
];

/// Ordered mathematical parameter groups for the multilayer
/// perceptron.
pub const MLP_PARAMETER_GROUPS: [ParameterKind; MLP_PARAMETER_GROUP_COUNT] = [
    ParameterKind::MlpFirstWeights,
    ParameterKind::MlpFirstBias,
    ParameterKind::MlpSecondWeights,
    ParameterKind::MlpSecondBias,
    ParameterKind::MlpOutputWeights,
    ParameterKind::MlpOutputBias,
];

/// Ordered mathematical parameter groups for the Siamese CNN.
///
/// Shared encoder parameters are counted exactly once.
pub const CNN_PARAMETER_GROUPS: [ParameterKind; CNN_PARAMETER_GROUP_COUNT] = [
    ParameterKind::CnnEmbedding,
    ParameterKind::CnnConvolutionWeights,
    ParameterKind::CnnConvolutionBias,
    ParameterKind::CnnHeadWeights,
    ParameterKind::CnnHeadBias,
];

// ================================================================
// Numerical Precision
// ================================================================

/// Floating-point precision used by model parameters or arithmetic.
///
/// These variants describe semantic numerical types. Their native
/// discriminants must not be serialized into model artifacts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum NumericPrecision {
    /// IEEE 754 binary32.
    F32,

    /// IEEE 754 binary64.
    F64,
}

impl NumericPrecision {
    /// All supported floating-point precisions.
    pub const ALL: [Self; 2] = [Self::F32, Self::F64];

    /// Returns the canonical numerical type name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F64 => "f64",
        }
    }

    /// Returns the number of bytes occupied by one value.
    #[must_use]
    pub const fn bytes(self) -> usize {
        match self {
            Self::F32 => F32_BYTES,
            Self::F64 => F64_BYTES,
        }
    }

    /// Returns the number of bits occupied by one value.
    #[must_use]
    pub const fn bits(self) -> usize {
        self.bytes() * 8
    }

    /// Returns whether this is single precision.
    #[must_use]
    pub const fn is_single(self) -> bool {
        matches!(self, Self::F32)
    }

    /// Returns whether this is double precision.
    #[must_use]
    pub const fn is_double(self) -> bool {
        matches!(self, Self::F64)
    }

    /// Resolves an exact canonical numerical type name.
    ///
    /// Names are case-sensitive and are not trimmed.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "f32" => Some(Self::F32),
            "f64" => Some(Self::F64),
            _ => None,
        }
    }

    /// Calculates the byte count required by a numerical payload.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::SizeOverflow`] if multiplication
    /// exceeds the supported integer domain.
    pub fn payload_bytes(self, count: usize) -> InferenceResult<usize> {
        count
            .checked_mul(self.bytes())
            .ok_or(InferenceError::SizeOverflow {
                resource: ResourceKind::ParameterBytes,
            })
    }
}

impl fmt::Display for NumericPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ================================================================
// Model Input Encoding
// ================================================================

/// Numerical encoding consumed by a model forward pass.
///
/// Canonical handcrafted features originate as `f64`.
///
/// Gradient boosting and the multilayer perceptron explicitly
/// convert these features to `f32` according to the reference
/// training implementation.
///
/// The CNN consumes token identifiers rather than a floating-point
/// feature vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum InputEncoding {
    /// Double-precision handcrafted numerical features.
    FeaturesF64,

    /// Single-precision handcrafted numerical features.
    FeaturesF32,

    /// Unsigned eight-bit token identifiers.
    TokenIdsU8,
}

impl InputEncoding {
    /// All supported model input encodings.
    pub const ALL: [Self; 3] =
        [Self::FeaturesF64, Self::FeaturesF32, Self::TokenIdsU8];

    /// Returns the canonical semantic encoding name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::FeaturesF64 => "features_f64",
            Self::FeaturesF32 => "features_f32",
            Self::TokenIdsU8 => "token_ids_u8",
        }
    }

    /// Returns the size of one numerical input element.
    #[must_use]
    pub const fn element_bytes(self) -> usize {
        match self {
            Self::FeaturesF64 => F64_BYTES,
            Self::FeaturesF32 => F32_BYTES,
            Self::TokenIdsU8 => size_of::<u8>(),
        }
    }

    /// Returns whether the encoding contains handcrafted features.
    #[must_use]
    pub const fn is_handcrafted(self) -> bool {
        matches!(self, Self::FeaturesF64 | Self::FeaturesF32)
    }

    /// Returns whether the encoding contains token identifiers.
    #[must_use]
    pub const fn is_sequence(self) -> bool {
        matches!(self, Self::TokenIdsU8)
    }

    /// Returns the floating-point precision, when applicable.
    #[must_use]
    pub const fn precision(self) -> Option<NumericPrecision> {
        match self {
            Self::FeaturesF64 => Some(NumericPrecision::F64),
            Self::FeaturesF32 => Some(NumericPrecision::F32),
            Self::TokenIdsU8 => None,
        }
    }

    /// Returns whether canonical handcrafted features require a
    /// conversion from `f64` to `f32`.
    #[must_use]
    pub const fn requires_feature_conversion(self) -> bool {
        matches!(self, Self::FeaturesF32)
    }
}

impl fmt::Display for InputEncoding {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ================================================================
// Tensor Layout
// ================================================================

/// Mathematical ordering of a fixed parameter tensor.
///
/// These layouts describe in-memory indexing conventions for
/// native inference and reference numerical verification.
///
/// They do not establish serialized artifact identifiers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum TensorLayout {
    /// A scalar numerical value.
    Scalar,

    /// A contiguous one-dimensional numerical vector.
    Vector,

    /// A dense matrix ordered by output, then input.
    ///
    /// The input axis is the fastest-changing axis.
    OutputInput,

    /// An embedding matrix ordered by token, then channel.
    ///
    /// The embedding channel is the fastest-changing axis.
    TokenChannel,

    /// A convolution tensor ordered by output filter, input
    /// channel and kernel position.
    ///
    /// The kernel axis is the fastest-changing axis.
    OutputChannelKernel,
}

impl TensorLayout {
    /// All supported fixed tensor layouts.
    pub const ALL: [Self; 5] = [
        Self::Scalar,
        Self::Vector,
        Self::OutputInput,
        Self::TokenChannel,
        Self::OutputChannelKernel,
    ];

    /// Returns the canonical mathematical layout name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Scalar => "scalar",
            Self::Vector => "vector",
            Self::OutputInput => "output_input",
            Self::TokenChannel => "token_channel",
            Self::OutputChannelKernel => "output_channel_kernel",
        }
    }

    /// Returns the tensor rank required by this layout.
    #[must_use]
    pub const fn rank(self) -> usize {
        match self {
            Self::Scalar => 0,
            Self::Vector => 1,
            Self::OutputInput | Self::TokenChannel => 2,
            Self::OutputChannelKernel => 3,
        }
    }
}

impl fmt::Display for TensorLayout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ================================================================
// Fixed Tensor Shape
// ================================================================

/// Validated shape of a fixed numerical parameter tensor.
///
/// The shape stores up to three positive dimensions without heap
/// allocation.
///
/// Scalar tensors have rank zero and contain exactly one numerical
/// element.
///
/// Unused dimension slots are internal implementation details and
/// are not exposed through [`Self::dimensions`].
///
/// # Examples
///
/// ```
/// use aivora_inference::schema::TensorShape;
///
/// let shape = TensorShape::matrix(16, 11).unwrap();
///
/// assert_eq!(shape.rank(), 2);
/// assert_eq!(shape.dimensions(), &[16, 11]);
/// assert_eq!(shape.element_count(), 176);
/// assert_eq!(shape.offset(&[1, 2]), Some(13));
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TensorShape {
    dimensions: [usize; MAX_TENSOR_RANK],
    rank: usize,
    elements: usize,
}

impl TensorShape {
    /// Constructs the canonical scalar shape.
    #[must_use]
    pub const fn scalar() -> Self {
        Self {
            dimensions: [1; MAX_TENSOR_RANK],
            rank: 0,
            elements: 1,
        }
    }

    /// Constructs a validated one-dimensional shape.
    ///
    /// Returns `None` for a zero dimension.
    #[must_use]
    pub const fn vector(length: usize) -> Option<Self> {
        if length == 0 {
            return None;
        }

        Some(Self {
            dimensions: [length, 1, 1],
            rank: 1,
            elements: length,
        })
    }

    /// Constructs a validated two-dimensional shape.
    ///
    /// Returns `None` for zero dimensions or element-count
    /// overflow.
    #[must_use]
    pub const fn matrix(rows: usize, columns: usize) -> Option<Self> {
        if rows == 0 || columns == 0 {
            return None;
        }

        let Some(elements) = rows.checked_mul(columns) else {
            return None;
        };

        Some(Self {
            dimensions: [rows, columns, 1],
            rank: 2,
            elements,
        })
    }

    /// Constructs a validated three-dimensional shape.
    ///
    /// Returns `None` for zero dimensions or element-count
    /// overflow.
    #[must_use]
    pub const fn rank_three(
        first: usize,
        second: usize,
        third: usize,
    ) -> Option<Self> {
        if first == 0 || second == 0 || third == 0 {
            return None;
        }

        let Some(partial) = first.checked_mul(second) else {
            return None;
        };

        let Some(elements) = partial.checked_mul(third) else {
            return None;
        };

        Some(Self {
            dimensions: [first, second, third],
            rank: 3,
            elements,
        })
    }

    /// Constructs a tensor shape from a borrowed dimension sequence.
    ///
    /// Empty dimensions describe a scalar.
    ///
    /// Returns `None` for unsupported rank, zero dimensions or
    /// element-count overflow.
    #[must_use]
    pub fn from_dimensions(dimensions: &[usize]) -> Option<Self> {
        match dimensions {
            [] => Some(Self::scalar()),

            [length] => Self::vector(*length),

            [rows, columns] => Self::matrix(*rows, *columns),

            [first, second, third] => Self::rank_three(*first, *second, *third),

            _ => None,
        }
    }

    /// Returns the number of tensor axes.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Returns the active tensor dimensions.
    #[must_use]
    pub fn dimensions(&self) -> &[usize] {
        &self.dimensions[..self.rank]
    }

    /// Returns the dimension associated with an axis.
    #[must_use]
    pub const fn dimension(&self, axis: usize) -> Option<usize> {
        if axis < self.rank {
            Some(self.dimensions[axis])
        } else {
            None
        }
    }

    /// Returns the total number of numerical elements.
    #[must_use]
    pub const fn element_count(&self) -> usize {
        self.elements
    }

    /// Returns whether this shape describes a scalar.
    #[must_use]
    pub const fn is_scalar(&self) -> bool {
        self.rank == 0
    }

    /// Returns whether this shape describes a vector.
    #[must_use]
    pub const fn is_vector(&self) -> bool {
        self.rank == 1
    }

    /// Returns whether this shape describes a matrix.
    #[must_use]
    pub const fn is_matrix(&self) -> bool {
        self.rank == 2
    }

    /// Returns whether this shape has three axes.
    #[must_use]
    pub const fn is_rank_three(&self) -> bool {
        self.rank == 3
    }

    /// Returns whether this shape has the rank required by a layout.
    #[must_use]
    pub const fn supports_layout(&self, layout: TensorLayout) -> bool {
        self.rank == layout.rank()
    }

    /// Returns the raw numerical payload size.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::SizeOverflow`] if the byte count
    /// exceeds the supported integer domain.
    pub fn payload_bytes(
        &self,
        precision: NumericPrecision,
    ) -> InferenceResult<usize> {
        precision.payload_bytes(self.elements)
    }

    /// Resolves a row-major tensor coordinate into a flat offset.
    ///
    /// The final axis is the fastest-changing axis.
    ///
    /// A scalar accepts an empty coordinate sequence and returns
    /// offset zero.
    ///
    /// Returns `None` when the coordinate rank or any coordinate
    /// is outside the tensor shape.
    #[must_use]
    pub fn offset(&self, indices: &[usize]) -> Option<usize> {
        if indices.len() != self.rank {
            return None;
        }

        let mut offset = 0_usize;

        for (&index, &dimension) in indices.iter().zip(self.dimensions()) {
            if index >= dimension {
                return None;
            }

            offset = offset.checked_mul(dimension)?.checked_add(index)?;
        }

        Some(offset)
    }

    /// Resolves a flat offset into row-major tensor coordinates.
    ///
    /// Active coordinates occupy the first `rank()` positions.
    /// Remaining positions contain zero.
    ///
    /// Returns `None` when the offset is outside the tensor.
    #[must_use]
    pub fn coordinates(
        &self,
        offset: usize,
    ) -> Option<[usize; MAX_TENSOR_RANK]> {
        if offset >= self.elements {
            return None;
        }

        let mut coordinates = [0; MAX_TENSOR_RANK];
        let mut remaining = offset;

        for axis in (0..self.rank).rev() {
            let dimension = self.dimensions[axis];

            coordinates[axis] = remaining % dimension;
            remaining /= dimension;
        }

        Some(coordinates)
    }
}

impl fmt::Display for TensorShape {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.is_scalar() {
            return f.write_str("scalar");
        }

        f.write_str("[")?;

        for (index, dimension) in self.dimensions().iter().enumerate() {
            if index != 0 {
                f.write_str(", ")?;
            }

            write!(f, "{dimension}")?;
        }

        f.write_str("]")
    }
}

// ================================================================
// Parameter Tensor Specification
// ================================================================

/// Immutable specification of a fixed model parameter tensor.
///
/// Specifications are produced from the canonical experimental
/// architecture. Their fields cannot be independently modified.
///
/// Gradient boosting tree thresholds and leaf values do not have
/// fixed tensor specifications because their dimensions depend on
/// the trained ensemble.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ParameterSpec {
    kind: ParameterKind,
    precision: NumericPrecision,
    layout: TensorLayout,
    shape: TensorShape,
}

impl ParameterSpec {
    fn new(
        kind: ParameterKind,
        precision: NumericPrecision,
        layout: TensorLayout,
        shape: TensorShape,
    ) -> Self {
        debug_assert!(shape.supports_layout(layout));

        Self {
            kind,
            precision,
            layout,
            shape,
        }
    }

    /// Returns the semantic parameter identity.
    #[must_use]
    pub const fn kind(&self) -> ParameterKind {
        self.kind
    }

    /// Returns the model family owning the parameter.
    #[must_use]
    pub const fn model_family(&self) -> ModelFamily {
        self.kind.model_family()
    }

    /// Returns the required numerical precision.
    #[must_use]
    pub const fn precision(&self) -> NumericPrecision {
        self.precision
    }

    /// Returns the mathematical tensor layout.
    #[must_use]
    pub const fn layout(&self) -> TensorLayout {
        self.layout
    }

    /// Returns the validated tensor shape.
    #[must_use]
    pub const fn shape(&self) -> TensorShape {
        self.shape
    }

    /// Returns the required numerical element count.
    #[must_use]
    pub const fn element_count(&self) -> usize {
        self.shape.element_count()
    }

    /// Returns the raw numerical parameter payload size.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::SizeOverflow`] if the byte count
    /// cannot be represented by `usize`.
    pub fn payload_bytes(&self) -> InferenceResult<usize> {
        self.shape.payload_bytes(self.precision)
    }

    /// Validates the numerical parameter element count.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidParameterCount`] when the
    /// supplied count does not match the specification.
    pub fn validate_count(&self, actual: usize) -> InferenceResult<()> {
        let expected = self.element_count();

        if actual != expected {
            return Err(InferenceError::InvalidParameterCount {
                parameter: self.kind,
                expected,
                actual,
            });
        }

        Ok(())
    }

    /// Validates every tensor dimension in canonical axis order.
    ///
    /// A rank mismatch is reported as a dimension mismatch at the
    /// first missing or unexpected axis.
    ///
    /// A zero expected dimension indicates an unexpected axis.
    /// A zero actual dimension indicates a missing axis.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidTensorDimension`] for
    /// the first incompatible axis.
    pub fn validate_dimensions(&self, actual: &[usize]) -> InferenceResult<()> {
        let expected = self.shape.dimensions();
        let axes = expected.len().max(actual.len());

        for axis in 0..axes {
            match (expected.get(axis), actual.get(axis)) {
                (Some(expected), Some(actual)) if expected == actual => {}

                (expected, actual) => {
                    return Err(InferenceError::InvalidTensorDimension {
                        parameter: self.kind,
                        axis,
                        expected: expected.copied().unwrap_or(0),
                        actual: actual.copied().unwrap_or(0),
                    });
                }
            }
        }

        Ok(())
    }
}

// ================================================================
// Compile-Time Model Availability
// ================================================================

/// Returns whether a mathematical model family is enabled.
///
/// Model-family availability is controlled independently through
/// Cargo features.
///
/// Representation availability is evaluated separately.
#[must_use]
pub const fn is_model_enabled(model: ModelFamily) -> bool {
    (cfg!(feature = "logistic")
        && matches!(model, ModelFamily::LogisticRegression))
        || (cfg!(feature = "boosting")
            && matches!(model, ModelFamily::GradientBoosting))
        || (cfg!(feature = "mlp")
            && matches!(model, ModelFamily::MultilayerPerceptron))
        || (cfg!(feature = "cnn") && matches!(model, ModelFamily::SiameseCnn))
}

/// Returns the inference Cargo feature for a model family.
///
/// Returns `None` for a future model family not recognized by this
/// inference implementation.
#[must_use]
pub fn model_cargo_feature(model: ModelFamily) -> Option<&'static str> {
    if model == ModelFamily::LogisticRegression {
        Some("logistic")
    } else if model == ModelFamily::GradientBoosting {
        Some("boosting")
    } else if model == ModelFamily::MultilayerPerceptron {
        Some("mlp")
    } else if model == ModelFamily::SiameseCnn {
        Some("cnn")
    } else {
        None
    }
}

/// Iterates over enabled mathematical model families.
///
/// Iteration preserves the canonical model-family ordering.
pub fn enabled_model_families() -> impl DoubleEndedIterator<Item = ModelFamily>
{
    ModelFamily::ALL
        .into_iter()
        .filter(|model| is_model_enabled(*model))
}

/// Returns the number of enabled mathematical model families.
#[must_use]
pub fn enabled_model_family_count() -> usize {
    enabled_model_families().count()
}

/// Returns whether binary artifact support is enabled.
#[must_use]
pub const fn is_artifact_enabled() -> bool {
    cfg!(feature = "artifact")
}

/// Returns whether an experiment has both its mathematical model
/// and required representation route enabled.
///
/// This describes compile-time configuration, not the availability
/// of trained model parameters.
#[must_use]
pub fn is_experiment_enabled(experiment: ExperimentId) -> bool {
    is_model_enabled(experiment.model_family())
        && experiment.representation().is_enabled()
}

/// Iterates over enabled canonical experiments.
///
/// Iteration preserves the canonical experimental order.
pub fn enabled_experiments() -> impl DoubleEndedIterator<Item = ExperimentId> {
    ExperimentId::ALL
        .into_iter()
        .filter(|experiment| is_experiment_enabled(*experiment))
}

/// Returns the number of enabled canonical experiments.
#[must_use]
pub fn enabled_experiment_count() -> usize {
    enabled_experiments().count()
}

// ================================================================
// Model Numerical Contracts
// ================================================================

/// Returns the numerical parameter precision of a model family.
///
/// Gradient boosting structural indices are not floating-point
/// parameters and are not described by this function.
#[must_use]
pub fn parameter_precision(model: ModelFamily) -> Option<NumericPrecision> {
    if model == ModelFamily::LogisticRegression
        || model == ModelFamily::GradientBoosting
    {
        Some(NumericPrecision::F64)
    } else if model == ModelFamily::MultilayerPerceptron
        || model == ModelFamily::SiameseCnn
    {
        Some(NumericPrecision::F32)
    } else {
        None
    }
}

/// Returns the native model input encoding.
///
/// The gradient boosting input encoding describes the converted
/// feature vector used for reference-compatible split comparisons.
#[must_use]
pub fn input_encoding(model: ModelFamily) -> Option<InputEncoding> {
    if model == ModelFamily::LogisticRegression {
        Some(InputEncoding::FeaturesF64)
    } else if model == ModelFamily::GradientBoosting
        || model == ModelFamily::MultilayerPerceptron
    {
        Some(InputEncoding::FeaturesF32)
    } else if model == ModelFamily::SiameseCnn {
        Some(InputEncoding::TokenIdsU8)
    } else {
        None
    }
}

/// Returns the native arithmetic precision of the model score.
///
/// Public prediction types may widen a single-precision score
/// without changing its original numerical value.
#[must_use]
pub fn score_precision(model: ModelFamily) -> Option<NumericPrecision> {
    parameter_precision(model)
}

/// Returns the canonical absolute numerical parity tolerance.
///
/// Tolerances originate from `aivora-representation`.
#[must_use]
pub fn parity_tolerance(model: ModelFamily) -> Option<f64> {
    if model == ModelFamily::LogisticRegression {
        Some(LOGISTIC_PARITY_TOLERANCE)
    } else if model == ModelFamily::GradientBoosting {
        Some(BOOSTING_PARITY_TOLERANCE)
    } else if model == ModelFamily::MultilayerPerceptron {
        Some(MLP_PARITY_TOLERANCE)
    } else if model == ModelFamily::SiameseCnn {
        Some(CNN_PARITY_TOLERANCE)
    } else {
        None
    }
}

/// Returns the ordered semantic parameter groups of a model.
///
/// The returned slice does not depend on compile-time model
/// availability.
///
/// Returns an empty slice for an unrecognized future model family.
#[must_use]
pub fn parameter_groups(model: ModelFamily) -> &'static [ParameterKind] {
    if model == ModelFamily::LogisticRegression {
        &LOGISTIC_PARAMETER_GROUPS
    } else if model == ModelFamily::GradientBoosting {
        &BOOSTING_PARAMETER_GROUPS
    } else if model == ModelFamily::MultilayerPerceptron {
        &MLP_PARAMETER_GROUPS
    } else if model == ModelFamily::SiameseCnn {
        &CNN_PARAMETER_GROUPS
    } else {
        &[]
    }
}

/// Returns whether a model requires a frozen vocabulary identity.
#[must_use]
pub fn requires_vocabulary(model: ModelFamily) -> bool {
    model == ModelFamily::SiameseCnn
}

/// Returns whether a model has variable-dimensional parameters.
#[must_use]
pub fn has_variable_parameters(model: ModelFamily) -> bool {
    model == ModelFamily::GradientBoosting
}

// ================================================================
// Configuration Validation
// ================================================================

/// Validates mathematical model and representation compatibility.
///
/// This function checks architectural compatibility independently
/// of Cargo features.
///
/// # Errors
///
/// Returns [`InferenceError::UnsupportedConfiguration`] if the
/// model family does not support the representation.
pub fn validate_model_representation(
    model: ModelFamily,
    representation: RepresentationKind,
) -> InferenceResult<()> {
    if parameter_precision(model).is_none()
        || !representation.supports_model(model)
    {
        return Err(InferenceError::UnsupportedConfiguration {
            model,
            representation,
        });
    }

    Ok(())
}

/// Validates compile-time mathematical model availability.
///
/// # Errors
///
/// Returns [`InferenceError::DisabledModel`] if the model family
/// is not enabled by the current Cargo configuration.
pub fn validate_model_enabled(model: ModelFamily) -> InferenceResult<()> {
    if !is_model_enabled(model) {
        return Err(InferenceError::DisabledModel { model });
    }

    Ok(())
}

/// Validates compile-time representation availability.
///
/// # Errors
///
/// Returns [`InferenceError::DisabledRepresentation`] if the
/// representation route is unavailable.
pub fn validate_representation_enabled(
    representation: RepresentationKind,
) -> InferenceResult<()> {
    if !representation.is_enabled() {
        return Err(InferenceError::DisabledRepresentation { representation });
    }

    Ok(())
}

/// Validates the model family associated with an experiment.
///
/// # Errors
///
/// Returns [`InferenceError::ModelFamilyMismatch`] when the
/// supplied family differs from the canonical experiment family.
pub fn validate_experiment_model(
    experiment: ExperimentId,
    actual: ModelFamily,
) -> InferenceResult<()> {
    let expected = experiment.model_family();

    if expected != actual {
        return Err(InferenceError::ModelFamilyMismatch {
            experiment,
            expected,
            actual,
        });
    }

    Ok(())
}

/// Validates the representation associated with an experiment.
///
/// Equal dimensionality does not establish compatibility.
///
/// # Errors
///
/// Returns [`InferenceError::RepresentationMismatch`] when the
/// supplied representation differs from the required identity.
pub fn validate_experiment_representation(
    experiment: ExperimentId,
    actual: RepresentationKind,
) -> InferenceResult<()> {
    let expected = experiment.representation();

    if expected != actual {
        return Err(InferenceError::RepresentationMismatch {
            expected,
            actual,
        });
    }

    Ok(())
}

/// Validates that an experimental configuration can be executed.
///
/// Architectural compatibility is checked first, followed by model
/// availability and representation availability.
///
/// # Errors
///
/// Returns an unsupported configuration, disabled model or
/// disabled representation error when validation fails.
pub fn validate_experiment_enabled(
    experiment: ExperimentId,
) -> InferenceResult<()> {
    let model = experiment.model_family();
    let representation = experiment.representation();

    validate_model_representation(model, representation)?;
    validate_model_enabled(model)?;
    validate_representation_enabled(representation)?;

    Ok(())
}

/// Validates the complete identity of an experimental configuration.
///
/// Validation order is:
///
/// 1. Canonical model identity.
/// 2. Canonical representation identity.
/// 3. Architectural compatibility.
/// 4. Compile-time model availability.
/// 5. Compile-time representation availability.
///
/// # Errors
///
/// Returns the first configuration error encountered.
pub fn validate_configuration(
    experiment: ExperimentId,
    model: ModelFamily,
    representation: RepresentationKind,
) -> InferenceResult<()> {
    validate_experiment_model(experiment, model)?;

    validate_experiment_representation(experiment, representation)?;

    validate_experiment_enabled(experiment)
}

// ================================================================
// Fixed Parameter Tensor Construction
// ================================================================

/// Returns the canonical fixed tensor specification for a parameter.
///
/// Parameter identity determines the owning mathematical model.
///
/// The supplied representation determines input dimensions for
/// handcrafted model families.
///
/// This function is independent of enabled Cargo features.
///
/// Returns `None` for incompatible representations or parameter
/// groups whose dimensionality depends on trained tree structure.
///
/// # Examples
///
/// ```
/// use aivora_inference::error::ParameterKind;
/// use aivora_inference::schema::{
///     RepresentationKind,
///     parameter_spec,
/// };
///
/// let spec = parameter_spec(
///     RepresentationKind::Hybrid,
///     ParameterKind::MlpFirstWeights,
/// ).unwrap();
///
/// assert_eq!(spec.shape().dimensions(), &[16, 22]);
/// assert_eq!(spec.element_count(), 352);
/// assert_eq!(spec.payload_bytes().unwrap(), 1408);
/// ```
#[must_use]
pub fn parameter_spec(
    representation: RepresentationKind,
    parameter: ParameterKind,
) -> Option<ParameterSpec> {
    let model = parameter.model_family();

    if !representation.supports_model(model) {
        return None;
    }

    let precision = parameter_precision(model)?;

    let (layout, shape) = match parameter {
        ParameterKind::LogisticWeights => (
            TensorLayout::Vector,
            TensorShape::vector(representation.feature_count()?)?,
        ),

        ParameterKind::LogisticBias
        | ParameterKind::BoostingInitialScore
        | ParameterKind::BoostingLearningRate => {
            (TensorLayout::Scalar, TensorShape::scalar())
        }

        ParameterKind::TreeThresholds | ParameterKind::TreeLeafValues => {
            return None;
        }

        ParameterKind::MlpFirstWeights => (
            TensorLayout::OutputInput,
            TensorShape::matrix(
                MLP_HIDDEN_ONE_DIM,
                representation.feature_count()?,
            )?,
        ),

        ParameterKind::MlpFirstBias => (
            TensorLayout::Vector,
            TensorShape::vector(MLP_HIDDEN_ONE_DIM)?,
        ),

        ParameterKind::MlpSecondWeights => (
            TensorLayout::OutputInput,
            TensorShape::matrix(MLP_HIDDEN_TWO_DIM, MLP_HIDDEN_ONE_DIM)?,
        ),

        ParameterKind::MlpSecondBias => (
            TensorLayout::Vector,
            TensorShape::vector(MLP_HIDDEN_TWO_DIM)?,
        ),

        ParameterKind::MlpOutputWeights => (
            TensorLayout::OutputInput,
            TensorShape::matrix(MLP_OUTPUT_DIM, MLP_HIDDEN_TWO_DIM)?,
        ),

        ParameterKind::MlpOutputBias => {
            (TensorLayout::Vector, TensorShape::vector(MLP_OUTPUT_DIM)?)
        }

        ParameterKind::CnnEmbedding => (
            TensorLayout::TokenChannel,
            TensorShape::matrix(VOCABULARY_SIZE, CNN_EMBEDDING_DIM)?,
        ),

        ParameterKind::CnnConvolutionWeights => (
            TensorLayout::OutputChannelKernel,
            TensorShape::rank_three(
                CNN_FILTER_COUNT,
                CNN_EMBEDDING_DIM,
                CNN_KERNEL_WIDTH,
            )?,
        ),

        ParameterKind::CnnConvolutionBias => {
            (TensorLayout::Vector, TensorShape::vector(CNN_FILTER_COUNT)?)
        }

        ParameterKind::CnnHeadWeights => (
            TensorLayout::OutputInput,
            TensorShape::matrix(CNN_OUTPUT_DIM, CNN_HEAD_INPUT_DIM)?,
        ),

        ParameterKind::CnnHeadBias => {
            (TensorLayout::Vector, TensorShape::vector(CNN_OUTPUT_DIM)?)
        }
    };

    Some(ParameterSpec::new(parameter, precision, layout, shape))
}

/// Returns a fixed parameter specification for an experiment.
///
/// Returns `None` if the parameter belongs to another model family
/// or has variable dimensionality.
#[must_use]
pub fn experiment_parameter_spec(
    experiment: ExperimentId,
    parameter: ParameterKind,
) -> Option<ParameterSpec> {
    if experiment.model_family() != parameter.model_family() {
        return None;
    }

    parameter_spec(experiment.representation(), parameter)
}

/// Iterates over fixed parameter specifications for an experiment.
///
/// Gradient boosting exposes its fixed scalar metadata here.
/// Variable tree parameters must be obtained from the validated
/// ensemble itself.
///
/// The ordering is mathematical, not a serialized wire format.
pub fn fixed_parameter_specs(
    experiment: ExperimentId,
) -> impl DoubleEndedIterator<Item = ParameterSpec> {
    parameter_groups(experiment.model_family())
        .iter()
        .copied()
        .filter_map(move |parameter| {
            experiment_parameter_spec(experiment, parameter)
        })
}

/// Returns the total fixed numerical parameter count.
///
/// Gradient boosting returns `None` because its complete parameter
/// cardinality is not known before the ensemble is constructed.
///
/// Incompatible mathematical configurations also return `None`.
#[must_use]
pub fn fixed_parameter_count(
    model: ModelFamily,
    representation: RepresentationKind,
) -> Option<usize> {
    if has_variable_parameters(model) || !representation.supports_model(model) {
        return None;
    }

    let groups = parameter_groups(model);

    if groups.is_empty() {
        return None;
    }

    groups.iter().try_fold(0_usize, |total, &parameter| {
        let spec = parameter_spec(representation, parameter)?;

        total.checked_add(spec.element_count())
    })
}

/// Returns the complete fixed raw parameter payload size.
///
/// Gradient boosting and incompatible configurations return
/// `None`.
///
/// Thresholds, vocabulary data, metadata and working memory are
/// excluded.
#[must_use]
pub fn fixed_parameter_payload_bytes(
    model: ModelFamily,
    representation: RepresentationKind,
) -> Option<usize> {
    let count = fixed_parameter_count(model, representation)?;

    count.checked_mul(parameter_precision(model)?.bytes())
}

// ================================================================
// Canonical Experiment Schema
// ================================================================

/// Immutable mathematical description of a canonical experiment.
///
/// This type does not own model parameters or numerical inputs.
///
/// Construction does not require the corresponding model family
/// or representation route to be enabled.
///
/// # Examples
///
/// ```
/// use aivora_inference::schema::{
///     ExperimentId,
///     ExperimentSchema,
///     NumericPrecision,
/// };
///
/// let schema = ExperimentSchema::new(ExperimentId::E10);
///
/// assert_eq!(schema.parameter_count(), Some(3649));
/// assert_eq!(schema.parameter_payload_bytes(), Some(14596));
/// assert_eq!(
///     schema.parameter_precision(),
///     Some(NumericPrecision::F32),
/// );
/// assert!(schema.requires_vocabulary());
/// ```
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExperimentSchema {
    experiment: ExperimentId,
}

impl ExperimentSchema {
    /// Constructs metadata for a canonical experiment.
    #[must_use]
    pub const fn new(experiment: ExperimentId) -> Self {
        Self { experiment }
    }

    /// Returns the canonical experiment identity.
    #[must_use]
    pub const fn experiment(&self) -> ExperimentId {
        self.experiment
    }

    /// Returns the required mathematical model family.
    #[must_use]
    pub fn model_family(&self) -> ModelFamily {
        self.experiment.model_family()
    }

    /// Returns the required representation identity.
    #[must_use]
    pub fn representation(&self) -> RepresentationKind {
        self.experiment.representation()
    }

    /// Returns the required handcrafted input dimension.
    ///
    /// Sequence-based experiments return `None`.
    #[must_use]
    pub fn feature_count(&self) -> Option<usize> {
        self.representation().feature_count()
    }

    /// Returns the model input encoding.
    #[must_use]
    pub fn input_encoding(&self) -> Option<InputEncoding> {
        input_encoding(self.model_family())
    }

    /// Returns the model parameter precision.
    #[must_use]
    pub fn parameter_precision(&self) -> Option<NumericPrecision> {
        parameter_precision(self.model_family())
    }

    /// Returns the native score precision.
    #[must_use]
    pub fn score_precision(&self) -> Option<NumericPrecision> {
        score_precision(self.model_family())
    }

    /// Returns the canonical numerical parity tolerance.
    #[must_use]
    pub fn parity_tolerance(&self) -> Option<f64> {
        parity_tolerance(self.model_family())
    }

    /// Returns whether the experiment requires a frozen vocabulary.
    #[must_use]
    pub fn requires_vocabulary(&self) -> bool {
        requires_vocabulary(self.model_family())
    }

    /// Returns whether the model has variable-dimensional parameters.
    #[must_use]
    pub fn has_variable_parameters(&self) -> bool {
        has_variable_parameters(self.model_family())
    }

    /// Returns whether the mathematical model family is enabled.
    #[must_use]
    pub fn is_model_enabled(&self) -> bool {
        is_model_enabled(self.model_family())
    }

    /// Returns whether the required representation is enabled.
    #[must_use]
    pub fn is_representation_enabled(&self) -> bool {
        self.representation().is_enabled()
    }

    /// Returns whether the complete experiment is enabled.
    #[must_use]
    pub fn is_enabled(&self) -> bool {
        is_experiment_enabled(self.experiment)
    }

    /// Returns the complete fixed numerical parameter count.
    #[must_use]
    pub fn parameter_count(&self) -> Option<usize> {
        fixed_parameter_count(self.model_family(), self.representation())
    }

    /// Returns the complete fixed raw parameter payload size.
    #[must_use]
    pub fn parameter_payload_bytes(&self) -> Option<usize> {
        fixed_parameter_payload_bytes(
            self.model_family(),
            self.representation(),
        )
    }

    /// Returns the semantic parameter groups for this experiment.
    #[must_use]
    pub fn parameter_groups(&self) -> &'static [ParameterKind] {
        parameter_groups(self.model_family())
    }

    /// Returns the specification of an individual fixed parameter.
    #[must_use]
    pub fn parameter(&self, parameter: ParameterKind) -> Option<ParameterSpec> {
        experiment_parameter_spec(self.experiment, parameter)
    }

    /// Iterates over the experiment's fixed parameter specifications.
    pub fn parameters(&self) -> impl DoubleEndedIterator<Item = ParameterSpec> {
        fixed_parameter_specs(self.experiment)
    }

    /// Validates a supplied mathematical model identity.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::ModelFamilyMismatch`] when the
    /// family differs from the canonical experiment.
    pub fn validate_model(&self, model: ModelFamily) -> InferenceResult<()> {
        validate_experiment_model(self.experiment, model)
    }

    /// Validates a supplied representation identity.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::RepresentationMismatch`] when
    /// the representation differs from the canonical experiment.
    pub fn validate_representation(
        &self,
        representation: RepresentationKind,
    ) -> InferenceResult<()> {
        validate_experiment_representation(self.experiment, representation)
    }

    /// Validates availability of the complete experiment.
    ///
    /// # Errors
    ///
    /// Returns the first configuration or availability failure.
    pub fn validate_enabled(&self) -> InferenceResult<()> {
        validate_experiment_enabled(self.experiment)
    }
}

impl From<ExperimentId> for ExperimentSchema {
    fn from(experiment: ExperimentId) -> Self {
        Self::new(experiment)
    }
}

impl From<ExperimentSchema> for ExperimentId {
    fn from(schema: ExperimentSchema) -> Self {
        schema.experiment()
    }
}

impl fmt::Display for ExperimentSchema {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: {} / {}",
            self.experiment(),
            self.representation(),
            self.model_family(),
        )
    }
}

/// Iterates over all canonical experiment schemas.
///
/// This operation is independent of Cargo feature availability.
pub fn experiment_schemas()
-> impl ExactSizeIterator<Item = ExperimentSchema> + DoubleEndedIterator {
    ExperimentId::ALL.into_iter().map(ExperimentSchema::new)
}

/// Iterates over the schemas of enabled experiments.
pub fn enabled_experiment_schemas()
-> impl DoubleEndedIterator<Item = ExperimentSchema> {
    enabled_experiments().map(ExperimentSchema::new)
}

// ================================================================
// Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    const REPRESENTATIONS: [RepresentationKind; 4] = [
        RepresentationKind::Lexical,
        RepresentationKind::Structural,
        RepresentationKind::Hybrid,
        RepresentationKind::SequencePair,
    ];

    const HANDCRAFTED: [RepresentationKind; 3] = [
        RepresentationKind::Lexical,
        RepresentationKind::Structural,
        RepresentationKind::Hybrid,
    ];

    const MODELS: [ModelFamily; 4] = [
        ModelFamily::LogisticRegression,
        ModelFamily::GradientBoosting,
        ModelFamily::MultilayerPerceptron,
        ModelFamily::SiameseCnn,
    ];

    const PARAMETER_COUNTS: [Option<usize>; 10] = [
        Some(12),
        None,
        Some(337),
        Some(12),
        None,
        Some(337),
        Some(23),
        None,
        Some(513),
        Some(3649),
    ];

    const PARAMETER_BYTES: [Option<usize>; 10] = [
        Some(96),
        None,
        Some(1348),
        Some(96),
        None,
        Some(1348),
        Some(184),
        None,
        Some(2052),
        Some(14596),
    ];

    // ============================================================
    // Schema Identity and Representation Contracts
    // ============================================================

    #[test]
    fn inference_schema_identity_is_canonical() {
        assert_eq!(INFERENCE_SCHEMA_ID, "aivora-inference-2026-11-30",);

        assert_eq!(INFERENCE_SCHEMA_VERSION, 1);
    }

    #[test]
    fn representation_schema_identity_is_reused() {
        assert_eq!(
            REPRESENTATION_SCHEMA_ID,
            aivora_representation::REPRESENTATION_SCHEMA_ID,
        );

        assert_eq!(
            REPRESENTATION_SCHEMA_VERSION,
            aivora_representation::REPRESENTATION_SCHEMA_VERSION,
        );
    }

    #[test]
    fn canonical_experiment_count_is_ten() {
        assert_eq!(experiment_schemas().count(), 10);
    }

    #[test]
    fn canonical_model_family_count_is_four() {
        assert_eq!(ModelFamily::ALL.len(), 4);
    }

    #[test]
    fn all_experiment_schemas_preserve_order() {
        for (schema, experiment) in experiment_schemas().zip(ExperimentId::ALL)
        {
            assert_eq!(schema.experiment(), experiment);
        }
    }

    #[test]
    fn all_experiment_schemas_preserve_model_identity() {
        for experiment in ExperimentId::ALL {
            let schema = ExperimentSchema::new(experiment);

            assert_eq!(schema.model_family(), experiment.model_family(),);
        }
    }

    #[test]
    fn all_experiment_schemas_preserve_representation_identity() {
        for experiment in ExperimentId::ALL {
            let schema = ExperimentSchema::new(experiment);

            assert_eq!(schema.representation(), experiment.representation(),);
        }
    }

    #[test]
    fn experiment_schema_conversion_is_lossless() {
        for experiment in ExperimentId::ALL {
            let schema = ExperimentSchema::from(experiment);
            let recovered = ExperimentId::from(schema);

            assert_eq!(recovered, experiment);
        }
    }

    #[test]
    fn experiment_schema_supports_reverse_iteration() {
        let actual: Vec<_> = experiment_schemas()
            .rev()
            .map(|schema| schema.experiment())
            .collect();

        let expected: Vec<_> = ExperimentId::ALL.into_iter().rev().collect();

        assert_eq!(actual, expected);
    }

    #[test]
    fn experiment_schema_preserves_native_identity_size() {
        assert_eq!(size_of::<ExperimentSchema>(), size_of::<ExperimentId>(),);
    }

    #[test]
    fn metadata_types_support_thread_safe_copy_semantics() {
        fn assert_type<T: Copy + Send + Sync>() {}

        assert_type::<NumericPrecision>();
        assert_type::<InputEncoding>();
        assert_type::<TensorLayout>();
        assert_type::<TensorShape>();
        assert_type::<ParameterSpec>();
        assert_type::<ExperimentSchema>();
    }

    // ============================================================
    // Independent Numerical Precision Fixtures
    // ============================================================

    #[test]
    fn precision_sizes_match_ieee754() {
        assert_eq!(NumericPrecision::F32.bytes(), 4);
        assert_eq!(NumericPrecision::F64.bytes(), 8);

        assert_eq!(NumericPrecision::F32.bits(), 32);
        assert_eq!(NumericPrecision::F64.bits(), 64);
    }

    #[test]
    fn precision_names_round_trip() {
        for precision in NumericPrecision::ALL {
            assert_eq!(
                NumericPrecision::from_name(precision.name()),
                Some(precision),
            );

            assert_eq!(precision.to_string(), precision.name(),);
        }
    }

    #[test]
    fn precision_lookup_rejects_noncanonical_names() {
        for name in
            ["", "F32", "F64", "float32", "float64", " f32", "f64 ", "u8"]
        {
            assert_eq!(NumericPrecision::from_name(name), None,);
        }
    }

    #[test]
    fn precision_predicates_are_exclusive() {
        for precision in NumericPrecision::ALL {
            assert_ne!(precision.is_single(), precision.is_double(),);
        }
    }

    #[test]
    fn empty_numerical_payload_has_zero_bytes() {
        for precision in NumericPrecision::ALL {
            assert_eq!(precision.payload_bytes(0).unwrap(), 0);
        }
    }

    #[test]
    fn numerical_payload_sizes_are_exact() {
        for precision in NumericPrecision::ALL {
            for count in 0..=4096 {
                assert_eq!(
                    precision.payload_bytes(count).unwrap(),
                    count * precision.bytes(),
                );
            }
        }
    }

    #[test]
    fn numerical_payload_overflow_is_rejected() {
        for precision in NumericPrecision::ALL {
            assert!(matches!(
                precision.payload_bytes(usize::MAX),
                Err(InferenceError::SizeOverflow {
                    resource: ResourceKind::ParameterBytes,
                })
            ));
        }
    }

    #[test]
    fn maximum_representable_payload_is_accepted() {
        for precision in NumericPrecision::ALL {
            let count = usize::MAX / precision.bytes();

            assert_eq!(
                precision.payload_bytes(count).unwrap(),
                count * precision.bytes(),
            );

            assert!(precision.payload_bytes(count + 1).is_err());
        }
    }

    // ============================================================
    // Model Numerical Contracts
    // ============================================================

    #[test]
    fn model_parameter_precisions_match_reference_architecture() {
        let expected = [
            NumericPrecision::F64,
            NumericPrecision::F64,
            NumericPrecision::F32,
            NumericPrecision::F32,
        ];

        for (model, precision) in MODELS.into_iter().zip(expected) {
            assert_eq!(parameter_precision(model), Some(precision),);
        }
    }

    #[test]
    fn model_input_encodings_match_reference_architecture() {
        let expected = [
            InputEncoding::FeaturesF64,
            InputEncoding::FeaturesF32,
            InputEncoding::FeaturesF32,
            InputEncoding::TokenIdsU8,
        ];

        for (model, encoding) in MODELS.into_iter().zip(expected) {
            assert_eq!(input_encoding(model), Some(encoding),);
        }
    }

    #[test]
    fn score_precision_matches_reference_architecture() {
        for model in MODELS {
            assert_eq!(score_precision(model), parameter_precision(model),);
        }
    }

    #[test]
    fn model_parity_tolerances_match_independent_fixture() {
        let expected = [1e-8, 1e-8, 1e-5, 1e-5];

        for (model, tolerance) in MODELS.into_iter().zip(expected) {
            assert_eq!(parity_tolerance(model), Some(tolerance),);
        }
    }

    #[test]
    fn input_encoding_names_are_unique() {
        let names: HashSet<_> = InputEncoding::ALL
            .into_iter()
            .map(InputEncoding::name)
            .collect();

        assert_eq!(names.len(), InputEncoding::ALL.len());
    }

    #[test]
    fn input_encoding_display_matches_name() {
        for encoding in InputEncoding::ALL {
            assert_eq!(encoding.to_string(), encoding.name(),);
        }
    }

    #[test]
    fn input_encoding_sizes_are_exact() {
        assert_eq!(InputEncoding::FeaturesF64.element_bytes(), 8,);

        assert_eq!(InputEncoding::FeaturesF32.element_bytes(), 4,);

        assert_eq!(InputEncoding::TokenIdsU8.element_bytes(), 1,);
    }

    #[test]
    fn token_identifiers_have_no_floating_point_precision() {
        assert_eq!(InputEncoding::TokenIdsU8.precision(), None,);
    }

    #[test]
    fn handcrafted_encodings_have_floating_point_precision() {
        assert_eq!(
            InputEncoding::FeaturesF64.precision(),
            Some(NumericPrecision::F64),
        );

        assert_eq!(
            InputEncoding::FeaturesF32.precision(),
            Some(NumericPrecision::F32),
        );
    }

    #[test]
    fn input_encoding_categories_are_exclusive() {
        for encoding in InputEncoding::ALL {
            assert_ne!(encoding.is_handcrafted(), encoding.is_sequence(),);
        }
    }

    #[test]
    fn only_single_precision_features_require_conversion() {
        for encoding in InputEncoding::ALL {
            assert_eq!(
                encoding.requires_feature_conversion(),
                encoding == InputEncoding::FeaturesF32,
            );
        }
    }

    #[test]
    fn only_cnn_requires_vocabulary_identity() {
        for model in MODELS {
            assert_eq!(
                requires_vocabulary(model),
                model == ModelFamily::SiameseCnn,
            );
        }
    }

    #[test]
    fn only_boosting_has_variable_parameter_dimensions() {
        for model in MODELS {
            assert_eq!(
                has_variable_parameters(model),
                model == ModelFamily::GradientBoosting,
            );
        }
    }

    // ============================================================
    // Tensor Layout Fixtures
    // ============================================================

    #[test]
    fn tensor_layout_ranks_are_canonical() {
        let expected = [0, 1, 2, 2, 3];

        for (layout, rank) in TensorLayout::ALL.into_iter().zip(expected) {
            assert_eq!(layout.rank(), rank);
        }
    }

    #[test]
    fn tensor_layout_names_are_unique() {
        let names: HashSet<_> = TensorLayout::ALL
            .into_iter()
            .map(TensorLayout::name)
            .collect();

        assert_eq!(names.len(), TensorLayout::ALL.len());
    }

    #[test]
    fn tensor_layout_display_matches_name() {
        for layout in TensorLayout::ALL {
            assert_eq!(layout.to_string(), layout.name());
        }
    }

    #[test]
    fn scalar_contains_exactly_one_element() {
        let shape = TensorShape::scalar();

        assert!(shape.is_scalar());
        assert_eq!(shape.rank(), 0);
        assert_eq!(shape.element_count(), 1);
        assert!(shape.dimensions().is_empty());
    }

    #[test]
    fn scalar_has_no_addressable_dimension() {
        let shape = TensorShape::scalar();

        assert_eq!(shape.dimension(0), None);
        assert_eq!(shape.dimension(usize::MAX), None);
    }

    #[test]
    fn scalar_offset_is_zero() {
        let shape = TensorShape::scalar();

        assert_eq!(shape.offset(&[]), Some(0));
        assert_eq!(shape.offset(&[0]), None);
        assert_eq!(shape.coordinates(0), Some([0, 0, 0]));
        assert_eq!(shape.coordinates(1), None);
    }

    #[test]
    fn scalar_payload_depends_on_precision() {
        let shape = TensorShape::scalar();

        assert_eq!(shape.payload_bytes(NumericPrecision::F32).unwrap(), 4,);

        assert_eq!(shape.payload_bytes(NumericPrecision::F64).unwrap(), 8,);
    }

    #[test]
    fn vector_preserves_dimension() {
        for length in 1..=256 {
            let shape = TensorShape::vector(length).unwrap();

            assert_eq!(shape.rank(), 1);
            assert_eq!(shape.dimensions(), &[length]);
            assert_eq!(shape.element_count(), length);
        }
    }

    #[test]
    fn vector_rejects_zero_dimension() {
        assert_eq!(TensorShape::vector(0), None);
    }

    #[test]
    fn vector_supports_maximum_element_count() {
        let shape = TensorShape::vector(usize::MAX).unwrap();

        assert_eq!(shape.element_count(), usize::MAX);
        assert_eq!(shape.offset(&[usize::MAX - 1]), Some(usize::MAX - 1),);

        assert_eq!(shape.offset(&[usize::MAX]), None);
    }

    #[test]
    fn matrix_preserves_dimension_order() {
        let shape = TensorShape::matrix(16, 11).unwrap();

        assert_eq!(shape.dimensions(), &[16, 11]);
        assert_eq!(shape.element_count(), 176);
        assert_eq!(shape.dimension(0), Some(16));
        assert_eq!(shape.dimension(1), Some(11));
        assert_eq!(shape.dimension(2), None);
    }

    #[test]
    fn matrix_rejects_zero_dimensions() {
        assert_eq!(TensorShape::matrix(0, 11), None);
        assert_eq!(TensorShape::matrix(16, 0), None);
        assert_eq!(TensorShape::matrix(0, 0), None);
    }

    #[test]
    fn matrix_rejects_element_count_overflow() {
        assert_eq!(TensorShape::matrix(usize::MAX, 2), None,);

        assert_eq!(TensorShape::matrix(2, usize::MAX), None,);
    }

    #[test]
    fn matrix_supports_maximum_valid_element_count() {
        let shape = TensorShape::matrix(usize::MAX, 1).unwrap();

        assert_eq!(shape.element_count(), usize::MAX);

        assert_eq!(shape.offset(&[usize::MAX - 1, 0]), Some(usize::MAX - 1),);
    }

    #[test]
    fn rank_three_preserves_dimension_order() {
        let shape = TensorShape::rank_three(32, 16, 3).unwrap();

        assert_eq!(shape.dimensions(), &[32, 16, 3]);
        assert_eq!(shape.element_count(), 1536);
    }

    #[test]
    fn rank_three_rejects_every_zero_dimension() {
        assert_eq!(TensorShape::rank_three(0, 16, 3), None,);

        assert_eq!(TensorShape::rank_three(32, 0, 3), None,);

        assert_eq!(TensorShape::rank_three(32, 16, 0), None,);
    }

    #[test]
    fn rank_three_rejects_partial_product_overflow() {
        assert_eq!(TensorShape::rank_three(usize::MAX, 2, 1), None,);
    }

    #[test]
    fn rank_three_rejects_final_product_overflow() {
        assert_eq!(TensorShape::rank_three(usize::MAX, 1, 2), None,);
    }

    #[test]
    fn dimension_slice_construction_matches_direct_construction() {
        let fixtures: &[&[usize]] = &[&[], &[11], &[16, 22], &[32, 16, 3]];

        for dimensions in fixtures {
            let shape = TensorShape::from_dimensions(dimensions).unwrap();

            assert_eq!(shape.dimensions(), *dimensions,);

            assert_eq!(
                shape.element_count(),
                dimensions.iter().product::<usize>(),
            );
        }
    }

    #[test]
    fn unsupported_tensor_ranks_are_rejected() {
        for rank in 4..=16 {
            let dimensions = vec![1; rank];

            assert_eq!(TensorShape::from_dimensions(&dimensions), None,);
        }
    }

    #[test]
    fn tensor_shape_predicates_are_exclusive() {
        let shapes = [
            TensorShape::scalar(),
            TensorShape::vector(11).unwrap(),
            TensorShape::matrix(16, 11).unwrap(),
            TensorShape::rank_three(32, 16, 3).unwrap(),
        ];

        for shape in shapes {
            let predicates = [
                shape.is_scalar(),
                shape.is_vector(),
                shape.is_matrix(),
                shape.is_rank_three(),
            ];

            assert_eq!(
                predicates.into_iter().filter(|value| *value).count(),
                1,
            );
        }
    }

    #[test]
    fn layout_compatibility_requires_correct_rank() {
        let shapes = [
            TensorShape::scalar(),
            TensorShape::vector(11).unwrap(),
            TensorShape::matrix(16, 11).unwrap(),
            TensorShape::rank_three(32, 16, 3).unwrap(),
        ];

        for shape in shapes {
            for layout in TensorLayout::ALL {
                assert_eq!(
                    shape.supports_layout(layout),
                    shape.rank() == layout.rank(),
                );
            }
        }
    }

    #[test]
    fn tensor_shape_display_is_canonical() {
        assert_eq!(TensorShape::scalar().to_string(), "scalar",);

        assert_eq!(TensorShape::vector(11).unwrap().to_string(), "[11]",);

        assert_eq!(
            TensorShape::matrix(16, 11).unwrap().to_string(),
            "[16, 11]",
        );

        assert_eq!(
            TensorShape::rank_three(32, 16, 3).unwrap().to_string(),
            "[32, 16, 3]",
        );
    }

    // ============================================================
    // Row-Major Tensor Addressing
    // ============================================================

    #[test]
    fn vector_offsets_match_indices() {
        let shape = TensorShape::vector(128).unwrap();

        for index in 0..128 {
            assert_eq!(shape.offset(&[index]), Some(index),);
        }
    }

    #[test]
    fn matrix_offsets_match_independent_formula() {
        let shape = TensorShape::matrix(16, 22).unwrap();

        for row in 0..16 {
            for column in 0..22 {
                assert_eq!(
                    shape.offset(&[row, column]),
                    Some(row * 22 + column),
                );
            }
        }
    }

    #[test]
    fn convolution_offsets_match_independent_formula() {
        let shape = TensorShape::rank_three(32, 16, 3).unwrap();

        for filter in 0..32 {
            for channel in 0..16 {
                for kernel in 0..3 {
                    let expected = filter * 16 * 3 + channel * 3 + kernel;

                    assert_eq!(
                        shape.offset(&[filter, channel, kernel,]),
                        Some(expected),
                    );
                }
            }
        }
    }

    #[test]
    fn embedding_offsets_match_independent_formula() {
        let shape = TensorShape::matrix(128, 16).unwrap();

        for token in 0..128 {
            for channel in 0..16 {
                assert_eq!(
                    shape.offset(&[token, channel]),
                    Some(token * 16 + channel),
                );
            }
        }
    }

    #[test]
    fn matrix_offset_and_coordinates_round_trip() {
        let shape = TensorShape::matrix(16, 22).unwrap();

        for offset in 0..shape.element_count() {
            let coordinates = shape.coordinates(offset).unwrap();

            assert_eq!(shape.offset(&coordinates[..2]), Some(offset),);

            assert_eq!(coordinates[2], 0);
        }
    }

    #[test]
    fn convolution_offset_and_coordinates_round_trip() {
        let shape = TensorShape::rank_three(32, 16, 3).unwrap();

        for offset in 0..shape.element_count() {
            let coordinates = shape.coordinates(offset).unwrap();

            assert_eq!(shape.offset(&coordinates), Some(offset),);
        }
    }

    #[test]
    fn matrix_coordinate_reconstruction_matches_reference() {
        let shape = TensorShape::matrix(16, 22).unwrap();

        for offset in 0..shape.element_count() {
            assert_eq!(
                shape.coordinates(offset),
                Some([offset / 22, offset % 22, 0,]),
            );
        }
    }

    #[test]
    fn convolution_coordinates_match_independent_reference() {
        let shape = TensorShape::rank_three(32, 16, 3).unwrap();

        for offset in 0..shape.element_count() {
            assert_eq!(
                shape.coordinates(offset),
                Some([offset / 48, (offset % 48) / 3, offset % 3,]),
            );
        }
    }

    #[test]
    fn incorrect_coordinate_rank_is_rejected() {
        let shape = TensorShape::matrix(16, 22).unwrap();

        assert_eq!(shape.offset(&[]), None);
        assert_eq!(shape.offset(&[0]), None);
        assert_eq!(shape.offset(&[0, 0, 0]), None);
    }

    #[test]
    fn out_of_range_matrix_coordinates_are_rejected() {
        let shape = TensorShape::matrix(16, 22).unwrap();

        assert_eq!(shape.offset(&[16, 0]), None);
        assert_eq!(shape.offset(&[0, 22]), None);
        assert_eq!(shape.offset(&[usize::MAX, 0]), None);
        assert_eq!(shape.offset(&[0, usize::MAX]), None);
    }

    #[test]
    fn out_of_range_convolution_coordinates_are_rejected() {
        let shape = TensorShape::rank_three(32, 16, 3).unwrap();

        assert_eq!(shape.offset(&[32, 0, 0]), None);
        assert_eq!(shape.offset(&[0, 16, 0]), None);
        assert_eq!(shape.offset(&[0, 0, 3]), None);
    }

    #[test]
    fn out_of_range_flat_offsets_are_rejected() {
        let shape = TensorShape::matrix(16, 22).unwrap();

        assert_eq!(shape.coordinates(shape.element_count()), None,);

        assert_eq!(shape.coordinates(usize::MAX), None);
    }

    #[test]
    fn last_tensor_coordinate_matches_last_element() {
        let shape = TensorShape::rank_three(32, 16, 3).unwrap();

        assert_eq!(shape.offset(&[31, 15, 2]), Some(shape.element_count() - 1),);
    }

    #[test]
    fn maximum_shape_payload_overflow_is_detected() {
        let shape = TensorShape::vector(usize::MAX).unwrap();

        assert!(shape.payload_bytes(NumericPrecision::F32).is_err());

        assert!(shape.payload_bytes(NumericPrecision::F64).is_err());
    }

    // ============================================================
    // Model Availability
    // ============================================================

    #[test]
    fn model_availability_matches_cargo_features() {
        let expected = [
            cfg!(feature = "logistic"),
            cfg!(feature = "boosting"),
            cfg!(feature = "mlp"),
            cfg!(feature = "cnn"),
        ];

        for (model, expected) in MODELS.into_iter().zip(expected) {
            assert_eq!(is_model_enabled(model), expected,);
        }
    }

    #[test]
    fn model_cargo_feature_names_are_canonical() {
        let expected = ["logistic", "boosting", "mlp", "cnn"];

        for (model, expected) in MODELS.into_iter().zip(expected) {
            assert_eq!(model_cargo_feature(model), Some(expected),);
        }
    }

    #[test]
    fn artifact_availability_matches_cargo_feature() {
        assert_eq!(is_artifact_enabled(), cfg!(feature = "artifact"),);
    }

    #[test]
    fn enabled_model_iterator_matches_direct_filtering() {
        let expected: Vec<_> = MODELS
            .into_iter()
            .filter(|model| is_model_enabled(*model))
            .collect();

        assert_eq!(enabled_model_families().collect::<Vec<_>>(), expected,);
    }

    #[test]
    fn enabled_model_count_matches_iterator() {
        assert_eq!(
            enabled_model_family_count(),
            enabled_model_families().count(),
        );
    }

    #[test]
    fn enabled_experiments_require_both_configuration_dimensions() {
        for experiment in ExperimentId::ALL {
            let expected = is_model_enabled(experiment.model_family())
                && experiment.representation().is_enabled();

            assert_eq!(is_experiment_enabled(experiment), expected,);
        }
    }

    #[test]
    fn enabled_experiment_iterator_matches_direct_filtering() {
        let expected: Vec<_> = ExperimentId::ALL
            .into_iter()
            .filter(|experiment| is_experiment_enabled(*experiment))
            .collect();

        assert_eq!(enabled_experiments().collect::<Vec<_>>(), expected,);
    }

    #[test]
    fn enabled_experiment_count_matches_iterator() {
        assert_eq!(enabled_experiment_count(), enabled_experiments().count(),);
    }

    #[test]
    fn enabled_schema_iterator_matches_experiment_iterator() {
        let actual: Vec<_> = enabled_experiment_schemas()
            .map(|schema| schema.experiment())
            .collect();

        let expected: Vec<_> = enabled_experiments().collect();

        assert_eq!(actual, expected);
    }

    #[test]
    fn all_features_enable_every_experiment() {
        if cfg!(feature = "all") {
            assert_eq!(enabled_model_family_count(), 4);
            assert_eq!(enabled_experiment_count(), 10);
            assert!(is_artifact_enabled());
        }
    }

    #[test]
    fn disabled_model_families_produce_typed_errors() {
        for model in MODELS {
            let result = validate_model_enabled(model);

            if is_model_enabled(model) {
                assert!(result.is_ok());
            } else {
                assert!(matches!(
                    result,
                    Err(InferenceError::DisabledModel {
                        model: actual,
                    }) if actual == model
                ));
            }
        }
    }

    #[test]
    fn disabled_representation_routes_produce_typed_errors() {
        for representation in REPRESENTATIONS {
            let result = validate_representation_enabled(representation);

            if representation.is_enabled() {
                assert!(result.is_ok());
            } else {
                assert!(matches!(
                    result,
                    Err(
                        InferenceError::DisabledRepresentation {
                            representation: actual,
                        }
                    ) if actual == representation
                ));
            }
        }
    }

    // ============================================================
    // Architectural Compatibility
    // ============================================================

    #[test]
    fn all_sixteen_model_configurations_are_classified() {
        let mut compatible = 0;

        for model in MODELS {
            for representation in REPRESENTATIONS {
                let expected = if model == ModelFamily::SiameseCnn {
                    representation == RepresentationKind::SequencePair
                } else {
                    representation != RepresentationKind::SequencePair
                };

                let result =
                    validate_model_representation(model, representation);

                assert_eq!(result.is_ok(), expected);

                if result.is_ok() {
                    compatible += 1;
                }
            }
        }

        assert_eq!(compatible, 10);
    }

    #[test]
    fn every_experiment_has_a_compatible_architecture() {
        for experiment in ExperimentId::ALL {
            assert!(
                validate_model_representation(
                    experiment.model_family(),
                    experiment.representation(),
                )
                .is_ok()
            );
        }
    }

    #[test]
    fn all_experiment_model_family_pairs_are_validated() {
        for experiment in ExperimentId::ALL {
            for model in MODELS {
                let result = validate_experiment_model(experiment, model);

                assert_eq!(result.is_ok(), model == experiment.model_family(),);
            }
        }
    }

    #[test]
    fn all_experiment_representation_pairs_are_validated() {
        for experiment in ExperimentId::ALL {
            for representation in REPRESENTATIONS {
                let result = validate_experiment_representation(
                    experiment,
                    representation,
                );

                assert_eq!(
                    result.is_ok(),
                    representation == experiment.representation(),
                );
            }
        }
    }

    #[test]
    fn model_mismatch_precedes_representation_mismatch() {
        let result = validate_configuration(
            ExperimentId::E01,
            ModelFamily::GradientBoosting,
            RepresentationKind::Structural,
        );

        assert!(matches!(
            result,
            Err(InferenceError::ModelFamilyMismatch { .. })
        ));
    }

    #[test]
    fn representation_mismatch_precedes_availability_checks() {
        let result = validate_configuration(
            ExperimentId::E01,
            ModelFamily::LogisticRegression,
            RepresentationKind::Structural,
        );

        assert!(matches!(
            result,
            Err(InferenceError::RepresentationMismatch { .. })
        ));
    }

    #[test]
    fn equal_feature_dimensions_do_not_establish_compatibility() {
        let lexical = RepresentationKind::Lexical;
        let structural = RepresentationKind::Structural;

        assert_eq!(lexical.feature_count(), structural.feature_count(),);

        assert!(
            validate_experiment_representation(ExperimentId::E01, structural,)
                .is_err()
        );
    }

    #[test]
    fn complete_configuration_validation_matches_availability() {
        for experiment in ExperimentId::ALL {
            let result = validate_configuration(
                experiment,
                experiment.model_family(),
                experiment.representation(),
            );

            assert_eq!(result.is_ok(), is_experiment_enabled(experiment),);
        }
    }

    #[test]
    fn disabled_model_precedes_disabled_representation() {
        for experiment in ExperimentId::ALL {
            let model = experiment.model_family();

            if !is_model_enabled(model) {
                assert!(matches!(
                    validate_experiment_enabled(experiment),
                    Err(InferenceError::DisabledModel { .. })
                ));
            }
        }
    }

    // ============================================================
    // Parameter Group Contracts
    // ============================================================

    #[test]
    fn every_parameter_group_matches_its_model_family() {
        for model in MODELS {
            for parameter in parameter_groups(model) {
                assert_eq!(parameter.model_family(), model);
            }
        }
    }

    #[test]
    fn all_seventeen_parameter_groups_are_unique() {
        let mut groups = HashSet::new();

        for model in MODELS {
            for parameter in parameter_groups(model) {
                assert!(groups.insert(*parameter));
            }
        }

        assert_eq!(groups.len(), 17);
    }

    #[test]
    fn logistic_parameter_order_matches_reference() {
        assert_eq!(
            parameter_groups(ModelFamily::LogisticRegression),
            &[ParameterKind::LogisticWeights, ParameterKind::LogisticBias,],
        );
    }

    #[test]
    fn mlp_parameter_order_matches_reference() {
        assert_eq!(
            parameter_groups(ModelFamily::MultilayerPerceptron),
            &[
                ParameterKind::MlpFirstWeights,
                ParameterKind::MlpFirstBias,
                ParameterKind::MlpSecondWeights,
                ParameterKind::MlpSecondBias,
                ParameterKind::MlpOutputWeights,
                ParameterKind::MlpOutputBias,
            ],
        );
    }

    #[test]
    fn cnn_parameter_order_matches_reference() {
        assert_eq!(
            parameter_groups(ModelFamily::SiameseCnn),
            &[
                ParameterKind::CnnEmbedding,
                ParameterKind::CnnConvolutionWeights,
                ParameterKind::CnnConvolutionBias,
                ParameterKind::CnnHeadWeights,
                ParameterKind::CnnHeadBias,
            ],
        );
    }

    // ============================================================
    // Logistic Regression Specifications
    // ============================================================

    #[test]
    fn logistic_weight_dimensions_match_representations() {
        for representation in HANDCRAFTED {
            let spec =
                parameter_spec(representation, ParameterKind::LogisticWeights)
                    .unwrap();

            assert_eq!(
                spec.shape().dimensions(),
                &[representation.feature_count().unwrap()],
            );

            assert_eq!(spec.precision(), NumericPrecision::F64,);

            assert_eq!(spec.layout(), TensorLayout::Vector);
        }
    }

    #[test]
    fn logistic_bias_is_a_scalar() {
        for representation in HANDCRAFTED {
            let spec =
                parameter_spec(representation, ParameterKind::LogisticBias)
                    .unwrap();

            assert!(spec.shape().is_scalar());
            assert_eq!(spec.element_count(), 1);
            assert_eq!(spec.payload_bytes().unwrap(), 8);
        }
    }

    #[test]
    fn logistic_parameters_reject_sequence_representation() {
        for parameter in LOGISTIC_PARAMETER_GROUPS {
            assert_eq!(
                parameter_spec(RepresentationKind::SequencePair, parameter,),
                None,
            );
        }
    }

    // ============================================================
    // Gradient Boosting Specifications
    // ============================================================

    #[test]
    fn boosting_initial_score_is_a_double_precision_scalar() {
        for representation in HANDCRAFTED {
            let spec = parameter_spec(
                representation,
                ParameterKind::BoostingInitialScore,
            )
            .unwrap();

            assert!(spec.shape().is_scalar());

            assert_eq!(spec.precision(), NumericPrecision::F64,);
        }
    }

    #[test]
    fn boosting_learning_rate_is_a_scalar() {
        for representation in HANDCRAFTED {
            let spec = parameter_spec(
                representation,
                ParameterKind::BoostingLearningRate,
            )
            .unwrap();

            assert_eq!(spec.element_count(), 1);
            assert!(spec.shape().is_scalar());
        }
    }

    #[test]
    fn boosting_tree_dimensions_are_not_fabricated() {
        for representation in HANDCRAFTED {
            for parameter in
                [ParameterKind::TreeThresholds, ParameterKind::TreeLeafValues]
            {
                assert_eq!(parameter_spec(representation, parameter,), None,);
            }
        }
    }

    #[test]
    fn boosting_complete_parameter_count_remains_variable() {
        for representation in HANDCRAFTED {
            assert_eq!(
                fixed_parameter_count(
                    ModelFamily::GradientBoosting,
                    representation,
                ),
                None,
            );

            assert_eq!(
                fixed_parameter_payload_bytes(
                    ModelFamily::GradientBoosting,
                    representation,
                ),
                None,
            );
        }
    }

    // ============================================================
    // MLP Specifications
    // ============================================================

    #[test]
    fn mlp_first_layer_matches_canonical_dimensions() {
        for representation in HANDCRAFTED {
            let spec =
                parameter_spec(representation, ParameterKind::MlpFirstWeights)
                    .unwrap();

            let dimension = representation.feature_count().unwrap();

            assert_eq!(spec.shape().dimensions(), &[16, dimension],);

            assert_eq!(spec.element_count(), 16 * dimension,);

            assert_eq!(spec.layout(), TensorLayout::OutputInput,);
        }
    }

    #[test]
    fn mlp_first_bias_contains_sixteen_elements() {
        let spec = parameter_spec(
            RepresentationKind::Lexical,
            ParameterKind::MlpFirstBias,
        )
        .unwrap();

        assert_eq!(spec.shape().dimensions(), &[16]);
    }

    #[test]
    fn mlp_second_layer_contains_128_weights() {
        let spec = parameter_spec(
            RepresentationKind::Structural,
            ParameterKind::MlpSecondWeights,
        )
        .unwrap();

        assert_eq!(spec.shape().dimensions(), &[8, 16]);
        assert_eq!(spec.element_count(), 128);
    }

    #[test]
    fn mlp_second_bias_contains_eight_elements() {
        let spec = parameter_spec(
            RepresentationKind::Hybrid,
            ParameterKind::MlpSecondBias,
        )
        .unwrap();

        assert_eq!(spec.shape().dimensions(), &[8]);
    }

    #[test]
    fn mlp_output_layer_contains_eight_weights() {
        let spec = parameter_spec(
            RepresentationKind::Lexical,
            ParameterKind::MlpOutputWeights,
        )
        .unwrap();

        assert_eq!(spec.shape().dimensions(), &[1, 8]);
        assert_eq!(spec.element_count(), 8);
    }

    #[test]
    fn mlp_output_bias_has_one_element() {
        let spec = parameter_spec(
            RepresentationKind::Lexical,
            ParameterKind::MlpOutputBias,
        )
        .unwrap();

        assert_eq!(spec.shape().dimensions(), &[1]);
        assert_eq!(spec.element_count(), 1);
    }

    #[test]
    fn every_mlp_parameter_uses_single_precision() {
        for representation in HANDCRAFTED {
            for parameter in MLP_PARAMETER_GROUPS {
                let spec = parameter_spec(representation, parameter).unwrap();

                assert_eq!(spec.precision(), NumericPrecision::F32,);
            }
        }
    }

    #[test]
    fn mlp_parameter_groups_reject_sequence_inputs() {
        for parameter in MLP_PARAMETER_GROUPS {
            assert!(
                parameter_spec(RepresentationKind::SequencePair, parameter,)
                    .is_none()
            );
        }
    }

    // ============================================================
    // CNN Specifications
    // ============================================================

    #[test]
    fn cnn_embedding_matches_canonical_shape() {
        let spec = parameter_spec(
            RepresentationKind::SequencePair,
            ParameterKind::CnnEmbedding,
        )
        .unwrap();

        assert_eq!(spec.shape().dimensions(), &[128, 16]);
        assert_eq!(spec.element_count(), 2048);
        assert_eq!(spec.payload_bytes().unwrap(), 8192);

        assert_eq!(spec.layout(), TensorLayout::TokenChannel,);
    }

    #[test]
    fn cnn_convolution_weights_match_canonical_shape() {
        let spec = parameter_spec(
            RepresentationKind::SequencePair,
            ParameterKind::CnnConvolutionWeights,
        )
        .unwrap();

        assert_eq!(spec.shape().dimensions(), &[32, 16, 3],);

        assert_eq!(spec.element_count(), 1536);
        assert_eq!(spec.payload_bytes().unwrap(), 6144);

        assert_eq!(spec.layout(), TensorLayout::OutputChannelKernel,);
    }

    #[test]
    fn cnn_convolution_bias_matches_filter_count() {
        let spec = parameter_spec(
            RepresentationKind::SequencePair,
            ParameterKind::CnnConvolutionBias,
        )
        .unwrap();

        assert_eq!(spec.shape().dimensions(), &[32]);
        assert_eq!(spec.element_count(), 32);
    }

    #[test]
    fn cnn_head_weights_match_pooled_dimension() {
        let spec = parameter_spec(
            RepresentationKind::SequencePair,
            ParameterKind::CnnHeadWeights,
        )
        .unwrap();

        assert_eq!(spec.shape().dimensions(), &[1, 32]);
        assert_eq!(spec.element_count(), 32);
    }

    #[test]
    fn cnn_head_bias_contains_one_element() {
        let spec = parameter_spec(
            RepresentationKind::SequencePair,
            ParameterKind::CnnHeadBias,
        )
        .unwrap();

        assert_eq!(spec.shape().dimensions(), &[1]);
        assert_eq!(spec.element_count(), 1);
    }

    #[test]
    fn every_cnn_parameter_uses_single_precision() {
        for parameter in CNN_PARAMETER_GROUPS {
            let spec =
                parameter_spec(RepresentationKind::SequencePair, parameter)
                    .unwrap();

            assert_eq!(spec.precision(), NumericPrecision::F32,);
        }
    }

    #[test]
    fn cnn_parameters_reject_all_handcrafted_representations() {
        for representation in HANDCRAFTED {
            for parameter in CNN_PARAMETER_GROUPS {
                assert!(parameter_spec(representation, parameter,).is_none());
            }
        }
    }

    #[test]
    fn cnn_shared_parameters_are_counted_only_once() {
        let schema = ExperimentSchema::new(ExperimentId::E10);

        let count = schema
            .parameters()
            .map(|spec| spec.element_count())
            .sum::<usize>();

        assert_eq!(count, 3649);
        assert_eq!(schema.parameter_count(), Some(count));
    }

    // ============================================================
    // Experimental Parameter Counts
    // ============================================================

    #[test]
    fn all_experiment_parameter_counts_match_independent_fixture() {
        for (schema, expected) in experiment_schemas().zip(PARAMETER_COUNTS) {
            assert_eq!(schema.parameter_count(), expected,);
        }
    }

    #[test]
    fn all_experiment_payload_sizes_match_independent_fixture() {
        for (schema, expected) in experiment_schemas().zip(PARAMETER_BYTES) {
            assert_eq!(schema.parameter_payload_bytes(), expected,);
        }
    }

    #[test]
    fn fixed_parameter_counts_match_upstream_schema() {
        for schema in experiment_schemas() {
            assert_eq!(
                schema.parameter_count(),
                aivora_representation::fixed_parameter_count(
                    schema.experiment()
                ),
            );
        }
    }

    #[test]
    fn fixed_payload_sizes_match_upstream_schema() {
        for schema in experiment_schemas() {
            assert_eq!(
                schema.parameter_payload_bytes(),
                aivora_representation::fixed_parameter_payload_bytes(
                    schema.experiment()
                ),
            );
        }
    }

    #[test]
    fn fixed_tensor_payloads_sum_to_complete_model_payload() {
        for schema in experiment_schemas() {
            if let Some(expected) = schema.parameter_payload_bytes() {
                let actual = schema
                    .parameters()
                    .map(|spec| spec.payload_bytes().unwrap())
                    .sum::<usize>();

                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn incompatible_configurations_have_no_parameter_count() {
        for model in MODELS {
            for representation in REPRESENTATIONS {
                if !representation.supports_model(model) {
                    assert_eq!(
                        fixed_parameter_count(model, representation,),
                        None,
                    );

                    assert_eq!(
                        fixed_parameter_payload_bytes(model, representation,),
                        None,
                    );
                }
            }
        }
    }

    #[test]
    fn experimental_parameter_queries_reject_other_families() {
        for experiment in ExperimentId::ALL {
            for model in MODELS {
                if model != experiment.model_family() {
                    for parameter in parameter_groups(model) {
                        assert_eq!(
                            experiment_parameter_spec(experiment, *parameter,),
                            None,
                        );
                    }
                }
            }
        }
    }

    // ============================================================
    // Parameter Validation
    // ============================================================

    #[test]
    fn every_fixed_parameter_accepts_its_canonical_count() {
        for schema in experiment_schemas() {
            for spec in schema.parameters() {
                assert!(spec.validate_count(spec.element_count(),).is_ok());
            }
        }
    }

    #[test]
    fn every_fixed_parameter_rejects_short_counts() {
        for schema in experiment_schemas() {
            for spec in schema.parameters() {
                let expected = spec.element_count();
                let actual = expected - 1;

                assert!(matches!(
                    spec.validate_count(actual),
                    Err(InferenceError::InvalidParameterCount {
                        parameter,
                        expected: required,
                        actual: supplied,
                    }) if parameter == spec.kind()
                        && required == expected
                        && supplied == actual
                ));
            }
        }
    }

    #[test]
    fn every_fixed_parameter_rejects_long_counts() {
        for schema in experiment_schemas() {
            for spec in schema.parameters() {
                assert!(
                    spec.validate_count(spec.element_count() + 1,).is_err()
                );
            }
        }
    }

    #[test]
    fn every_fixed_parameter_rejects_maximum_unsigned_count() {
        for schema in experiment_schemas() {
            for spec in schema.parameters() {
                assert!(spec.validate_count(usize::MAX).is_err());
            }
        }
    }

    #[test]
    fn every_fixed_parameter_accepts_canonical_dimensions() {
        for schema in experiment_schemas() {
            for spec in schema.parameters() {
                assert!(
                    spec.validate_dimensions(spec.shape().dimensions(),)
                        .is_ok()
                );
            }
        }
    }

    #[test]
    fn every_fixed_tensor_axis_rejects_incorrect_dimensions() {
        for schema in experiment_schemas() {
            for spec in schema.parameters() {
                let shape = spec.shape();

                for axis in 0..shape.rank() {
                    let mut dimensions = shape.dimensions().to_vec();

                    dimensions[axis] += 1;

                    assert!(matches!(
                        spec.validate_dimensions(&dimensions),
                        Err(
                            InferenceError::InvalidTensorDimension {
                                parameter,
                                axis: actual_axis,
                                expected,
                                actual,
                            }
                        ) if parameter == spec.kind()
                            && actual_axis == axis
                            && expected == shape.dimensions()[axis]
                            && actual == dimensions[axis]
                    ));
                }
            }
        }
    }

    #[test]
    fn fixed_tensor_rejects_missing_axes() {
        for schema in experiment_schemas() {
            for spec in schema.parameters() {
                let shape = spec.shape();

                if shape.rank() > 0 {
                    let dimensions = &shape.dimensions()[..shape.rank() - 1];

                    assert!(spec.validate_dimensions(dimensions).is_err());
                }
            }
        }
    }

    #[test]
    fn fixed_tensor_rejects_unexpected_axes() {
        for schema in experiment_schemas() {
            for spec in schema.parameters() {
                let mut dimensions = spec.shape().dimensions().to_vec();

                dimensions.push(1);

                assert!(spec.validate_dimensions(&dimensions).is_err());
            }
        }
    }

    #[test]
    fn unexpected_zero_axis_cannot_match_missing_axis() {
        let spec = parameter_spec(
            RepresentationKind::Lexical,
            ParameterKind::LogisticBias,
        )
        .unwrap();

        assert!(matches!(
            spec.validate_dimensions(&[0]),
            Err(InferenceError::InvalidTensorDimension {
                axis: 0,
                expected: 0,
                actual: 0,
                ..
            })
        ));
    }

    #[test]
    fn tensor_dimensions_preserve_axis_order() {
        let spec = parameter_spec(
            RepresentationKind::Lexical,
            ParameterKind::MlpFirstWeights,
        )
        .unwrap();

        assert!(spec.validate_dimensions(&[11, 16]).is_err());
    }

    #[test]
    fn dimension_validation_reports_first_invalid_axis() {
        let spec = parameter_spec(
            RepresentationKind::SequencePair,
            ParameterKind::CnnConvolutionWeights,
        )
        .unwrap();

        assert!(matches!(
            spec.validate_dimensions(&[31, 15, 2]),
            Err(InferenceError::InvalidTensorDimension {
                axis: 0,
                expected: 32,
                actual: 31,
                ..
            })
        ));
    }

    // ============================================================
    // Prediction Domain Metadata
    // ============================================================

    #[test]
    fn prediction_domain_matches_binary_classification() {
        const {
            assert!(SCORE_MIN == 0.0);
            assert!(SCORE_MAX == 1.0);
            assert!(THRESHOLD_MIN == 0.0);
            assert!(THRESHOLD_MAX == 1.0);
            assert!(REFERENCE_THRESHOLD == 0.5);
        }
    }

    // ============================================================
    // Experiment Schema Integration
    // ============================================================

    #[test]
    fn schema_feature_counts_match_independent_fixture() {
        let expected = [
            Some(11),
            Some(11),
            Some(11),
            Some(11),
            Some(11),
            Some(11),
            Some(22),
            Some(22),
            Some(22),
            None,
        ];

        for (schema, expected) in experiment_schemas().zip(expected) {
            assert_eq!(schema.feature_count(), expected);
        }
    }

    #[test]
    fn schema_input_encoding_matches_model_contract() {
        for schema in experiment_schemas() {
            assert_eq!(
                schema.input_encoding(),
                input_encoding(schema.model_family()),
            );
        }
    }

    #[test]
    fn schema_score_precision_matches_model_contract() {
        for schema in experiment_schemas() {
            assert_eq!(
                schema.score_precision(),
                score_precision(schema.model_family()),
            );
        }
    }

    #[test]
    fn schema_parity_tolerance_matches_model_contract() {
        for schema in experiment_schemas() {
            assert_eq!(
                schema.parity_tolerance(),
                parity_tolerance(schema.model_family()),
            );
        }
    }

    #[test]
    fn schema_vocabulary_requirement_matches_experiment() {
        for schema in experiment_schemas() {
            assert_eq!(
                schema.requires_vocabulary(),
                schema.experiment() == ExperimentId::E10,
            );
        }
    }

    #[test]
    fn schema_variable_parameter_status_matches_model() {
        for schema in experiment_schemas() {
            assert_eq!(
                schema.has_variable_parameters(),
                schema.model_family() == ModelFamily::GradientBoosting,
            );
        }
    }

    #[test]
    fn schema_availability_matches_configuration() {
        for schema in experiment_schemas() {
            assert_eq!(
                schema.is_enabled(),
                schema.is_model_enabled() && schema.is_representation_enabled(),
            );
        }
    }

    #[test]
    fn schema_validation_matches_configuration() {
        for schema in experiment_schemas() {
            assert_eq!(schema.validate_enabled().is_ok(), schema.is_enabled(),);
        }
    }

    #[test]
    fn schema_parameter_lookup_matches_iterator() {
        for schema in experiment_schemas() {
            for spec in schema.parameters() {
                assert_eq!(schema.parameter(spec.kind()), Some(spec),);
            }
        }
    }

    #[test]
    fn schema_model_validation_preserves_identity() {
        for schema in experiment_schemas() {
            assert!(schema.validate_model(schema.model_family()).is_ok());
        }
    }

    #[test]
    fn schema_representation_validation_preserves_identity() {
        for schema in experiment_schemas() {
            assert!(
                schema
                    .validate_representation(schema.representation(),)
                    .is_ok()
            );
        }
    }

    #[test]
    fn schema_display_preserves_experiment_identity() {
        for schema in experiment_schemas() {
            let display = schema.to_string();

            assert!(display.contains(&schema.experiment().to_string(),));

            assert!(display.contains(&schema.model_family().to_string(),));

            assert!(display.contains(&schema.representation().to_string(),));
        }
    }

    #[test]
    fn parameter_specification_is_independent_of_enabled_features() {
        for schema in experiment_schemas() {
            let expected = match schema.model_family() {
                ModelFamily::LogisticRegression => 2,
                ModelFamily::GradientBoosting => 2,
                ModelFamily::MultilayerPerceptron => 6,
                ModelFamily::SiameseCnn => 5,
                #[allow(unreachable_patterns)]
                _ => unreachable!("unknown canonical model family"),
            };

            assert_eq!(schema.parameters().count(), expected,);
        }
    }

    #[test]
    fn independent_threads_produce_identical_schema_metadata() {
        fn fixture() -> Vec<(ExperimentId, Option<usize>)> {
            experiment_schemas()
                .map(|schema| (schema.experiment(), schema.parameter_count()))
                .collect()
        }

        let expected = fixture();

        let handles: Vec<_> =
            (0..8).map(|_| std::thread::spawn(fixture)).collect();

        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected);
        }
    }
}
