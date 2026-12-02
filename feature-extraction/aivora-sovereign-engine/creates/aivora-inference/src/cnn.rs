//! Native single-precision Siamese convolutional inference.
//!
//! This module implements experiment E10 of the Aivora Sovereign
//! Engine using canonical encoded token sequences.
//!
//! # Architecture
//!
//! ```text
//! Input A                     Input B
//!    |                           |
//!    +---- Shared embedding -----+
//!    |                           |
//!    +---- Shared Conv1D --------+
//!    |                           |
//!    +---- ReLU -----------------+
//!    |                           |
//!    +---- Masked max pooling ---+
//!    |                           |
//!    +---- Absolute difference --+
//!                 |
//!            Dense head
//!                 |
//!              Sigmoid
//! ```
//!
//! Both encoder branches share all numerical parameters.
//!
//! # Canonical Dimensions
//!
//! - Vocabulary capacity: 128 token identifiers.
//! - Encoded sequence length: 1024 tokens.
//! - Embedding dimension: 16 channels.
//! - Convolution filters: 32.
//! - Convolution kernel width: 3.
//! - Convolution stride: 1.
//! - Convolution padding: none.
//! - Pooled representation dimension: 32.
//! - Classification output dimension: 1.
//!
//! # Tensor Ordering
//!
//! Embeddings use token-major ordering:
//!
//! ```text
//! embedding[token][channel]
//! ```
//!
//! Convolution weights follow the PyTorch Conv1D convention:
//!
//! ```text
//! weights[filter][channel][kernel_position]
//! ```
//!
//! The classification head contains one weight per pooled channel.
//!
//! Convolution implements cross-correlation, not kernel reversal.
//!
//! # Numerical Contract
//!
//! All neural parameters and intermediate computations use f32.
//!
//! Products and sums are evaluated in ascending channel and kernel
//! order. Bias addition follows weighted-sum accumulation.
//!
//! Explicit fused multiply-add operations are not used.
//!
//! Non-finite intermediate results are rejected.
//!
//! The sigmoid score is widened exactly to f64 before application
//! of the validated double-precision classification threshold.
//!
//! # Masking Contract
//!
//! Padding-containing windows and windows crossing a truncation
//! seam are excluded through the canonical sequence representation.
//!
//! Unknown tokens remain valid numerical input tokens.
//!
//! Sequences with no valid convolution windows produce an exact
//! zero pooled representation, irrespective of convolution biases.
//!
//! # Vocabulary Integrity
//!
//! Every model is bound to the canonical digest of the vocabulary
//! used during training.
//!
//! Inputs encoded with another vocabulary are rejected before
//! neural computation.
//!
//! The expected digest must originate from trusted model metadata.
//!
//! # Runtime Characteristics
//!
//! Model parameters use fixed-dimensional arrays.
//!
//! The implementation streams convolution results directly into
//! the pooled representation. Full embedding and convolution
//! tensors are never materialized.
//!
//! Ordinary inference requires no heap allocation, external neural
//! runtime, mutable global state or unsafe code.
//!
//! # Architectural Boundary
//!
//! Vocabulary fitting, token extraction, sequence construction,
//! training, threshold selection and binary artifact persistence
//! are maintained outside this module.

use std::fmt;

use aivora_representation::sequence::{EncodedPair, EncodedSequence};

use aivora_representation::vocabulary::VocabularyDigest;

use crate::activation::{relu_f32, sigmoid_f32};

use crate::error::{
    ComputationStage, InferenceError, InferenceResult, ParameterKind,
};

use crate::parameters::{
    FixedParametersF32, validate_computation_f32,
    validate_finite_parameters_f32, validate_parameter_count,
};

use crate::prediction::{
    BinaryClass, DecisionThreshold, Prediction, PredictionScore,
};

use crate::schema::{
    CNN_CONV_BIAS_COUNT, CNN_CONV_WEIGHT_COUNT, CNN_EMBEDDING_DIM,
    CNN_EMBEDDING_PARAMETER_COUNT, CNN_FILTER_COUNT, CNN_HEAD_WEIGHT_COUNT,
    CNN_KERNEL_WIDTH, CNN_OUTPUT_DIM, CNN_PARAMETER_COUNT,
    CNN_PARAMETER_PAYLOAD_BYTES, CNN_PARITY_TOLERANCE, CNN_POOLED_DIM,
    CNN_WINDOW_COUNT, ExperimentId, ExperimentSchema, F64_BYTES, ModelFamily,
    PAD_TOKEN_ID, RepresentationKind, VOCABULARY_SIZE,
};

// ================================================================
// Canonical Architecture
// ================================================================

/// Canonical experimental identity of the Siamese CNN.
pub const CNN_EXPERIMENT: ExperimentId = ExperimentId::E10;

/// Number of encoder branches sharing the same parameters.
pub const CNN_ENCODER_BRANCH_COUNT: usize = 2;

/// Number of weight multiplications per convolution window.
///
/// Includes all output filters and embedding channels.
pub const CNN_WINDOW_MULTIPLICATION_COUNT: usize =
    CNN_FILTER_COUNT * CNN_EMBEDDING_DIM * CNN_KERNEL_WIDTH;

/// Maximum convolution multiplications per encoded sequence.
///
/// This assumes that every convolution window is valid.
pub const CNN_MAX_SEQUENCE_MULTIPLICATION_COUNT: usize =
    CNN_WINDOW_COUNT * CNN_WINDOW_MULTIPLICATION_COUNT;

/// Maximum weight multiplications for a complete pair inference.
///
/// Includes both convolutional branches and the classification
/// head. Excludes activation and numerical validation operations.
pub const CNN_MAX_PAIR_MULTIPLICATION_COUNT: usize = CNN_ENCODER_BRANCH_COUNT
    * CNN_MAX_SEQUENCE_MULTIPLICATION_COUNT
    + CNN_HEAD_WEIGHT_COUNT;

/// Raw floating-point parameter payload including the threshold.
///
/// Excludes vocabulary identity, artifact headers and metadata.
pub const CNN_NUMERICAL_PAYLOAD_BYTES: usize =
    CNN_PARAMETER_PAYLOAD_BYTES + F64_BYTES;

// ================================================================
// Canonical Tensor Types
// ================================================================

/// Token-major embedding parameter matrix.
pub type EmbeddingMatrix = [[f32; CNN_EMBEDDING_DIM]; VOCABULARY_SIZE];

/// Single convolutional filter.
///
/// Dimensions are embedding channel and kernel position.
pub type ConvolutionFilter = [[f32; CNN_KERNEL_WIDTH]; CNN_EMBEDDING_DIM];

/// Complete output-major convolution weight tensor.
pub type ConvolutionWeights = [ConvolutionFilter; CNN_FILTER_COUNT];

/// Convolution bias vector.
pub type ConvolutionBiases = [f32; CNN_CONV_BIAS_COUNT];

/// Classification head weight vector.
pub type CnnHeadWeights = [f32; CNN_HEAD_WEIGHT_COUNT];

/// Shared encoder output after masked global max pooling.
pub type PooledFeatures = [f32; CNN_POOLED_DIM];

/// Absolute difference between two pooled encoder outputs.
pub type DifferenceFeatures = [f32; CNN_POOLED_DIM];

// ================================================================
// Owned Numerical Parameter Descriptor
// ================================================================

/// Owned unvalidated numerical tensors for CNN construction.
///
/// Tensor dimensions are established statically.
///
/// Numerical validation and padding-row validation occur when
/// constructing [`CnnParameters`].
#[derive(Clone, PartialEq)]
pub struct CnnParameterArrays {
    /// Token-major embedding matrix.
    pub embedding: EmbeddingMatrix,

    /// Output-channel-major convolution weight tensor.
    pub convolution_weights: ConvolutionWeights,

    /// Convolution bias vector.
    pub convolution_biases: ConvolutionBiases,

    /// Flattened classification head weights.
    pub head_weights: CnnHeadWeights,

    /// Classification head bias.
    pub head_bias: f32,
}

impl CnnParameterArrays {
    /// Constructs zero-valued numerical tensors.
    ///
    /// Intended for analytical fixtures rather than trained
    /// model initialization.
    #[must_use]
    pub const fn zeros() -> Self {
        Self {
            embedding: [[0.0; CNN_EMBEDDING_DIM]; VOCABULARY_SIZE],

            convolution_weights: [[[0.0; CNN_KERNEL_WIDTH]; CNN_EMBEDDING_DIM];
                CNN_FILTER_COUNT],

            convolution_biases: [0.0; CNN_CONV_BIAS_COUNT],
            head_weights: [0.0; CNN_HEAD_WEIGHT_COUNT],
            head_bias: 0.0,
        }
    }
}

impl fmt::Debug for CnnParameterArrays {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CnnParameterArrays")
            .field(
                "embedding_dimensions",
                &[VOCABULARY_SIZE, CNN_EMBEDDING_DIM],
            )
            .field(
                "convolution_dimensions",
                &[CNN_FILTER_COUNT, CNN_EMBEDDING_DIM, CNN_KERNEL_WIDTH],
            )
            .field("parameter_count", &CNN_PARAMETER_COUNT)
            .finish_non_exhaustive()
    }
}

// ================================================================
// Borrowed Numerical Parameter Descriptor
// ================================================================

/// Borrowed flattened tensors for CNN parameter construction.
///
/// Embeddings use token-major ordering. Convolution weights use
/// filter, channel and kernel ordering.
///
/// The classification head corresponds to a tensor of shape
/// `[1, CNN_POOLED_DIM]`.
///
/// This descriptor does not independently validate numerical
/// values or dimensions.
#[derive(Clone, Copy)]
pub struct CnnParameterSlices<'a> {
    /// Flattened token-major embedding weights.
    pub embedding: &'a [f32],

    /// Flattened filter-channel-kernel convolution weights.
    pub convolution_weights: &'a [f32],

    /// Convolution bias values.
    pub convolution_biases: &'a [f32],

    /// Flattened classification head weights.
    pub head_weights: &'a [f32],

    /// Classification head bias tensor with one element.
    pub head_bias: &'a [f32],
}

impl fmt::Debug for CnnParameterSlices<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CnnParameterSlices")
            .field("embedding", &self.embedding.len())
            .field("convolution_weights", &self.convolution_weights.len())
            .field("convolution_biases", &self.convolution_biases.len())
            .field("head_weights", &self.head_weights.len())
            .field("head_bias", &self.head_bias.len())
            .finish()
    }
}

// ================================================================
// Parameter Validation
// ================================================================

fn validate_padding_embedding(
    embedding: &EmbeddingMatrix,
) -> InferenceResult<()> {
    for (channel, &value) in
        embedding[usize::from(PAD_TOKEN_ID)].iter().enumerate()
    {
        if value != 0.0 {
            return Err(InferenceError::InvalidPaddingEmbedding { channel });
        }
    }

    Ok(())
}

fn validate_parameter_slices(
    slices: CnnParameterSlices<'_>,
) -> InferenceResult<()> {
    let groups = [
        (
            ParameterKind::CnnEmbedding,
            CNN_EMBEDDING_PARAMETER_COUNT,
            slices.embedding,
        ),
        (
            ParameterKind::CnnConvolutionWeights,
            CNN_CONV_WEIGHT_COUNT,
            slices.convolution_weights,
        ),
        (
            ParameterKind::CnnConvolutionBias,
            CNN_CONV_BIAS_COUNT,
            slices.convolution_biases,
        ),
        (
            ParameterKind::CnnHeadWeights,
            CNN_HEAD_WEIGHT_COUNT,
            slices.head_weights,
        ),
        (ParameterKind::CnnHeadBias, CNN_OUTPUT_DIM, slices.head_bias),
    ];

    for (parameter, expected, values) in groups {
        validate_parameter_count(parameter, expected, values.len())?;
    }

    Ok(())
}

// ================================================================
// Validated CNN Parameters
// ================================================================

/// Immutable validated parameters of the canonical Siamese CNN.
///
/// Both encoder branches use this single parameter collection.
///
/// All numerical storage is fixed-dimensional and contains no
/// independently allocated tensors.
///
/// The padding embedding row must contain only numerical zeros.
///
/// Debug formatting excludes numerical parameter contents.
#[derive(Clone, PartialEq)]
pub struct CnnParameters {
    embedding: EmbeddingMatrix,
    convolution_weights: ConvolutionWeights,
    convolution_biases: FixedParametersF32<CNN_CONV_BIAS_COUNT>,
    head_weights: FixedParametersF32<CNN_HEAD_WEIGHT_COUNT>,
    head_bias: FixedParametersF32<CNN_OUTPUT_DIM>,
}

impl CnnParameters {
    /// Constructs validated parameters from owned numerical tensors.
    ///
    /// Parameter groups are validated in canonical forward order.
    ///
    /// # Errors
    ///
    /// Returns the first non-finite parameter or invalid padding
    /// embedding error.
    pub fn try_new(arrays: CnnParameterArrays) -> InferenceResult<Self> {
        validate_finite_parameters_f32(
            ParameterKind::CnnEmbedding,
            arrays.embedding.as_flattened(),
        )?;

        validate_padding_embedding(&arrays.embedding)?;

        validate_finite_parameters_f32(
            ParameterKind::CnnConvolutionWeights,
            arrays.convolution_weights.as_flattened().as_flattened(),
        )?;

        let convolution_biases = FixedParametersF32::try_new(
            ParameterKind::CnnConvolutionBias,
            arrays.convolution_biases,
        )?;

        let head_weights = FixedParametersF32::try_new(
            ParameterKind::CnnHeadWeights,
            arrays.head_weights,
        )?;

        let head_bias = FixedParametersF32::try_new(
            ParameterKind::CnnHeadBias,
            [arrays.head_bias],
        )?;

        Ok(Self {
            embedding: arrays.embedding,
            convolution_weights: arrays.convolution_weights,
            convolution_biases,
            head_weights,
            head_bias,
        })
    }

    /// Constructs parameters from flattened borrowed tensors.
    ///
    /// Cardinality validation precedes copying. The resulting
    /// parameter collection owns all numerical values.
    ///
    /// # Errors
    ///
    /// Returns a parameter-count, non-finite parameter or padding
    /// embedding error.
    pub fn try_from_slices(
        slices: CnnParameterSlices<'_>,
    ) -> InferenceResult<Self> {
        validate_parameter_slices(slices)?;

        let mut arrays = CnnParameterArrays::zeros();

        arrays
            .embedding
            .as_flattened_mut()
            .copy_from_slice(slices.embedding);

        arrays
            .convolution_weights
            .as_flattened_mut()
            .as_flattened_mut()
            .copy_from_slice(slices.convolution_weights);

        arrays
            .convolution_biases
            .copy_from_slice(slices.convolution_biases);

        arrays.head_weights.copy_from_slice(slices.head_weights);

        arrays.head_bias = slices.head_bias[0];

        Self::try_new(arrays)
    }

    /// Constructs zero-valued parameters for analytical fixtures.
    #[must_use]
    pub const fn zeros() -> Self {
        Self {
            embedding: [[0.0; CNN_EMBEDDING_DIM]; VOCABULARY_SIZE],

            convolution_weights: [[[0.0; CNN_KERNEL_WIDTH]; CNN_EMBEDDING_DIM];
                CNN_FILTER_COUNT],

            convolution_biases: FixedParametersF32::zeros(),
            head_weights: FixedParametersF32::zeros(),
            head_bias: FixedParametersF32::zeros(),
        }
    }

    /// Borrows the complete embedding matrix.
    #[must_use]
    pub const fn embedding(&self) -> &EmbeddingMatrix {
        &self.embedding
    }

    /// Returns an embedding row for a valid vocabulary slot.
    ///
    /// This operation addresses numerical embedding slots rather
    /// than determining whether a token is assigned in a vocabulary.
    #[must_use]
    pub fn embedding_row(
        &self,
        token: u8,
    ) -> Option<&[f32; CNN_EMBEDDING_DIM]> {
        self.embedding.get(usize::from(token))
    }

    /// Borrows the complete convolution weight tensor.
    #[must_use]
    pub const fn convolution_weights(&self) -> &ConvolutionWeights {
        &self.convolution_weights
    }

    /// Returns the weights of an individual convolution filter.
    #[must_use]
    pub fn convolution_filter(
        &self,
        filter: usize,
    ) -> Option<&ConvolutionFilter> {
        self.convolution_weights.get(filter)
    }

    /// Borrows the validated convolution biases.
    #[must_use]
    pub const fn convolution_biases(
        &self,
    ) -> &FixedParametersF32<CNN_CONV_BIAS_COUNT> {
        &self.convolution_biases
    }

    /// Borrows the validated classification weights.
    #[must_use]
    pub const fn head_weights(
        &self,
    ) -> &FixedParametersF32<CNN_HEAD_WEIGHT_COUNT> {
        &self.head_weights
    }

    /// Returns the validated classification bias.
    #[must_use]
    pub fn head_bias(&self) -> f32 {
        self.head_bias.as_slice()[0]
    }

    /// Returns the complete numerical parameter count.
    #[must_use]
    pub const fn parameter_count(&self) -> usize {
        CNN_PARAMETER_COUNT
    }

    /// Returns the raw floating-point parameter payload size.
    #[must_use]
    pub const fn parameter_payload_bytes(&self) -> usize {
        CNN_PARAMETER_PAYLOAD_BYTES
    }

    /// Borrows all five flattened numerical parameter tensors.
    ///
    /// No numerical copying or allocation is performed.
    #[must_use]
    pub fn as_slices(&self) -> CnnParameterSlices<'_> {
        CnnParameterSlices {
            embedding: self.embedding.as_flattened(),

            convolution_weights: self
                .convolution_weights
                .as_flattened()
                .as_flattened(),

            convolution_biases: self.convolution_biases.as_slice(),

            head_weights: self.head_weights.as_slice(),

            head_bias: self.head_bias.as_slice(),
        }
    }

    /// Consumes the parameters and returns owned numerical tensors.
    #[must_use]
    pub fn into_arrays(self) -> CnnParameterArrays {
        CnnParameterArrays {
            embedding: self.embedding,

            convolution_weights: self.convolution_weights,

            convolution_biases: self.convolution_biases.into_array(),

            head_weights: self.head_weights.into_array(),

            head_bias: self.head_bias.into_array()[0],
        }
    }
}

impl fmt::Debug for CnnParameters {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CnnParameters")
            .field("parameter_count", &self.parameter_count())
            .field("parameter_payload_bytes", &self.parameter_payload_bytes())
            .finish_non_exhaustive()
    }
}

// ================================================================
// Shared Convolutional Encoder
// ================================================================

fn convolution_activation(
    parameters: &CnnParameters,
    filter: usize,
    tokens: &[u8; CNN_KERNEL_WIDTH],
) -> InferenceResult<f32> {
    let weights = &parameters.convolution_weights[filter];

    // The canonical encoded sequence establishes valid token
    // identifiers. No independent token decoder is needed.
    let embeddings =
        tokens.map(|token| &parameters.embedding[usize::from(token)]);

    let mut sum = 0.0_f32;

    // PyTorch layout: weight[output][channel][kernel].
    // Accumulate over channel, then kernel position.

    for (channel, channel_weights) in weights.iter().enumerate() {
        for (&weight, embedding) in
            channel_weights.iter().zip(embeddings.iter())
        {
            let product = validate_computation_f32(
                ComputationStage::CnnConvolution,
                Some(filter),
                weight * embedding[channel],
            )?;

            sum = validate_computation_f32(
                ComputationStage::CnnConvolution,
                Some(filter),
                sum + product,
            )?;
        }
    }

    let biased = validate_computation_f32(
        ComputationStage::CnnConvolution,
        Some(filter),
        sum + parameters.convolution_biases.as_slice()[filter],
    )?;

    relu_f32(biased)
}

fn encode_validated(
    parameters: &CnnParameters,
    sequence: &EncodedSequence,
) -> InferenceResult<PooledFeatures> {
    let mut pooled = [0.0_f32; CNN_POOLED_DIM];

    // Stream valid windows into the pooled vector.
    //
    // The representation layer excludes padding and truncation
    // seam windows. Invalid windows are never evaluated.

    for (_, tokens) in sequence.valid_windows() {
        for (filter, maximum) in pooled.iter_mut().enumerate() {
            let activation =
                convolution_activation(parameters, filter, tokens)?;

            *maximum = maximum.max(activation);
        }
    }

    // With no valid windows, the initial zero vector is returned.
    //
    // ReLU guarantees that initializing maxima to zero is valid
    // for every nonempty set of valid convolution activations.

    Ok(pooled)
}

// ================================================================
// Siamese Difference and Classification Head
// ================================================================

fn absolute_difference(
    first: &PooledFeatures,
    second: &PooledFeatures,
) -> InferenceResult<DifferenceFeatures> {
    let mut difference = [0.0_f32; CNN_POOLED_DIM];

    for (index, ((&left, &right), target)) in first
        .iter()
        .zip(second.iter())
        .zip(difference.iter_mut())
        .enumerate()
    {
        *target = validate_computation_f32(
            ComputationStage::CnnDifference,
            Some(index),
            (left - right).abs(),
        )?;
    }

    Ok(difference)
}

fn classification_logit(
    parameters: &CnnParameters,
    difference: &DifferenceFeatures,
) -> InferenceResult<f32> {
    let mut sum = 0.0_f32;

    for (&weight, &value) in
        parameters.head_weights.iter().zip(difference.iter())
    {
        let product = validate_computation_f32(
            ComputationStage::CnnClassificationHead,
            Some(0),
            weight * value,
        )?;

        sum = validate_computation_f32(
            ComputationStage::CnnClassificationHead,
            Some(0),
            sum + product,
        )?;
    }

    validate_computation_f32(
        ComputationStage::CnnClassificationHead,
        Some(0),
        sum + parameters.head_bias(),
    )
}

// ================================================================
// Native CNN Forward Output
// ================================================================

/// Validated result of a Siamese CNN forward pass.
///
/// The native single-precision logit is preserved for independent
/// reference numerical verification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CnnOutput {
    logit: f32,
    prediction: Prediction,
}

impl CnnOutput {
    /// Returns the native single-precision logit.
    #[must_use]
    pub const fn logit(self) -> f32 {
        self.logit
    }

    /// Returns the logit widened to double precision.
    #[must_use]
    pub fn logit_f64(self) -> f64 {
        f64::from(self.logit)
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

    /// Returns the original single-precision sigmoid score.
    #[must_use]
    pub fn score_f32(self) -> f32 {
        self.prediction.score_value() as f32
    }

    /// Returns the sigmoid score widened to double precision.
    #[must_use]
    pub const fn score_value(self) -> f64 {
        self.prediction.score_value()
    }

    /// Returns the canonical experimental identity.
    #[must_use]
    pub const fn experiment(self) -> ExperimentId {
        CNN_EXPERIMENT
    }

    /// Returns the applied classification threshold.
    #[must_use]
    pub const fn threshold(self) -> DecisionThreshold {
        self.prediction.threshold()
    }

    /// Returns the predicted binary class.
    #[must_use]
    pub const fn class(self) -> BinaryClass {
        self.prediction.class()
    }

    /// Returns the canonical numerical class identifier.
    #[must_use]
    pub const fn class_id(self) -> u8 {
        self.prediction.class_id()
    }

    /// Returns whether the classification is positive.
    #[must_use]
    pub const fn is_positive(self) -> bool {
        self.prediction.is_positive()
    }

    /// Returns whether the classification is negative.
    #[must_use]
    pub const fn is_negative(self) -> bool {
        self.prediction.is_negative()
    }

    /// Consumes the forward result and returns its components.
    #[must_use]
    pub const fn into_parts(self) -> (f32, Prediction) {
        (self.logit, self.prediction)
    }
}

impl From<CnnOutput> for Prediction {
    fn from(output: CnnOutput) -> Self {
        output.prediction()
    }
}

impl fmt::Display for CnnOutput {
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
// Diagnostic Forward Trace
// ================================================================

/// Diagnostic trace of a complete Siamese CNN forward pass.
///
/// Preserves both pooled representations, their elementwise
/// absolute difference and the final validated prediction.
///
/// Diagnostic vectors contain derived input information. Debug
/// formatting deliberately excludes their numerical contents.
#[derive(Clone, Copy, PartialEq)]
pub struct CnnTrace {
    first: PooledFeatures,
    second: PooledFeatures,
    difference: DifferenceFeatures,
    first_valid_windows: usize,
    second_valid_windows: usize,
    output: CnnOutput,
}

impl CnnTrace {
    /// Borrows the first pooled representation.
    #[must_use]
    pub const fn first_pooled(&self) -> &PooledFeatures {
        &self.first
    }

    /// Borrows the second pooled representation.
    #[must_use]
    pub const fn second_pooled(&self) -> &PooledFeatures {
        &self.second
    }

    /// Borrows the elementwise absolute difference vector.
    #[must_use]
    pub const fn difference(&self) -> &DifferenceFeatures {
        &self.difference
    }

    /// Returns the first branch's valid convolution-window count.
    #[must_use]
    pub const fn first_valid_windows(&self) -> usize {
        self.first_valid_windows
    }

    /// Returns the second branch's valid convolution-window count.
    #[must_use]
    pub const fn second_valid_windows(&self) -> usize {
        self.second_valid_windows
    }

    /// Returns the total number of valid convolution windows.
    #[must_use]
    pub const fn total_valid_windows(&self) -> usize {
        self.first_valid_windows + self.second_valid_windows
    }

    /// Returns the number of convolution weight multiplications.
    ///
    /// Excludes the classification head and numerical validation.
    #[must_use]
    pub const fn convolution_multiplications(&self) -> usize {
        self.total_valid_windows() * CNN_WINDOW_MULTIPLICATION_COUNT
    }

    /// Returns the complete native forward result.
    #[must_use]
    pub const fn output(&self) -> CnnOutput {
        self.output
    }

    /// Returns the native classification logit.
    #[must_use]
    pub const fn logit(&self) -> f32 {
        self.output.logit()
    }

    /// Returns the complete validated prediction.
    #[must_use]
    pub const fn prediction(&self) -> Prediction {
        self.output.prediction()
    }
}

impl fmt::Debug for CnnTrace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CnnTrace")
            .field("pooled_dimension", &CNN_POOLED_DIM)
            .field("first_valid_windows", &self.first_valid_windows)
            .field("second_valid_windows", &self.second_valid_windows)
            .finish_non_exhaustive()
    }
}

// ================================================================
// Native Siamese CNN
// ================================================================

/// Immutable native Siamese convolutional classifier.
///
/// This model implements the canonical E10 architecture.
///
/// Both source-code fragments must have been encoded using the
/// vocabulary identified by the model's expected vocabulary digest.
///
/// The numerical model owns its parameters but does not own or
/// duplicate the source vocabulary.
///
/// Both encoder branches share the same parameter collection.
///
/// # Examples
///
/// ```
/// use aivora_inference::cnn::{
///     CnnParameterArrays,
///     SiameseCnn,
/// };
/// use aivora_representation::sequence::EncodedPair;
/// use aivora_representation::vocabulary::Vocabulary;
///
/// let vocabulary = Vocabulary::empty();
///
/// let model = SiameseCnn::try_new(
///     CnnParameterArrays::zeros(),
///     *vocabulary.digest(),
///     0.5,
/// ).unwrap();
///
/// let pair = EncodedPair::empty(&vocabulary);
/// let output = model.forward(&pair).unwrap();
///
/// assert_eq!(output.logit(), 0.0);
/// assert_eq!(output.score_value(), 0.5);
/// assert_eq!(output.class_id(), 1);
/// ```
#[derive(Clone, PartialEq)]
pub struct SiameseCnn {
    parameters: CnnParameters,
    vocabulary_digest: VocabularyDigest,
    threshold: DecisionThreshold,
}

impl SiameseCnn {
    // ============================================================
    // Construction
    // ============================================================

    /// Constructs a model from validated numerical parameters.
    ///
    /// The expected digest must identify the vocabulary associated
    /// with the fitted parameters.
    #[must_use]
    pub const fn from_parameters(
        parameters: CnnParameters,
        vocabulary_digest: VocabularyDigest,
        threshold: DecisionThreshold,
    ) -> Self {
        Self {
            parameters,
            vocabulary_digest,
            threshold,
        }
    }

    /// Constructs a CNN from owned numerical parameter tensors.
    ///
    /// # Errors
    ///
    /// Returns a parameter, padding embedding or threshold
    /// validation error.
    pub fn try_new(
        arrays: CnnParameterArrays,
        vocabulary_digest: VocabularyDigest,
        threshold: f64,
    ) -> InferenceResult<Self> {
        let parameters = CnnParameters::try_new(arrays)?;

        let threshold = DecisionThreshold::try_new(threshold)?;

        Ok(Self::from_parameters(
            parameters,
            vocabulary_digest,
            threshold,
        ))
    }

    /// Constructs a CNN from flattened numerical tensors.
    ///
    /// # Errors
    ///
    /// Returns a cardinality, numerical parameter or threshold
    /// validation error.
    pub fn try_from_slices(
        slices: CnnParameterSlices<'_>,
        vocabulary_digest: VocabularyDigest,
        threshold: f64,
    ) -> InferenceResult<Self> {
        let parameters = CnnParameters::try_from_slices(slices)?;

        let threshold = DecisionThreshold::try_new(threshold)?;

        Ok(Self::from_parameters(
            parameters,
            vocabulary_digest,
            threshold,
        ))
    }

    // ============================================================
    // Architecture Metadata
    // ============================================================

    /// Returns the canonical experiment identity.
    #[must_use]
    pub const fn experiment(&self) -> ExperimentId {
        CNN_EXPERIMENT
    }

    /// Returns the canonical experiment schema.
    #[must_use]
    pub const fn schema(&self) -> ExperimentSchema {
        ExperimentSchema::new(CNN_EXPERIMENT)
    }

    /// Returns the mathematical model family.
    #[must_use]
    pub const fn model_family(&self) -> ModelFamily {
        ModelFamily::SiameseCnn
    }

    /// Returns the canonical input representation.
    #[must_use]
    pub const fn representation(&self) -> RepresentationKind {
        RepresentationKind::SequencePair
    }

    /// Returns the vocabulary capacity.
    #[must_use]
    pub const fn vocabulary_size(&self) -> usize {
        VOCABULARY_SIZE
    }

    /// Returns the embedding dimension.
    #[must_use]
    pub const fn embedding_dim(&self) -> usize {
        CNN_EMBEDDING_DIM
    }

    /// Returns the number of convolution filters.
    #[must_use]
    pub const fn filter_count(&self) -> usize {
        CNN_FILTER_COUNT
    }

    /// Returns the convolution kernel width.
    #[must_use]
    pub const fn kernel_width(&self) -> usize {
        CNN_KERNEL_WIDTH
    }

    /// Returns the pooled representation dimension.
    #[must_use]
    pub const fn pooled_dim(&self) -> usize {
        CNN_POOLED_DIM
    }

    /// Returns the total number of shared numerical parameters.
    #[must_use]
    pub const fn parameter_count(&self) -> usize {
        CNN_PARAMETER_COUNT
    }

    /// Returns the raw floating-point parameter payload size.
    #[must_use]
    pub const fn parameter_payload_bytes(&self) -> usize {
        CNN_PARAMETER_PAYLOAD_BYTES
    }

    /// Returns the raw numerical payload including the threshold.
    #[must_use]
    pub const fn numerical_payload_bytes(&self) -> usize {
        CNN_NUMERICAL_PAYLOAD_BYTES
    }

    /// Returns the canonical neural numerical parity tolerance.
    #[must_use]
    pub const fn parity_tolerance(&self) -> f64 {
        CNN_PARITY_TOLERANCE
    }

    // ============================================================
    // Model Parameter Access
    // ============================================================

    /// Borrows the shared immutable neural parameters.
    #[must_use]
    pub const fn parameters(&self) -> &CnnParameters {
        &self.parameters
    }

    /// Borrows the expected canonical vocabulary digest.
    #[must_use]
    pub const fn vocabulary_digest(&self) -> &VocabularyDigest {
        &self.vocabulary_digest
    }

    /// Returns the validated classification threshold.
    #[must_use]
    pub const fn threshold(&self) -> DecisionThreshold {
        self.threshold
    }

    /// Returns the numerical classification threshold.
    #[must_use]
    pub const fn threshold_value(&self) -> f64 {
        self.threshold.value()
    }

    /// Consumes the model and returns its validated components.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (CnnParameters, VocabularyDigest, DecisionThreshold) {
        (self.parameters, self.vocabulary_digest, self.threshold)
    }

    // ============================================================
    // Vocabulary Validation
    // ============================================================

    /// Returns whether a vocabulary digest matches the model.
    #[must_use]
    pub fn matches_vocabulary_digest(&self, actual: &VocabularyDigest) -> bool {
        &self.vocabulary_digest == actual
    }

    /// Validates the vocabulary identity associated with an input.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary mismatch error when the supplied
    /// digest differs from the expected canonical digest.
    pub fn validate_vocabulary_digest(
        &self,
        actual: &VocabularyDigest,
    ) -> InferenceResult<()> {
        if !self.matches_vocabulary_digest(actual) {
            return Err(InferenceError::VocabularyMismatch);
        }

        Ok(())
    }

    /// Validates a canonical sequence's vocabulary identity.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary mismatch error.
    pub fn validate_sequence(
        &self,
        sequence: &EncodedSequence,
    ) -> InferenceResult<()> {
        self.validate_vocabulary_digest(sequence.vocabulary_digest())
    }

    /// Validates the vocabulary identities of both pair members.
    ///
    /// Validation completes before either encoder is executed.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary mismatch error.
    pub fn validate_pair(&self, pair: &EncodedPair) -> InferenceResult<()> {
        self.validate_sequence(pair.first())?;
        self.validate_sequence(pair.second())
    }

    // ============================================================
    // Shared Encoder API
    // ============================================================

    /// Executes the shared encoder over one canonical sequence.
    ///
    /// The output contains one pooled activation per filter.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary mismatch or numerical computation
    /// error.
    pub fn encode(
        &self,
        sequence: &EncodedSequence,
    ) -> InferenceResult<PooledFeatures> {
        self.validate_sequence(sequence)?;

        encode_validated(&self.parameters, sequence)
    }

    // ============================================================
    // Internal Pair Execution
    // ============================================================

    fn encode_pair_validated(
        &self,
        pair: &EncodedPair,
    ) -> InferenceResult<(PooledFeatures, PooledFeatures)> {
        let first = encode_validated(&self.parameters, pair.first())?;

        let second = encode_validated(&self.parameters, pair.second())?;

        Ok((first, second))
    }

    fn output_from_logit(&self, logit: f32) -> InferenceResult<CnnOutput> {
        let score = PredictionScore::try_from_f32(sigmoid_f32(logit)?)?;

        let prediction = Prediction::new(CNN_EXPERIMENT, score, self.threshold);

        Ok(CnnOutput { logit, prediction })
    }

    // ============================================================
    // Numerical Inference
    // ============================================================

    /// Computes the native single-precision classification logit.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary mismatch or numerical inference error.
    pub fn logit(&self, pair: &EncodedPair) -> InferenceResult<f32> {
        self.validate_pair(pair)?;

        let (first, second) = self.encode_pair_validated(pair)?;

        let difference = absolute_difference(&first, &second)?;

        classification_logit(&self.parameters, &difference)
    }

    /// Computes the validated sigmoid classification score.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary or numerical inference error.
    pub fn score(
        &self,
        pair: &EncodedPair,
    ) -> InferenceResult<PredictionScore> {
        PredictionScore::try_from_f32(sigmoid_f32(self.logit(pair)?)?)
    }

    /// Executes the complete native Siamese CNN forward pass.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary or numerical computation error.
    pub fn forward(&self, pair: &EncodedPair) -> InferenceResult<CnnOutput> {
        let logit = self.logit(pair)?;

        self.output_from_logit(logit)
    }

    /// Executes a forward pass while preserving pooled vectors.
    ///
    /// The trace shares the same encoder and classification
    /// implementation as ordinary inference.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary or numerical computation error.
    pub fn trace(&self, pair: &EncodedPair) -> InferenceResult<CnnTrace> {
        self.validate_pair(pair)?;

        let (first, second) = self.encode_pair_validated(pair)?;

        let difference = absolute_difference(&first, &second)?;

        let logit = classification_logit(&self.parameters, &difference)?;

        let output = self.output_from_logit(logit)?;

        Ok(CnnTrace {
            first,
            second,
            difference,
            first_valid_windows: pair.first().valid_window_count(),
            second_valid_windows: pair.second().valid_window_count(),
            output,
        })
    }

    /// Produces a complete validated binary prediction.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary or numerical inference error.
    pub fn predict(&self, pair: &EncodedPair) -> InferenceResult<Prediction> {
        Ok(self.forward(pair)?.prediction())
    }

    /// Produces the predicted binary classification.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary or numerical inference error.
    pub fn classify(&self, pair: &EncodedPair) -> InferenceResult<BinaryClass> {
        Ok(self.predict(pair)?.class())
    }

    // ============================================================
    // Canonical Representation Integration
    // ============================================================

    fn sequence_pair<'a>(
        &self,
        input: &'a aivora_representation::ModelInput,
    ) -> InferenceResult<&'a EncodedPair> {
        input
            .as_sequence_pair()
            .ok_or(InferenceError::RepresentationMismatch {
                expected: RepresentationKind::SequencePair,
                actual: input.kind(),
            })
    }

    /// Executes inference over a canonical model input.
    ///
    /// # Errors
    ///
    /// Returns a representation, vocabulary or numerical
    /// inference error.
    pub fn forward_input(
        &self,
        input: &aivora_representation::ModelInput,
    ) -> InferenceResult<CnnOutput> {
        self.forward(self.sequence_pair(input)?)
    }

    /// Produces a prediction over a canonical model input.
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

    /// Produces a diagnostic trace over a canonical model input.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn trace_input(
        &self,
        input: &aivora_representation::ModelInput,
    ) -> InferenceResult<CnnTrace> {
        self.trace(self.sequence_pair(input)?)
    }

    // ============================================================
    // Threshold Replacement
    // ============================================================

    /// Consumes the model and replaces its validated threshold.
    ///
    /// Shared neural parameters and vocabulary identity remain
    /// unchanged.
    ///
    /// This operation does not optimize or select thresholds.
    #[must_use]
    pub fn with_threshold(mut self, threshold: DecisionThreshold) -> Self {
        self.threshold = threshold;

        self
    }

    /// Validates and replaces the classification threshold.
    ///
    /// # Errors
    ///
    /// Returns an invalid threshold error.
    pub fn try_with_threshold(self, threshold: f64) -> InferenceResult<Self> {
        Ok(self.with_threshold(DecisionThreshold::try_new(threshold)?))
    }
}

impl fmt::Debug for SiameseCnn {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SiameseCnn")
            .field("experiment", &CNN_EXPERIMENT)
            .field("parameters", &self.parameters)
            .field("threshold", &self.threshold)
            .field("vocabulary_bound", &true)
            .finish_non_exhaustive()
    }
}

// ================================================================
// Canonical Constructor
// ================================================================

/// Constructs the canonical E10 Siamese CNN model.
///
/// # Errors
///
/// Returns a numerical parameter, padding embedding or threshold
/// validation error.
pub fn siamese_cnn(
    arrays: CnnParameterArrays,
    vocabulary_digest: VocabularyDigest,
    threshold: f64,
) -> InferenceResult<SiameseCnn> {
    SiameseCnn::try_new(arrays, vocabulary_digest, threshold)
}

// ================================================================
// Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use aivora_representation::schema::{SEQUENCE_LENGTH, UNK_TOKEN_ID};

    use aivora_representation::vocabulary::{TokenFrequency, Vocabulary};

    const TOLERANCE: f32 = 1e-5;

    fn assert_close(actual: f32, expected: f32) {
        assert!(
            (actual - expected).abs() <= TOLERANCE,
            "actual={actual}, expected={expected}"
        );
    }

    fn unknown_sequence(
        count: usize,
        vocabulary: &Vocabulary,
    ) -> EncodedSequence {
        let mut ids = [PAD_TOKEN_ID; SEQUENCE_LENGTH];

        let retained = count.min(SEQUENCE_LENGTH);

        ids[..retained].fill(UNK_TOKEN_ID);

        EncodedSequence::try_new(ids, count, vocabulary).unwrap()
    }

    fn unknown_pair(
        first_count: usize,
        second_count: usize,
        vocabulary: &Vocabulary,
    ) -> EncodedPair {
        EncodedPair::try_new(
            unknown_sequence(first_count, vocabulary),
            unknown_sequence(second_count, vocabulary),
        )
        .unwrap()
    }

    fn reference_arrays() -> CnnParameterArrays {
        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(UNK_TOKEN_ID)][0] = 2.0;

        arrays.convolution_weights[0][0] = [0.25, 0.5, 1.0];

        arrays.convolution_weights[1][0] = [-1.0, 0.0, 0.0];

        arrays.convolution_biases[1] = 3.0;
        arrays.convolution_biases[2] = 7.0;

        arrays.head_weights[..3].copy_from_slice(&[0.5, -0.25, 0.125]);

        arrays.head_bias = -0.5;

        arrays
    }

    fn reference_model(vocabulary: &Vocabulary) -> SiameseCnn {
        siamese_cnn(reference_arrays(), *vocabulary.digest(), 0.5).unwrap()
    }

    fn learned_vocabulary() -> Vocabulary {
        Vocabulary::from_frequencies([
            TokenFrequency::try_new(b"FIRST".to_vec(), 20).unwrap(),
            TokenFrequency::try_new(b"SECOND".to_vec(), 10).unwrap(),
        ])
        .unwrap()
    }

    // ============================================================
    // Canonical Architecture
    // ============================================================

    #[test]
    fn architecture_dimensions_are_exact() {
        const {
            assert!(VOCABULARY_SIZE == 128);
            assert!(CNN_EMBEDDING_DIM == 16);
            assert!(CNN_FILTER_COUNT == 32);
            assert!(CNN_KERNEL_WIDTH == 3);
            assert!(CNN_WINDOW_COUNT == 1022);
            assert!(CNN_POOLED_DIM == 32);
            assert!(CNN_OUTPUT_DIM == 1);
        }
    }

    #[test]
    fn parameter_counts_are_exact() {
        const {
            assert!(CNN_EMBEDDING_PARAMETER_COUNT == 2048);
            assert!(CNN_CONV_WEIGHT_COUNT == 1536);
            assert!(CNN_CONV_BIAS_COUNT == 32);
            assert!(CNN_HEAD_WEIGHT_COUNT == 32);
            assert!(CNN_PARAMETER_COUNT == 3649);
            assert!(CNN_PARAMETER_PAYLOAD_BYTES == 14596);
            assert!(CNN_NUMERICAL_PAYLOAD_BYTES == 14604);
        }
    }

    #[test]
    fn multiplication_bounds_are_exact() {
        const {
            assert!(CNN_WINDOW_MULTIPLICATION_COUNT == 1536);

            assert!(CNN_MAX_SEQUENCE_MULTIPLICATION_COUNT == 1_569_792);

            assert!(CNN_MAX_PAIR_MULTIPLICATION_COUNT == 3_139_616);
        }
    }

    #[test]
    fn parameters_do_not_duplicate_encoder_branches() {
        let parameters = CnnParameters::zeros();

        assert_eq!(parameters.parameter_count(), 3649);
        assert_eq!(size_of_val(&parameters), 14596);
    }

    #[test]
    fn canonical_schema_matches_native_model() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        assert_eq!(model.experiment(), ExperimentId::E10);

        assert_eq!(model.model_family(), ModelFamily::SiameseCnn,);

        assert_eq!(model.representation(), RepresentationKind::SequencePair,);

        assert_eq!(
            model.schema().parameter_count(),
            Some(model.parameter_count()),
        );

        assert_eq!(
            model.schema().parameter_payload_bytes(),
            Some(model.parameter_payload_bytes()),
        );

        assert_eq!(model.parity_tolerance(), 1e-5);
    }

    // ============================================================
    // Parameter Validation
    // ============================================================

    #[test]
    fn padding_embedding_must_be_zero() {
        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(PAD_TOKEN_ID)][5] = 1.0;

        assert!(matches!(
            CnnParameters::try_new(arrays),
            Err(InferenceError::InvalidPaddingEmbedding { channel: 5 })
        ));
    }

    #[test]
    fn signed_zero_padding_is_valid() {
        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(PAD_TOKEN_ID)][0] = -0.0;

        assert!(CnnParameters::try_new(arrays).is_ok());
    }

    #[test]
    fn padding_nan_is_rejected_as_nonfinite_parameter() {
        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(PAD_TOKEN_ID)][3] = f32::NAN;

        assert!(matches!(
            CnnParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::CnnEmbedding,
                index: 3,
            })
        ));
    }

    #[test]
    fn embedding_reports_flat_nonfinite_index() {
        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[7][3] = f32::INFINITY;

        assert!(matches!(
            CnnParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::CnnEmbedding,
                index: 115,
            })
        ));
    }

    #[test]
    fn convolution_reports_flat_nonfinite_index() {
        let mut arrays = CnnParameterArrays::zeros();

        arrays.convolution_weights[2][3][1] = f32::NEG_INFINITY;

        assert!(matches!(
            CnnParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::CnnConvolutionWeights,
                index: 106,
            })
        ));
    }

    #[test]
    fn nonfinite_convolution_bias_is_rejected() {
        let mut arrays = CnnParameterArrays::zeros();

        arrays.convolution_biases[9] = f32::NAN;

        assert!(matches!(
            CnnParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::CnnConvolutionBias,
                index: 9,
            })
        ));
    }

    #[test]
    fn nonfinite_head_weight_is_rejected() {
        let mut arrays = CnnParameterArrays::zeros();

        arrays.head_weights[31] = f32::NAN;

        assert!(matches!(
            CnnParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::CnnHeadWeights,
                index: 31,
            })
        ));
    }

    #[test]
    fn nonfinite_head_bias_is_rejected() {
        let mut arrays = CnnParameterArrays::zeros();

        arrays.head_bias = f32::INFINITY;

        assert!(matches!(
            CnnParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::CnnHeadBias,
                index: 0,
            })
        ));
    }

    #[test]
    fn every_parameter_group_rejects_wrong_cardinality() {
        let parameters = CnnParameters::zeros();

        let original = parameters.as_slices();

        for group in 0..5 {
            let mut slices = original;

            let expected = match group {
                0 => {
                    slices.embedding = &[];
                    ParameterKind::CnnEmbedding
                }

                1 => {
                    slices.convolution_weights = &[];
                    ParameterKind::CnnConvolutionWeights
                }

                2 => {
                    slices.convolution_biases = &[];
                    ParameterKind::CnnConvolutionBias
                }

                3 => {
                    slices.head_weights = &[];
                    ParameterKind::CnnHeadWeights
                }

                _ => {
                    slices.head_bias = &[];
                    ParameterKind::CnnHeadBias
                }
            };

            assert!(matches!(
                CnnParameters::try_from_slices(slices),
                Err(InferenceError::InvalidParameterCount {
                    parameter,
                    actual: 0,
                    ..
                }) if parameter == expected
            ));
        }
    }

    #[test]
    fn flattened_convolution_preserves_tensor_order() {
        let mut arrays = CnnParameterArrays::zeros();

        arrays.convolution_weights[2][3][1] = 7.5;

        let parameters = CnnParameters::try_new(arrays).unwrap();

        let slices = parameters.as_slices();

        assert_eq!(slices.convolution_weights[106], 7.5);
    }

    #[test]
    fn flattened_embedding_preserves_tensor_order() {
        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[7][3] = 2.5;

        let parameters = CnnParameters::try_new(arrays).unwrap();

        assert_eq!(parameters.as_slices().embedding[115], 2.5,);
    }

    #[test]
    fn parameter_arrays_round_trip() {
        let original = reference_arrays();

        let parameters = CnnParameters::try_new(original.clone()).unwrap();

        assert_eq!(parameters.into_arrays(), original);
    }

    #[test]
    fn flattened_parameter_tensors_round_trip() {
        let original = CnnParameters::try_new(reference_arrays()).unwrap();

        let recovered =
            CnnParameters::try_from_slices(original.as_slices()).unwrap();

        assert_eq!(recovered, original);
    }

    #[test]
    fn invalid_embedding_slot_returns_none() {
        let parameters = CnnParameters::zeros();

        assert!(parameters.embedding_row(128).is_none());
        assert!(parameters.embedding_row(u8::MAX).is_none());
    }

    #[test]
    fn invalid_filter_index_returns_none() {
        let parameters = CnnParameters::zeros();

        assert!(parameters.convolution_filter(32).is_none());
    }

    // ============================================================
    // Independent PyTorch Reference
    // ============================================================

    #[test]
    fn pytorch_reference_matches_both_pooled_branches() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let pair = unknown_pair(4, 2, &vocabulary);

        let trace = model.trace(&pair).unwrap();

        let mut expected = [0.0; CNN_POOLED_DIM];

        expected[..3].copy_from_slice(&[3.5, 1.0, 7.0]);

        assert_eq!(trace.first_pooled(), &expected);

        assert_eq!(trace.second_pooled(), &[0.0; CNN_POOLED_DIM],);

        assert_eq!(trace.difference(), &expected);
    }

    #[test]
    fn pytorch_reference_matches_logit_and_score() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let pair = unknown_pair(4, 2, &vocabulary);

        let output = model.forward(&pair).unwrap();

        // Independently executed PyTorch 2.10.0 CPU fixture:
        //
        // logit = 1.875
        // score = 0.8670357465744019
        // class = 1

        assert_eq!(output.logit(), 1.875);

        assert_close(output.score_f32(), 0.867_035_75);

        assert_eq!(output.class(), BinaryClass::Positive);

        let reference = Prediction::try_new(
            ExperimentId::E10,
            0.867_035_746_574_401_9,
            0.5,
        )
        .unwrap();

        let parity = output.prediction().compare(reference).unwrap();

        assert!(parity.is_complete());
    }

    #[test]
    fn trace_counts_only_valid_convolution_windows() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let pair = unknown_pair(4, 2, &vocabulary);

        let trace = model.trace(&pair).unwrap();

        assert_eq!(trace.first_valid_windows(), 2);
        assert_eq!(trace.second_valid_windows(), 0);
        assert_eq!(trace.total_valid_windows(), 2);

        assert_eq!(trace.convolution_multiplications(), 3072,);
    }

    // ============================================================
    // Convolution Semantics
    // ============================================================

    #[test]
    fn convolution_uses_cross_correlation_without_reversal() {
        let vocabulary = learned_vocabulary();

        let first = vocabulary.encode_token(b"FIRST");
        let second = vocabulary.encode_token(b"SECOND");

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(first)][0] = 1.0;
        arrays.embedding[usize::from(second)][0] = 3.0;

        arrays.convolution_weights[0][0] = [1.0, 2.0, 4.0];

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let mut ids = [PAD_TOKEN_ID; SEQUENCE_LENGTH];

        ids[..3].copy_from_slice(&[first, first, second]);

        let sequence = EncodedSequence::try_new(ids, 3, &vocabulary).unwrap();

        let pooled = model.encode(&sequence).unwrap();

        // 1*1 + 1*2 + 3*4 = 15.
        // Reversing the kernel would produce 9.

        assert_eq!(pooled[0], 15.0);
    }

    #[test]
    fn convolution_accumulates_every_embedding_channel() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(UNK_TOKEN_ID)] = [1.0; CNN_EMBEDDING_DIM];

        arrays.convolution_weights[0] =
            [[1.0; CNN_KERNEL_WIDTH]; CNN_EMBEDDING_DIM];

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let sequence = unknown_sequence(3, &vocabulary);

        let pooled = model.encode(&sequence).unwrap();

        assert_eq!(pooled[0], 48.0);
    }

    #[test]
    fn convolution_executes_every_filter() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        for (index, bias) in arrays.convolution_biases.iter_mut().enumerate() {
            *bias = (index + 1) as f32;
        }

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let sequence = unknown_sequence(3, &vocabulary);

        let pooled = model.encode(&sequence).unwrap();

        for (index, &value) in pooled.iter().enumerate() {
            assert_eq!(value, (index + 1) as f32);
        }
    }

    #[test]
    fn negative_convolution_activations_become_zero() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.convolution_biases.fill(-5.0);

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let sequence = unknown_sequence(3, &vocabulary);

        assert_eq!(model.encode(&sequence).unwrap(), [0.0; CNN_POOLED_DIM],);
    }

    #[test]
    fn pooling_selects_maximum_not_first_or_last_window() {
        let vocabulary = learned_vocabulary();

        let first = vocabulary.encode_token(b"FIRST");
        let second = vocabulary.encode_token(b"SECOND");

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(first)][0] = 1.0;
        arrays.embedding[usize::from(second)][0] = 9.0;

        arrays.convolution_weights[0][0] = [0.0, 1.0, 0.0];

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let mut ids = [PAD_TOKEN_ID; SEQUENCE_LENGTH];

        ids[..5].copy_from_slice(&[first, first, second, first, first]);

        let sequence = EncodedSequence::try_new(ids, 5, &vocabulary).unwrap();

        let pooled = model.encode(&sequence).unwrap();

        assert_eq!(pooled[0], 9.0);
    }

    // ============================================================
    // Padding and Masking
    // ============================================================

    #[test]
    fn empty_sequence_produces_zero_pool() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let sequence = unknown_sequence(0, &vocabulary);

        assert_eq!(model.encode(&sequence).unwrap(), [0.0; CNN_POOLED_DIM],);
    }

    #[test]
    fn sequences_shorter_than_kernel_produce_zero_pool() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        for count in 0..CNN_KERNEL_WIDTH {
            let sequence = unknown_sequence(count, &vocabulary);

            assert_eq!(model.encode(&sequence).unwrap(), [0.0; CNN_POOLED_DIM],);
        }
    }

    #[test]
    fn exact_kernel_length_produces_one_valid_window() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let sequence = unknown_sequence(3, &vocabulary);

        assert_eq!(sequence.valid_window_count(), 1);

        let pooled = model.encode(&sequence).unwrap();

        assert_eq!(pooled[0], 3.5);
        assert_eq!(pooled[1], 1.0);
        assert_eq!(pooled[2], 7.0);
    }

    #[test]
    fn padding_windows_cannot_dominate_global_pooling() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(UNK_TOKEN_ID)][0] = 1.0;

        arrays.convolution_weights[0][0] = [-1.0, -1.0, -1.0];

        arrays.convolution_biases[0] = 4.0;

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let sequence = unknown_sequence(3, &vocabulary);

        // Valid window: 4 - 3 = 1.
        // Invalid padding windows could produce values up to 4.
        // They must not participate in max pooling.

        assert_eq!(model.encode(&sequence).unwrap()[0], 1.0,);
    }

    #[test]
    fn unknown_tokens_remain_valid_convolution_inputs() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let sequence = unknown_sequence(3, &vocabulary);

        assert_eq!(sequence.valid_window_count(), 1);

        assert_eq!(model.encode(&sequence).unwrap()[0], 3.5,);
    }

    #[test]
    fn truncation_seam_windows_are_excluded() {
        let vocabulary = learned_vocabulary();

        let first = vocabulary.encode_token(b"FIRST");
        let second = vocabulary.encode_token(b"SECOND");

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(first)][0] = 1.0;
        arrays.embedding[usize::from(second)][0] = 2.0;

        arrays.convolution_weights[0][0] = [-1.0, 0.0, 1.0];

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let mut ids = [first; SEQUENCE_LENGTH];

        ids[512..].fill(second);

        // Identical retained tokens, different sequence metadata.
        //
        // A non-truncated sequence can contain a genuine transition
        // between tokens FIRST and SECOND.
        //
        // A truncated sequence cannot treat that artificial
        // concatenation seam as a genuine token adjacency.

        let complete =
            EncodedSequence::try_new(ids, SEQUENCE_LENGTH, &vocabulary)
                .unwrap();

        let truncated =
            EncodedSequence::try_new(ids, SEQUENCE_LENGTH + 1, &vocabulary)
                .unwrap();

        assert_eq!(complete.valid_window_count(), 1022);

        assert_eq!(truncated.valid_window_count(), 1020);

        assert_eq!(model.encode(&complete).unwrap()[0], 1.0,);

        assert_eq!(model.encode(&truncated).unwrap()[0], 0.0,);
    }

    // ============================================================
    // Siamese Symmetry
    // ============================================================

    #[test]
    fn reversing_pair_preserves_logit_and_prediction() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let first = unknown_pair(4, 2, &vocabulary);
        let second = unknown_pair(2, 4, &vocabulary);

        let forward = model.forward(&first).unwrap();
        let reversed = model.forward(&second).unwrap();

        assert_eq!(forward.logit().to_bits(), reversed.logit().to_bits(),);

        assert_eq!(forward.prediction(), reversed.prediction(),);
    }

    #[test]
    fn identical_sequences_produce_zero_difference() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let pair = unknown_pair(5, 5, &vocabulary);

        let trace = model.trace(&pair).unwrap();

        assert_eq!(trace.first_pooled(), trace.second_pooled(),);

        assert_eq!(trace.difference(), &[0.0; CNN_POOLED_DIM],);
    }

    #[test]
    fn identical_sequences_produce_head_bias_logit() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let pair = unknown_pair(5, 5, &vocabulary);

        assert_eq!(model.logit(&pair).unwrap(), -0.5);
    }

    #[test]
    fn reversed_pair_swaps_pooled_vectors_only() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let pair = unknown_pair(4, 2, &vocabulary);
        let reversed = unknown_pair(2, 4, &vocabulary);

        let first = model.trace(&pair).unwrap();
        let second = model.trace(&reversed).unwrap();

        assert_eq!(first.first_pooled(), second.second_pooled(),);

        assert_eq!(first.second_pooled(), second.first_pooled(),);

        assert_eq!(first.difference(), second.difference());

        assert_eq!(first.output(), second.output());
    }

    // ============================================================
    // Vocabulary Integrity
    // ============================================================

    #[test]
    fn matching_vocabulary_digest_is_accepted() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        assert!(model.matches_vocabulary_digest(vocabulary.digest(),));
    }

    #[test]
    fn different_vocabulary_digest_is_rejected() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let mut incorrect = *vocabulary.digest();

        incorrect[0] ^= 1;

        assert!(matches!(
            model.validate_vocabulary_digest(&incorrect),
            Err(InferenceError::VocabularyMismatch)
        ));
    }

    #[test]
    fn sequence_encoded_by_other_vocabulary_is_rejected() {
        let expected = Vocabulary::empty();
        let actual = learned_vocabulary();

        let model = reference_model(&expected);

        let sequence = unknown_sequence(3, &actual);

        assert!(matches!(
            model.encode(&sequence),
            Err(InferenceError::VocabularyMismatch)
        ));
    }

    #[test]
    fn pair_encoded_by_other_vocabulary_is_rejected() {
        let expected = Vocabulary::empty();
        let actual = learned_vocabulary();

        let model = reference_model(&expected);

        let pair = unknown_pair(4, 2, &actual);

        assert!(matches!(
            model.forward(&pair),
            Err(InferenceError::VocabularyMismatch)
        ));
    }

    #[test]
    fn vocabulary_validation_precedes_neural_computation() {
        let expected = Vocabulary::empty();
        let actual = learned_vocabulary();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(UNK_TOKEN_ID)][0] = f32::MAX;

        arrays.convolution_weights[0][0][0] = 2.0;

        let model = siamese_cnn(arrays, *expected.digest(), 0.5).unwrap();

        let pair = unknown_pair(3, 3, &actual);

        assert!(matches!(
            model.forward(&pair),
            Err(InferenceError::VocabularyMismatch)
        ));
    }

    // ============================================================
    // Numerical Integrity
    // ============================================================

    #[test]
    fn convolution_product_overflow_is_rejected() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(UNK_TOKEN_ID)][0] = f32::MAX;

        arrays.convolution_weights[7][0][0] = 2.0;

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let sequence = unknown_sequence(3, &vocabulary);

        assert!(matches!(
            model.encode(&sequence),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::CnnConvolution,
                index: Some(7),
            })
        ));
    }

    #[test]
    fn convolution_accumulation_overflow_is_rejected() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(UNK_TOKEN_ID)][0] = 1.0;

        arrays.convolution_weights[0][0] = [f32::MAX, f32::MAX, 0.0];

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let sequence = unknown_sequence(3, &vocabulary);

        assert!(matches!(
            model.encode(&sequence),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::CnnConvolution,
                ..
            })
        ));
    }

    #[test]
    fn negative_overflow_is_not_hidden_by_relu() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(UNK_TOKEN_ID)][0] = f32::MAX;

        arrays.convolution_weights[0][0][0] = -2.0;

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let sequence = unknown_sequence(3, &vocabulary);

        assert!(model.encode(&sequence).is_err());
    }

    #[test]
    fn convolution_bias_overflow_is_rejected() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(UNK_TOKEN_ID)][0] = 1.0;

        arrays.convolution_weights[0][0][0] = f32::MAX;
        arrays.convolution_biases[0] = f32::MAX;

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let sequence = unknown_sequence(3, &vocabulary);

        assert!(model.encode(&sequence).is_err());
    }

    #[test]
    fn invalid_windows_do_not_execute_convolution() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[usize::from(UNK_TOKEN_ID)][0] = f32::MAX;

        arrays.convolution_weights[0][0][0] = 2.0;

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        // Evaluating a window beginning with UNK would overflow.
        // No complete valid window exists in this sequence.

        let sequence = unknown_sequence(2, &vocabulary);

        assert_eq!(model.encode(&sequence).unwrap(), [0.0; CNN_POOLED_DIM],);
    }

    #[test]
    fn classification_head_overflow_is_rejected() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.convolution_biases[0] = 2.0;
        arrays.head_weights[0] = f32::MAX;

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let pair = unknown_pair(3, 0, &vocabulary);

        assert!(matches!(
            model.forward(&pair),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::CnnClassificationHead,
                index: Some(0),
            })
        ));
    }

    #[test]
    fn classification_head_has_no_relu() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.head_bias = -2.0;

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let pair = EncodedPair::empty(&vocabulary);

        let output = model.forward(&pair).unwrap();

        assert_eq!(output.logit(), -2.0);

        assert_close(output.score_f32(), 0.119_202_92);

        assert!(output.is_negative());
    }

    // ============================================================
    // Prediction and Threshold Contracts
    // ============================================================

    #[test]
    fn zero_model_produces_half_score() {
        let vocabulary = Vocabulary::empty();

        let model =
            siamese_cnn(CnnParameterArrays::zeros(), *vocabulary.digest(), 0.5)
                .unwrap();

        let pair = unknown_pair(4, 5, &vocabulary);

        let output = model.forward(&pair).unwrap();

        assert_eq!(output.logit(), 0.0);
        assert_eq!(output.score_value(), 0.5);
        assert_eq!(output.class_id(), 1);
    }

    #[test]
    fn invalid_threshold_is_rejected() {
        let vocabulary = Vocabulary::empty();

        for threshold in [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        {
            assert!(matches!(
                siamese_cnn(
                    CnnParameterArrays::zeros(),
                    *vocabulary.digest(),
                    threshold,
                ),
                Err(InferenceError::InvalidThreshold)
            ));
        }
    }

    #[test]
    fn classification_preserves_f64_threshold_precision() {
        let vocabulary = Vocabulary::empty();

        let threshold = f64::from_bits(0.5_f64.to_bits() + 1);

        let model = siamese_cnn(
            CnnParameterArrays::zeros(),
            *vocabulary.digest(),
            threshold,
        )
        .unwrap();

        let pair = EncodedPair::empty(&vocabulary);

        let output = model.forward(&pair).unwrap();

        assert_eq!(output.score_f32(), 0.5);
        assert!(output.is_negative());

        assert_eq!(output.threshold().to_bits(), threshold.to_bits(),);
    }

    #[test]
    fn threshold_replacement_preserves_parameters_and_digest() {
        let vocabulary = Vocabulary::empty();

        let original = reference_model(&vocabulary);

        let changed = original.clone().with_threshold(DecisionThreshold::MAX);

        assert_eq!(original.parameters(), changed.parameters(),);

        assert_eq!(original.vocabulary_digest(), changed.vocabulary_digest(),);

        let pair = unknown_pair(4, 2, &vocabulary);

        let first = original.forward(&pair).unwrap();
        let second = changed.forward(&pair).unwrap();

        assert_eq!(first.logit(), second.logit());
        assert_eq!(first.score(), second.score());

        assert!(first.is_positive());
        assert!(second.is_negative());
    }

    #[test]
    fn forward_and_trace_produce_identical_results() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let pair = unknown_pair(4, 2, &vocabulary);

        assert_eq!(
            model.forward(&pair).unwrap(),
            model.trace(&pair).unwrap().output(),
        );
    }

    #[test]
    fn public_prediction_operations_agree() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let pair = unknown_pair(4, 2, &vocabulary);

        let output = model.forward(&pair).unwrap();

        assert_eq!(output.logit(), model.logit(&pair).unwrap());
        assert_eq!(output.score(), model.score(&pair).unwrap());

        assert_eq!(output.prediction(), model.predict(&pair).unwrap(),);

        assert_eq!(output.class(), model.classify(&pair).unwrap(),);
    }

    // ============================================================
    // Representation Integration
    // ============================================================

    #[test]
    fn canonical_model_input_matches_pair_inference() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let pair = unknown_pair(4, 2, &vocabulary);

        let input = aivora_representation::ModelInput::from(pair.clone());

        assert_eq!(
            model.forward_input(&input).unwrap(),
            model.forward(&pair).unwrap(),
        );

        assert_eq!(
            model.trace_input(&input).unwrap(),
            model.trace(&pair).unwrap(),
        );
    }

    #[cfg(feature = "lexical")]
    #[test]
    fn handcrafted_input_is_rejected() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let input = aivora_representation::ModelInput::try_from_features(
            RepresentationKind::Lexical,
            &[0.5; 11],
        )
        .unwrap();

        assert!(matches!(
            model.forward_input(&input),
            Err(InferenceError::RepresentationMismatch {
                expected: RepresentationKind::SequencePair,
                actual: RepresentationKind::Lexical,
            })
        ));
    }

    // ============================================================
    // Ownership and Reproducibility
    // ============================================================

    #[test]
    fn model_components_round_trip() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let (parameters, digest, threshold) = model.clone().into_parts();

        let recovered =
            SiameseCnn::from_parameters(parameters, digest, threshold);

        assert_eq!(model, recovered);
    }

    #[test]
    fn model_constructs_from_borrowed_parameter_tensors() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let recovered = SiameseCnn::try_from_slices(
            model.parameters().as_slices(),
            *model.vocabulary_digest(),
            model.threshold_value(),
        )
        .unwrap();

        assert_eq!(model, recovered);
    }

    #[test]
    fn model_debug_does_not_expose_numerical_parameters() {
        let vocabulary = Vocabulary::empty();

        let mut arrays = CnnParameterArrays::zeros();

        arrays.embedding[1][0] = 12345.125;
        arrays.head_bias = -98765.25;

        let model = siamese_cnn(arrays, *vocabulary.digest(), 0.5).unwrap();

        let diagnostic = format!("{model:#?}");

        assert!(!diagnostic.contains("12345.125"));
        assert!(!diagnostic.contains("98765.25"));
    }

    #[test]
    fn neural_types_are_send_and_sync() {
        fn assert_type<T: Send + Sync>() {}

        assert_type::<CnnParameters>();
        assert_type::<SiameseCnn>();
        assert_type::<CnnOutput>();
        assert_type::<CnnTrace>();
    }

    #[test]
    fn repeated_inference_is_bitwise_deterministic() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let pair = unknown_pair(4, 2, &vocabulary);

        let expected = model.forward(&pair).unwrap();

        for _ in 0..64 {
            let actual = model.forward(&pair).unwrap();

            assert_eq!(actual.logit().to_bits(), expected.logit().to_bits(),);

            assert_eq!(actual.score().to_bits(), expected.score().to_bits(),);
        }
    }

    #[test]
    fn concurrent_inference_preserves_results() {
        let vocabulary = Vocabulary::empty();

        let model = std::sync::Arc::new(reference_model(&vocabulary));

        let pair = unknown_pair(4, 2, &vocabulary);

        let expected = model.forward(&pair).unwrap();

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let model = std::sync::Arc::clone(&model);
                let pair = pair.clone();

                std::thread::spawn(move || model.forward(&pair).unwrap())
            })
            .collect();

        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected,);
        }
    }

    #[test]
    fn full_length_pair_is_supported() {
        let vocabulary = Vocabulary::empty();

        let model = reference_model(&vocabulary);

        let pair = unknown_pair(SEQUENCE_LENGTH, SEQUENCE_LENGTH, &vocabulary);

        let trace = model.trace(&pair).unwrap();

        assert_eq!(trace.total_valid_windows(), 2044);

        assert_eq!(trace.convolution_multiplications(), 3_139_584,);

        assert_eq!(trace.difference(), &[0.0; CNN_POOLED_DIM],);

        assert_eq!(trace.logit(), -0.5);
    }
}
