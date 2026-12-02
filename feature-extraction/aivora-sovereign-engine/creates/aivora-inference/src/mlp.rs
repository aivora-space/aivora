//! Native single-precision multilayer perceptron inference.
//!
//! This module implements the canonical fully connected neural
//! network used by the handcrafted representation experiments.
//!
//! # Supported Experiments
//!
//! | Experiment | Representation | Architecture      |
//! |------------|----------------|-------------------|
//! | E03        | Lexical        | 11 -> 16 -> 8 -> 1 |
//! | E06        | Structural     | 11 -> 16 -> 8 -> 1 |
//! | E09        | Hybrid         | 22 -> 16 -> 8 -> 1 |
//!
//! # Mathematical Contract
//!
//! ```text
//! x  = convert_f64_to_f32(features)
//! h1 = relu(W1 * x  + b1)
//! h2 = relu(W2 * h1 + b2)
//! z  = W3 * h2 + b3
//! p  = sigmoid(z)
//! y  = 1 if p >= threshold else 0
//! ```
//!
//! All model parameters and neural intermediate computations use
//! single-precision floating-point arithmetic.
//!
//! Canonical handcrafted features are validated before conversion
//! from double precision to single precision.
//!
//! The final classification score is widened exactly to double
//! precision before applying the validated decision threshold.
//!
//! # Tensor Ordering
//!
//! Dense weight matrices use output-major ordering:
//!
//! ```text
//! W[output_neuron][input_neuron]
//! ```
//!
//! The input-neuron axis is the fastest-changing axis when a
//! weight matrix is flattened.
//!
//! Each dot product is accumulated in ascending input order.
//! Bias addition follows weighted-sum accumulation.
//!
//! Explicit fused multiply-add operations are not used.
//!
//! # Validation Contract
//!
//! Construction validates experimental identity, canonical input
//! dimensionality, numerical parameters and the decision threshold.
//!
//! Inference validates input cardinality, numerical feature domain
//! and intermediate floating-point results.
//!
//! Non-finite intermediate results are rejected before activation.
//!
//! # Runtime Characteristics
//!
//! Parameters and intermediate tensors use fixed-dimensional
//! arrays.
//!
//! Numerical model construction and inference require no heap
//! allocation.
//!
//! No external neural network runtime, mutable global state or
//! unsafe code is required.
//!
//! # Architectural Boundary
//!
//! Training, optimization, threshold selection, model artifact
//! serialization and experimental evaluation are maintained
//! outside this module.

use std::fmt;

use crate::activation::{relu_f32, sigmoid_f32};

use crate::error::{
    ComputationStage, InferenceError, InferenceResult, ParameterKind,
};

use crate::parameters::{
    FixedParametersF32, convert_feature_slice_f32, validate_computation_f32,
    validate_parameter_count, validate_parameter_f32,
};

use crate::prediction::{
    BinaryClass, DecisionThreshold, Prediction, PredictionScore,
};

use crate::schema::{
    ExperimentId, ExperimentSchema, F32_BYTES, F64_BYTES, HYBRID_FEATURE_COUNT,
    LEXICAL_FEATURE_COUNT, MLP_HIDDEN_ONE_DIM, MLP_HIDDEN_TWO_DIM,
    MLP_OUTPUT_DIM, MLP_PARITY_TOLERANCE, ModelFamily, RepresentationKind,
    STRUCTURAL_FEATURE_COUNT, validate_experiment_model,
    validate_model_representation, validate_representation_enabled,
};

// ================================================================
// Canonical Architecture Dimensions
// ================================================================

/// Number of parameters in the first hidden layer for `N` inputs.
///
/// Includes first-layer weights and biases.
///
/// Returns `None` if the parameter count overflows.
#[must_use]
pub const fn first_layer_parameter_count(inputs: usize) -> Option<usize> {
    let Some(weights) = inputs.checked_mul(MLP_HIDDEN_ONE_DIM) else {
        return None;
    };

    weights.checked_add(MLP_HIDDEN_ONE_DIM)
}

/// Number of parameters in the second hidden layer.
///
/// Includes second-layer weights and biases.
pub const MLP_SECOND_LAYER_PARAMETER_COUNT: usize =
    MLP_HIDDEN_TWO_DIM * MLP_HIDDEN_ONE_DIM + MLP_HIDDEN_TWO_DIM;

/// Number of parameters in the final output layer.
///
/// Includes output-layer weights and biases.
pub const MLP_OUTPUT_LAYER_PARAMETER_COUNT: usize =
    MLP_OUTPUT_DIM * MLP_HIDDEN_TWO_DIM + MLP_OUTPUT_DIM;

/// Number of parameters independent of the input dimension.
pub const MLP_FIXED_PARAMETER_COUNT: usize =
    MLP_SECOND_LAYER_PARAMETER_COUNT + MLP_OUTPUT_LAYER_PARAMETER_COUNT;

/// Number of parameters in the lexical MLP.
pub const LEXICAL_MLP_PARAMETER_COUNT: usize = MLP_HIDDEN_ONE_DIM
    * LEXICAL_FEATURE_COUNT
    + MLP_HIDDEN_ONE_DIM
    + MLP_FIXED_PARAMETER_COUNT;

/// Number of parameters in the structural MLP.
pub const STRUCTURAL_MLP_PARAMETER_COUNT: usize = MLP_HIDDEN_ONE_DIM
    * STRUCTURAL_FEATURE_COUNT
    + MLP_HIDDEN_ONE_DIM
    + MLP_FIXED_PARAMETER_COUNT;

/// Number of parameters in the hybrid MLP.
pub const HYBRID_MLP_PARAMETER_COUNT: usize = MLP_HIDDEN_ONE_DIM
    * HYBRID_FEATURE_COUNT
    + MLP_HIDDEN_ONE_DIM
    + MLP_FIXED_PARAMETER_COUNT;

/// Raw numerical parameter payload of the lexical MLP.
pub const LEXICAL_MLP_PARAMETER_BYTES: usize =
    LEXICAL_MLP_PARAMETER_COUNT * F32_BYTES;

/// Raw numerical parameter payload of the structural MLP.
pub const STRUCTURAL_MLP_PARAMETER_BYTES: usize =
    STRUCTURAL_MLP_PARAMETER_COUNT * F32_BYTES;

/// Raw numerical parameter payload of the hybrid MLP.
pub const HYBRID_MLP_PARAMETER_BYTES: usize =
    HYBRID_MLP_PARAMETER_COUNT * F32_BYTES;

/// Canonical multilayer perceptron experiment identities.
pub const MLP_EXPERIMENTS: [ExperimentId; 3] =
    [ExperimentId::E03, ExperimentId::E06, ExperimentId::E09];

// ================================================================
// Architecture Validation
// ================================================================

fn validate_architecture<const N: usize>(
    experiment: ExperimentId,
) -> InferenceResult<()> {
    validate_experiment_model(experiment, ModelFamily::MultilayerPerceptron)?;

    let representation = experiment.representation();

    validate_model_representation(
        ModelFamily::MultilayerPerceptron,
        representation,
    )?;

    let expected = representation.feature_count().ok_or(
        InferenceError::UnsupportedConfiguration {
            model: ModelFamily::MultilayerPerceptron,
            representation,
        },
    )?;

    validate_parameter_count(
        ParameterKind::MlpFirstWeights,
        expected * MLP_HIDDEN_ONE_DIM,
        N.saturating_mul(MLP_HIDDEN_ONE_DIM),
    )
}

// ================================================================
// Immutable Dense Weight Matrix
// ================================================================

/// Immutable validated single-precision dense weight matrix.
///
/// The first const generic parameter is the input dimension.
/// The second const generic parameter is the output dimension.
///
/// Weights use output-major ordering:
///
/// ```text
/// weights[output][input]
/// ```
///
/// Numerical storage is equivalent to an ordinary nested array.
/// The matrix contains no independently allocated tensor metadata.
///
/// Construction validates every numerical weight in row-major
/// order.
///
/// Debug formatting does not expose numerical parameter contents.
///
/// # Examples
///
/// ```
/// use aivora_inference::error::ParameterKind;
/// use aivora_inference::mlp::DenseWeights;
///
/// let weights = DenseWeights::<2, 3>::try_new(
///     ParameterKind::MlpFirstWeights,
///     [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
/// ).unwrap();
///
/// assert_eq!(weights.input_dim(), 2);
/// assert_eq!(weights.output_dim(), 3);
/// assert_eq!(weights.get(2, 1), Some(6.0));
/// ```
#[repr(transparent)]
#[derive(Clone, PartialEq)]
pub struct DenseWeights<const I: usize, const O: usize> {
    values: [[f32; I]; O],
}

impl<const I: usize, const O: usize> DenseWeights<I, O> {
    /// Constructs a validated owned dense weight matrix.
    ///
    /// Numerical validation proceeds in row-major order.
    ///
    /// # Errors
    ///
    /// Returns a non-finite parameter error for the first invalid
    /// numerical weight.
    pub fn try_new(
        parameter: ParameterKind,
        values: [[f32; I]; O],
    ) -> InferenceResult<Self> {
        for (output, row) in values.iter().enumerate() {
            for (input, &value) in row.iter().enumerate() {
                validate_parameter_f32(parameter, output * I + input, value)?;
            }
        }

        Ok(Self { values })
    }

    /// Copies and validates a flattened row-major weight matrix.
    ///
    /// # Errors
    ///
    /// Returns a parameter-count or non-finite parameter error.
    pub fn try_from_flat_slice(
        parameter: ParameterKind,
        values: &[f32],
    ) -> InferenceResult<Self> {
        validate_parameter_count(
            parameter,
            Self::element_count(),
            values.len(),
        )?;

        let mut matrix = [[0.0_f32; I]; O];

        for (target, &value) in matrix.iter_mut().flatten().zip(values.iter()) {
            *target = value;
        }

        Self::try_new(parameter, matrix)
    }

    /// Constructs a zero-valued numerical weight matrix.
    ///
    /// This operation is intended for analytical fixtures.
    #[must_use]
    pub const fn zeros() -> Self {
        Self {
            values: [[0.0; I]; O],
        }
    }

    /// Returns the number of input coordinates.
    #[must_use]
    pub const fn input_dim(&self) -> usize {
        I
    }

    /// Returns the number of output coordinates.
    #[must_use]
    pub const fn output_dim(&self) -> usize {
        O
    }

    /// Returns the canonical output-major matrix dimensions.
    #[must_use]
    pub const fn dimensions(&self) -> [usize; 2] {
        [O, I]
    }

    /// Returns the number of numerical weights.
    #[must_use]
    pub const fn element_count() -> usize {
        size_of::<[[f32; I]; O]>() / F32_BYTES
    }

    /// Returns the raw numerical weight payload.
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        size_of::<[[f32; I]; O]>()
    }

    /// Borrows the complete numerical matrix.
    #[must_use]
    pub const fn as_array(&self) -> &[[f32; I]; O] {
        &self.values
    }

    /// Borrows the weight vector of an output coordinate.
    ///
    /// Returns `None` for an invalid output coordinate.
    #[must_use]
    pub fn row(&self, output: usize) -> Option<&[f32; I]> {
        self.values.get(output)
    }

    /// Returns a numerical weight at the supplied coordinates.
    ///
    /// Returns `None` for an invalid output or input coordinate.
    #[must_use]
    pub fn get(&self, output: usize, input: usize) -> Option<f32> {
        self.values.get(output)?.get(input).copied()
    }

    /// Borrows all numerical weights in row-major order.
    #[must_use]
    pub fn as_flat_slice(&self) -> &[f32] {
        self.values.as_flattened()
    }

    /// Consumes the container and returns the numerical matrix.
    #[must_use]
    pub fn into_array(self) -> [[f32; I]; O] {
        self.values
    }
}

impl<const I: usize, const O: usize> fmt::Debug for DenseWeights<I, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DenseWeights")
            .field("dimensions", &self.dimensions())
            .field("element_count", &Self::element_count())
            .field("payload_bytes", &self.payload_bytes())
            .finish_non_exhaustive()
    }
}

// ================================================================
// Immutable Dense Layer
// ================================================================

/// Immutable validated single-precision affine transformation.
///
/// A dense layer computes:
///
/// ```text
/// output[o] = sum(weights[o][i] * input[i]) + bias[o]
/// ```
///
/// Activation functions are applied separately by the consuming
/// neural architecture.
///
/// The parameter identities supplied during construction are used
/// for numerical diagnostics and are not stored in the layer.
///
/// All numerical storage uses fixed arrays.
#[derive(Clone, PartialEq)]
pub struct DenseLayer<const I: usize, const O: usize> {
    weights: DenseWeights<I, O>,
    biases: FixedParametersF32<O>,
}

impl<const I: usize, const O: usize> DenseLayer<I, O> {
    /// Constructs a dense layer from validated numerical components.
    #[must_use]
    pub const fn from_parameters(
        weights: DenseWeights<I, O>,
        biases: FixedParametersF32<O>,
    ) -> Self {
        Self { weights, biases }
    }

    /// Constructs and validates a dense layer.
    ///
    /// Weight validation precedes bias validation.
    ///
    /// # Errors
    ///
    /// Returns the first non-finite parameter error.
    pub fn try_new(
        weight_parameter: ParameterKind,
        bias_parameter: ParameterKind,
        weights: [[f32; I]; O],
        biases: [f32; O],
    ) -> InferenceResult<Self> {
        let weights = DenseWeights::try_new(weight_parameter, weights)?;

        let biases = FixedParametersF32::try_new(bias_parameter, biases)?;

        Ok(Self::from_parameters(weights, biases))
    }

    /// Constructs a layer from flattened weights and biases.
    ///
    /// Weights must follow output-major ordering.
    ///
    /// # Errors
    ///
    /// Returns the first cardinality or numerical parameter error.
    pub fn try_from_flat_slices(
        weight_parameter: ParameterKind,
        bias_parameter: ParameterKind,
        weights: &[f32],
        biases: &[f32],
    ) -> InferenceResult<Self> {
        let weights =
            DenseWeights::try_from_flat_slice(weight_parameter, weights)?;

        let biases =
            FixedParametersF32::try_from_slice(bias_parameter, biases)?;

        Ok(Self::from_parameters(weights, biases))
    }

    /// Constructs a zero-valued layer for analytical fixtures.
    #[must_use]
    pub const fn zeros() -> Self {
        Self {
            weights: DenseWeights::zeros(),
            biases: FixedParametersF32::zeros(),
        }
    }

    /// Returns the input dimension.
    #[must_use]
    pub const fn input_dim(&self) -> usize {
        I
    }

    /// Returns the output dimension.
    #[must_use]
    pub const fn output_dim(&self) -> usize {
        O
    }

    /// Borrows the validated dense weight matrix.
    #[must_use]
    pub const fn weights(&self) -> &DenseWeights<I, O> {
        &self.weights
    }

    /// Borrows the validated bias container.
    #[must_use]
    pub const fn biases(&self) -> &FixedParametersF32<O> {
        &self.biases
    }

    /// Returns the number of numerical parameters.
    #[must_use]
    pub const fn parameter_count(&self) -> usize {
        DenseWeights::<I, O>::element_count() + O
    }

    /// Returns the raw numerical parameter payload.
    #[must_use]
    pub const fn parameter_payload_bytes(&self) -> usize {
        self.weights.payload_bytes() + size_of::<[f32; O]>()
    }

    /// Consumes the layer and returns its numerical components.
    #[must_use]
    pub fn into_parts(self) -> (DenseWeights<I, O>, FixedParametersF32<O>) {
        (self.weights, self.biases)
    }

    // The caller guarantees finite inputs. Arithmetic is checked
    // separately because finite operands can still overflow.
    fn affine_validated(
        &self,
        inputs: &[f32; I],
        stage: ComputationStage,
    ) -> InferenceResult<[f32; O]> {
        let mut outputs = [0.0_f32; O];

        for (output_index, ((weights, &bias), target)) in self
            .weights
            .as_array()
            .iter()
            .zip(self.biases.iter())
            .zip(outputs.iter_mut())
            .enumerate()
        {
            let mut sum = 0.0_f32;

            for (&weight, &input) in weights.iter().zip(inputs) {
                let product = validate_computation_f32(
                    stage,
                    Some(output_index),
                    weight * input,
                )?;

                sum = validate_computation_f32(
                    stage,
                    Some(output_index),
                    sum + product,
                )?;
            }

            *target = validate_computation_f32(
                stage,
                Some(output_index),
                sum + bias,
            )?;
        }

        Ok(outputs)
    }

    /// Executes the affine transformation.
    ///
    /// Inputs may contain any finite single-precision values.
    /// This operation does not enforce the handcrafted feature
    /// domain because hidden activations may exceed one.
    ///
    /// # Errors
    ///
    /// Returns a non-finite computation error for an invalid
    /// input or intermediate result.
    pub fn affine(
        &self,
        inputs: &[f32; I],
        stage: ComputationStage,
    ) -> InferenceResult<[f32; O]> {
        for (index, &value) in inputs.iter().enumerate() {
            validate_computation_f32(stage, Some(index), value)?;
        }

        self.affine_validated(inputs, stage)
    }

    /// Executes an affine transformation followed by ReLU.
    ///
    /// # Errors
    ///
    /// Returns a numerical computation error.
    pub fn forward_relu(
        &self,
        inputs: &[f32; I],
        stage: ComputationStage,
    ) -> InferenceResult<[f32; O]> {
        let mut outputs = self.affine(inputs, stage)?;

        for value in &mut outputs {
            *value = relu_f32(*value)?;
        }

        Ok(outputs)
    }

    fn relu_validated(
        &self,
        inputs: &[f32; I],
        stage: ComputationStage,
    ) -> InferenceResult<[f32; O]> {
        let mut outputs = self.affine_validated(inputs, stage)?;

        for value in &mut outputs {
            *value = relu_f32(*value)?;
        }

        Ok(outputs)
    }
}

impl<const I: usize, const O: usize> fmt::Debug for DenseLayer<I, O> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DenseLayer")
            .field("input_dim", &I)
            .field("output_dim", &O)
            .field("parameter_count", &self.parameter_count())
            .field("parameter_payload_bytes", &self.parameter_payload_bytes())
            .finish_non_exhaustive()
    }
}

// ================================================================
// Canonical MLP Layer Types
// ================================================================

/// Canonical first hidden layer of the MLP.
pub type MlpFirstLayer<const N: usize> = DenseLayer<N, MLP_HIDDEN_ONE_DIM>;

/// Canonical second hidden layer of the MLP.
pub type MlpSecondLayer = DenseLayer<MLP_HIDDEN_ONE_DIM, MLP_HIDDEN_TWO_DIM>;

/// Canonical output layer of the MLP.
pub type MlpOutputLayer = DenseLayer<MLP_HIDDEN_TWO_DIM, MLP_OUTPUT_DIM>;

/// Canonical first hidden-layer activation vector.
pub type MlpFirstActivations = [f32; MLP_HIDDEN_ONE_DIM];

/// Canonical second hidden-layer activation vector.
pub type MlpSecondActivations = [f32; MLP_HIDDEN_TWO_DIM];

// ================================================================
// Borrowed Numerical Parameter Tensors
// ================================================================

/// Borrowed flattened numerical tensors for MLP construction.
///
/// All weight matrices must follow output-major ordering.
///
/// This structure is an input descriptor. Construction of the
/// descriptor does not validate numerical values or dimensions.
///
/// Validation occurs when constructing [`MlpParameters`].
#[derive(Clone, Copy)]
pub struct MlpParameterSlices<'a> {
    /// First hidden-layer weights in row-major order.
    pub first_weights: &'a [f32],

    /// First hidden-layer biases.
    pub first_biases: &'a [f32],

    /// Second hidden-layer weights in row-major order.
    pub second_weights: &'a [f32],

    /// Second hidden-layer biases.
    pub second_biases: &'a [f32],

    /// Output-layer weights in row-major order.
    pub output_weights: &'a [f32],

    /// Output-layer biases.
    pub output_biases: &'a [f32],
}

impl fmt::Debug for MlpParameterSlices<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlpParameterSlices")
            .field("first_weights", &self.first_weights.len())
            .field("first_biases", &self.first_biases.len())
            .field("second_weights", &self.second_weights.len())
            .field("second_biases", &self.second_biases.len())
            .field("output_weights", &self.output_weights.len())
            .field("output_biases", &self.output_biases.len())
            .finish()
    }
}

// ================================================================
// Owned Numerical Parameter Tensors
// ================================================================

/// Owned unvalidated numerical tensors for MLP construction.
///
/// The dimensions of all six parameter groups are established
/// statically through fixed-dimensional arrays.
///
/// Numerical finiteness is validated when constructing
/// [`MlpParameters`].
#[derive(Clone, PartialEq)]
pub struct MlpParameterArrays<const N: usize> {
    /// First hidden-layer weight matrix.
    pub first_weights: [[f32; N]; MLP_HIDDEN_ONE_DIM],

    /// First hidden-layer bias vector.
    pub first_biases: [f32; MLP_HIDDEN_ONE_DIM],

    /// Second hidden-layer weight matrix.
    pub second_weights: [[f32; MLP_HIDDEN_ONE_DIM]; MLP_HIDDEN_TWO_DIM],

    /// Second hidden-layer bias vector.
    pub second_biases: [f32; MLP_HIDDEN_TWO_DIM],

    /// Output-layer weight matrix.
    pub output_weights: [[f32; MLP_HIDDEN_TWO_DIM]; MLP_OUTPUT_DIM],

    /// Output-layer bias vector.
    pub output_biases: [f32; MLP_OUTPUT_DIM],
}

impl<const N: usize> MlpParameterArrays<N> {
    /// Constructs zero-valued numerical tensors.
    ///
    /// These values are intended for analytical fixtures and do
    /// not represent a trained neural network.
    #[must_use]
    pub const fn zeros() -> Self {
        Self {
            first_weights: [[0.0; N]; MLP_HIDDEN_ONE_DIM],
            first_biases: [0.0; MLP_HIDDEN_ONE_DIM],
            second_weights: [[0.0; MLP_HIDDEN_ONE_DIM]; MLP_HIDDEN_TWO_DIM],
            second_biases: [0.0; MLP_HIDDEN_TWO_DIM],
            output_weights: [[0.0; MLP_HIDDEN_TWO_DIM]; MLP_OUTPUT_DIM],
            output_biases: [0.0; MLP_OUTPUT_DIM],
        }
    }
}

impl<const N: usize> fmt::Debug for MlpParameterArrays<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlpParameterArrays")
            .field("input_dim", &N)
            .field("first_hidden_dim", &MLP_HIDDEN_ONE_DIM)
            .field("second_hidden_dim", &MLP_HIDDEN_TWO_DIM)
            .field("output_dim", &MLP_OUTPUT_DIM)
            .finish_non_exhaustive()
    }
}

// ================================================================
// Validated MLP Parameters
// ================================================================

/// Immutable validated parameters of the canonical MLP.
///
/// The parameter groups consist of three dense layers with
/// statically established dimensions.
///
/// The containing [`MultilayerPerceptron`] validates compatibility
/// with a canonical experimental identity.
#[derive(Clone, PartialEq)]
pub struct MlpParameters<const N: usize> {
    first: MlpFirstLayer<N>,
    second: MlpSecondLayer,
    output: MlpOutputLayer,
}

impl<const N: usize> MlpParameters<N> {
    /// Constructs parameters from validated dense layers.
    #[must_use]
    pub const fn from_layers(
        first: MlpFirstLayer<N>,
        second: MlpSecondLayer,
        output: MlpOutputLayer,
    ) -> Self {
        Self {
            first,
            second,
            output,
        }
    }

    /// Constructs validated parameters from owned numerical arrays.
    ///
    /// Layers are validated in forward execution order.
    ///
    /// Within each layer, weights are validated before biases.
    ///
    /// # Errors
    ///
    /// Returns the first non-finite parameter error.
    pub fn try_new(arrays: MlpParameterArrays<N>) -> InferenceResult<Self> {
        let first = MlpFirstLayer::try_new(
            ParameterKind::MlpFirstWeights,
            ParameterKind::MlpFirstBias,
            arrays.first_weights,
            arrays.first_biases,
        )?;

        let second = MlpSecondLayer::try_new(
            ParameterKind::MlpSecondWeights,
            ParameterKind::MlpSecondBias,
            arrays.second_weights,
            arrays.second_biases,
        )?;

        let output = MlpOutputLayer::try_new(
            ParameterKind::MlpOutputWeights,
            ParameterKind::MlpOutputBias,
            arrays.output_weights,
            arrays.output_biases,
        )?;

        Ok(Self::from_layers(first, second, output))
    }

    /// Constructs parameters from flattened borrowed tensors.
    ///
    /// The supplied tensor cardinalities must match the canonical
    /// architecture.
    ///
    /// The resulting parameters own their numerical storage.
    ///
    /// # Errors
    ///
    /// Returns the first cardinality or non-finite parameter error.
    pub fn try_from_slices(
        slices: MlpParameterSlices<'_>,
    ) -> InferenceResult<Self> {
        let first = MlpFirstLayer::try_from_flat_slices(
            ParameterKind::MlpFirstWeights,
            ParameterKind::MlpFirstBias,
            slices.first_weights,
            slices.first_biases,
        )?;

        let second = MlpSecondLayer::try_from_flat_slices(
            ParameterKind::MlpSecondWeights,
            ParameterKind::MlpSecondBias,
            slices.second_weights,
            slices.second_biases,
        )?;

        let output = MlpOutputLayer::try_from_flat_slices(
            ParameterKind::MlpOutputWeights,
            ParameterKind::MlpOutputBias,
            slices.output_weights,
            slices.output_biases,
        )?;

        Ok(Self::from_layers(first, second, output))
    }

    /// Constructs zero-valued parameters for analytical fixtures.
    #[must_use]
    pub const fn zeros() -> Self {
        Self {
            first: MlpFirstLayer::zeros(),
            second: MlpSecondLayer::zeros(),
            output: MlpOutputLayer::zeros(),
        }
    }

    /// Borrows the validated first hidden layer.
    #[must_use]
    pub const fn first(&self) -> &MlpFirstLayer<N> {
        &self.first
    }

    /// Borrows the validated second hidden layer.
    #[must_use]
    pub const fn second(&self) -> &MlpSecondLayer {
        &self.second
    }

    /// Borrows the validated output layer.
    #[must_use]
    pub const fn output(&self) -> &MlpOutputLayer {
        &self.output
    }

    /// Returns the canonical input dimension.
    #[must_use]
    pub const fn input_dim(&self) -> usize {
        N
    }

    /// Returns the complete numerical parameter count.
    #[must_use]
    pub const fn parameter_count(&self) -> usize {
        self.first.parameter_count()
            + self.second.parameter_count()
            + self.output.parameter_count()
    }

    /// Returns the raw numerical parameter payload.
    ///
    /// The decision threshold and experimental metadata are
    /// excluded.
    #[must_use]
    pub const fn parameter_payload_bytes(&self) -> usize {
        self.first.parameter_payload_bytes()
            + self.second.parameter_payload_bytes()
            + self.output.parameter_payload_bytes()
    }

    /// Borrows all six flattened numerical parameter tensors.
    ///
    /// This operation requires no allocation or numerical copying.
    #[must_use]
    pub fn as_slices(&self) -> MlpParameterSlices<'_> {
        MlpParameterSlices {
            first_weights: self.first.weights().as_flat_slice(),
            first_biases: self.first.biases().as_slice(),
            second_weights: self.second.weights().as_flat_slice(),
            second_biases: self.second.biases().as_slice(),
            output_weights: self.output.weights().as_flat_slice(),
            output_biases: self.output.biases().as_slice(),
        }
    }

    /// Consumes the parameters and returns the three dense layers.
    #[must_use]
    pub fn into_layers(
        self,
    ) -> (MlpFirstLayer<N>, MlpSecondLayer, MlpOutputLayer) {
        (self.first, self.second, self.output)
    }

    /// Consumes the parameters and returns owned numerical tensors.
    #[must_use]
    pub fn into_arrays(self) -> MlpParameterArrays<N> {
        let (first_weights, first_biases) = self.first.into_parts();

        let (second_weights, second_biases) = self.second.into_parts();

        let (output_weights, output_biases) = self.output.into_parts();

        MlpParameterArrays {
            first_weights: first_weights.into_array(),
            first_biases: first_biases.into_array(),
            second_weights: second_weights.into_array(),
            second_biases: second_biases.into_array(),
            output_weights: output_weights.into_array(),
            output_biases: output_biases.into_array(),
        }
    }
}

impl<const N: usize> fmt::Debug for MlpParameters<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlpParameters")
            .field("input_dim", &N)
            .field("parameter_count", &self.parameter_count())
            .field("parameter_payload_bytes", &self.parameter_payload_bytes())
            .finish_non_exhaustive()
    }
}

// ================================================================
// Native MLP Forward Result
// ================================================================

/// Validated result of an MLP forward pass.
///
/// The original single-precision logit and sigmoid score are
/// preserved for independent numerical verification.
///
/// The prediction stores the sigmoid score widened exactly to
/// double precision.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlpOutput {
    logit: f32,
    prediction: Prediction,
}

impl MlpOutput {
    /// Returns the native single-precision logit.
    #[must_use]
    pub const fn logit(self) -> f32 {
        self.logit
    }

    /// Returns the raw logit widened to double precision.
    #[must_use]
    pub fn logit_f64(self) -> f64 {
        f64::from(self.logit)
    }

    /// Returns the complete validated prediction.
    #[must_use]
    pub const fn prediction(self) -> Prediction {
        self.prediction
    }

    /// Returns the validated numerical score.
    #[must_use]
    pub const fn score(self) -> PredictionScore {
        self.prediction.score()
    }

    /// Returns the original single-precision score.
    ///
    /// The stored double-precision value originated from an exact
    /// widening of this single-precision score.
    #[must_use]
    pub fn score_f32(self) -> f32 {
        self.prediction.score_value() as f32
    }

    /// Returns the score widened to double precision.
    #[must_use]
    pub const fn score_value(self) -> f64 {
        self.prediction.score_value()
    }

    /// Returns the canonical experimental identity.
    #[must_use]
    pub const fn experiment(self) -> ExperimentId {
        self.prediction.experiment()
    }

    /// Returns the applied decision threshold.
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

    /// Returns whether the predicted class is positive.
    #[must_use]
    pub const fn is_positive(self) -> bool {
        self.prediction.is_positive()
    }

    /// Returns whether the predicted class is negative.
    #[must_use]
    pub const fn is_negative(self) -> bool {
        self.prediction.is_negative()
    }

    /// Consumes the forward result.
    #[must_use]
    pub const fn into_parts(self) -> (f32, Prediction) {
        (self.logit, self.prediction)
    }
}

impl From<MlpOutput> for Prediction {
    fn from(output: MlpOutput) -> Self {
        output.prediction()
    }
}

impl fmt::Display for MlpOutput {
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

/// Diagnostic numerical trace of an MLP forward pass.
///
/// This trace preserves intermediate hidden-layer activations
/// for reference parity verification.
///
/// It contains derived numerical input information. Debug
/// formatting deliberately excludes hidden activation values.
///
/// A trace is not required for ordinary prediction.
#[derive(Clone, Copy, PartialEq)]
pub struct MlpTrace {
    first: MlpFirstActivations,
    second: MlpSecondActivations,
    output: MlpOutput,
}

impl MlpTrace {
    /// Borrows the first post-ReLU hidden activation vector.
    #[must_use]
    pub const fn first_activations(&self) -> &MlpFirstActivations {
        &self.first
    }

    /// Borrows the second post-ReLU hidden activation vector.
    #[must_use]
    pub const fn second_activations(&self) -> &MlpSecondActivations {
        &self.second
    }

    /// Returns the complete forward result.
    #[must_use]
    pub const fn output(&self) -> MlpOutput {
        self.output
    }

    /// Returns the finite native output logit.
    #[must_use]
    pub const fn logit(&self) -> f32 {
        self.output.logit()
    }

    /// Returns the complete validated prediction.
    #[must_use]
    pub const fn prediction(&self) -> Prediction {
        self.output.prediction()
    }

    /// Consumes the trace and returns its numerical components.
    #[must_use]
    pub const fn into_parts(
        self,
    ) -> (MlpFirstActivations, MlpSecondActivations, MlpOutput) {
        (self.first, self.second, self.output)
    }
}

impl fmt::Debug for MlpTrace {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MlpTrace")
            .field("first_dim", &MLP_HIDDEN_ONE_DIM)
            .field("second_dim", &MLP_HIDDEN_TWO_DIM)
            .field("experiment", &self.output.experiment())
            .finish_non_exhaustive()
    }
}

// ================================================================
// Native Multilayer Perceptron
// ================================================================

/// Immutable native multilayer perceptron.
///
/// The canonical architecture consists of two ReLU hidden layers
/// followed by one sigmoid output.
///
/// The const generic input dimension must match the canonical
/// experimental identity.
///
/// Raw numerical inference is independent of source-code
/// representation extraction.
///
/// # Examples
///
/// ```
/// use aivora_inference::mlp::{
///     MlpParameterArrays,
///     MultilayerPerceptron,
/// };
/// use aivora_inference::ExperimentId;
///
/// let model = MultilayerPerceptron::<11>::try_new(
///     ExperimentId::E03,
///     MlpParameterArrays::zeros(),
///     0.5,
/// ).unwrap();
///
/// let output = model.forward(&[0.25; 11]).unwrap();
///
/// assert_eq!(output.logit(), 0.0);
/// assert_eq!(output.score_value(), 0.5);
/// assert_eq!(output.class_id(), 1);
/// ```
#[derive(Clone, PartialEq)]
pub struct MultilayerPerceptron<const N: usize> {
    experiment: ExperimentId,
    parameters: MlpParameters<N>,
    threshold: DecisionThreshold,
}

impl<const N: usize> MultilayerPerceptron<N> {
    // ============================================================
    // Constructors
    // ============================================================

    /// Constructs a model from validated numerical components.
    ///
    /// # Errors
    ///
    /// Returns a configuration or dimensionality error.
    pub fn from_parameters(
        experiment: ExperimentId,
        parameters: MlpParameters<N>,
        threshold: DecisionThreshold,
    ) -> InferenceResult<Self> {
        validate_architecture::<N>(experiment)?;

        Ok(Self {
            experiment,
            parameters,
            threshold,
        })
    }

    /// Constructs a model from owned numerical tensors.
    ///
    /// Architecture validation precedes numerical parameter
    /// validation and threshold validation.
    ///
    /// # Errors
    ///
    /// Returns the first configuration or numerical error.
    pub fn try_new(
        experiment: ExperimentId,
        arrays: MlpParameterArrays<N>,
        threshold: f64,
    ) -> InferenceResult<Self> {
        validate_architecture::<N>(experiment)?;

        let parameters = MlpParameters::try_new(arrays)?;
        let threshold = DecisionThreshold::try_new(threshold)?;

        Ok(Self {
            experiment,
            parameters,
            threshold,
        })
    }

    /// Constructs a model from flattened borrowed tensors.
    ///
    /// # Errors
    ///
    /// Returns the first configuration, cardinality or numerical
    /// validation error.
    pub fn try_from_slices(
        experiment: ExperimentId,
        slices: MlpParameterSlices<'_>,
        threshold: f64,
    ) -> InferenceResult<Self> {
        validate_architecture::<N>(experiment)?;

        let parameters = MlpParameters::try_from_slices(slices)?;
        let threshold = DecisionThreshold::try_new(threshold)?;

        Ok(Self {
            experiment,
            parameters,
            threshold,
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
        ModelFamily::MultilayerPerceptron
    }

    /// Returns the canonical handcrafted representation.
    #[must_use]
    pub fn representation(&self) -> RepresentationKind {
        self.experiment.representation()
    }

    /// Returns the canonical input feature dimension.
    #[must_use]
    pub const fn feature_count(&self) -> usize {
        N
    }

    /// Returns all four canonical layer dimensions.
    #[must_use]
    pub const fn architecture(&self) -> [usize; 4] {
        [N, MLP_HIDDEN_ONE_DIM, MLP_HIDDEN_TWO_DIM, MLP_OUTPUT_DIM]
    }

    /// Returns the complete numerical parameter count.
    #[must_use]
    pub const fn parameter_count(&self) -> usize {
        self.parameters.parameter_count()
    }

    /// Returns the raw numerical parameter payload size.
    #[must_use]
    pub const fn parameter_payload_bytes(&self) -> usize {
        self.parameters.parameter_payload_bytes()
    }

    /// Returns the raw parameter and threshold payload size.
    ///
    /// Artifact headers and other metadata are excluded.
    #[must_use]
    pub const fn numerical_payload_bytes(&self) -> usize {
        self.parameter_payload_bytes() + F64_BYTES
    }

    /// Returns the canonical absolute numerical parity tolerance.
    #[must_use]
    pub const fn parity_tolerance(&self) -> f64 {
        MLP_PARITY_TOLERANCE
    }

    /// Returns whether the required representation route is enabled.
    ///
    /// Raw numerical inference remains available when this route
    /// is disabled.
    #[must_use]
    pub fn is_representation_enabled(&self) -> bool {
        self.representation().is_enabled()
    }

    // ============================================================
    // Parameter Access
    // ============================================================

    /// Borrows the complete validated neural parameters.
    #[must_use]
    pub const fn parameters(&self) -> &MlpParameters<N> {
        &self.parameters
    }

    /// Borrows the validated first hidden layer.
    #[must_use]
    pub const fn first_layer(&self) -> &MlpFirstLayer<N> {
        self.parameters.first()
    }

    /// Borrows the validated second hidden layer.
    #[must_use]
    pub const fn second_layer(&self) -> &MlpSecondLayer {
        self.parameters.second()
    }

    /// Borrows the validated output layer.
    #[must_use]
    pub const fn output_layer(&self) -> &MlpOutputLayer {
        self.parameters.output()
    }

    /// Returns the applied validated decision threshold.
    #[must_use]
    pub const fn threshold(&self) -> DecisionThreshold {
        self.threshold
    }

    /// Returns the raw decision threshold.
    #[must_use]
    pub const fn threshold_value(&self) -> f64 {
        self.threshold.value()
    }

    /// Consumes the model and returns its validated components.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (ExperimentId, MlpParameters<N>, DecisionThreshold) {
        (self.experiment, self.parameters, self.threshold)
    }

    // ============================================================
    // Input Validation
    // ============================================================

    /// Validates the semantic representation identity.
    ///
    /// # Errors
    ///
    /// Returns a representation mismatch when the supplied
    /// identity differs from the canonical model representation.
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

    /// Validates availability of the source representation route.
    ///
    /// # Errors
    ///
    /// Returns a disabled representation error.
    pub fn validate_representation_route(&self) -> InferenceResult<()> {
        validate_representation_enabled(self.representation())
    }

    /// Validates and converts canonical handcrafted features.
    ///
    /// Validation occurs in the original double-precision domain
    /// before numerical conversion.
    ///
    /// # Errors
    ///
    /// Returns the first input-count, input-domain or numerical
    /// conversion error.
    pub fn prepare_input(&self, features: &[f64]) -> InferenceResult<[f32; N]> {
        convert_feature_slice_f32(self.representation(), features)
    }

    // ============================================================
    // Internal Neural Execution
    // ============================================================

    fn hidden_layers(
        &self,
        input: &[f32; N],
    ) -> InferenceResult<(MlpFirstActivations, MlpSecondActivations)> {
        let first = self
            .parameters
            .first()
            .relu_validated(input, ComputationStage::MlpFirstLayer)?;

        let second = self
            .parameters
            .second()
            .relu_validated(&first, ComputationStage::MlpSecondLayer)?;

        Ok((first, second))
    }

    fn output_logit(
        &self,
        hidden: &MlpSecondActivations,
    ) -> InferenceResult<f32> {
        let output = self
            .parameters
            .output()
            .affine_validated(hidden, ComputationStage::MlpOutputLayer)?;

        Ok(output[0])
    }

    fn prediction_from_logit(&self, logit: f32) -> InferenceResult<MlpOutput> {
        let score = PredictionScore::try_from_f32(sigmoid_f32(logit)?)?;

        let prediction =
            Prediction::new(self.experiment, score, self.threshold);

        Ok(MlpOutput { logit, prediction })
    }

    // ============================================================
    // Raw Numerical Forward Pass
    // ============================================================

    /// Computes the native single-precision output logit.
    ///
    /// The caller is responsible for semantic feature ordering
    /// when using the raw numerical interface.
    ///
    /// # Errors
    ///
    /// Returns the first numerical input or computation error.
    pub fn logit(&self, features: &[f64]) -> InferenceResult<f32> {
        let input = self.prepare_input(features)?;

        let (_, second) = self.hidden_layers(&input)?;

        self.output_logit(&second)
    }

    /// Computes the logit from a fixed-dimensional feature array.
    ///
    /// # Errors
    ///
    /// Returns a numerical input or computation error.
    pub fn logit_array(&self, features: &[f64; N]) -> InferenceResult<f32> {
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
    ) -> InferenceResult<f32> {
        self.validate_representation(representation)?;

        self.logit(features)
    }

    /// Computes the validated sigmoid classification score.
    ///
    /// # Errors
    ///
    /// Returns a numerical inference error.
    pub fn score(&self, features: &[f64]) -> InferenceResult<PredictionScore> {
        let logit = self.logit(features)?;

        PredictionScore::try_from_f32(sigmoid_f32(logit)?)
    }

    /// Executes the complete native MLP forward pass.
    ///
    /// Returns the native logit and validated prediction.
    ///
    /// # Errors
    ///
    /// Returns the first input validation or numerical computation
    /// failure.
    pub fn forward(&self, features: &[f64]) -> InferenceResult<MlpOutput> {
        let logit = self.logit(features)?;

        self.prediction_from_logit(logit)
    }

    /// Executes the complete forward pass over a fixed array.
    ///
    /// # Errors
    ///
    /// Returns a numerical inference error.
    pub fn forward_array(
        &self,
        features: &[f64; N],
    ) -> InferenceResult<MlpOutput> {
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
    ) -> InferenceResult<MlpOutput> {
        self.validate_representation(representation)?;

        self.forward(features)
    }

    // ============================================================
    // Diagnostic Forward Pass
    // ============================================================

    /// Executes inference while retaining hidden activations.
    ///
    /// The trace uses the same mathematical execution as ordinary
    /// inference.
    ///
    /// No additional neural forward pass is performed.
    ///
    /// # Errors
    ///
    /// Returns a numerical input or computation error.
    pub fn trace(&self, features: &[f64]) -> InferenceResult<MlpTrace> {
        let input = self.prepare_input(features)?;

        let (first, second) = self.hidden_layers(&input)?;

        let logit = self.output_logit(&second)?;

        let output = self.prediction_from_logit(logit)?;

        Ok(MlpTrace {
            first,
            second,
            output,
        })
    }

    /// Executes a diagnostic trace with representation validation.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn trace_for_representation(
        &self,
        representation: RepresentationKind,
        features: &[f64],
    ) -> InferenceResult<MlpTrace> {
        self.validate_representation(representation)?;

        self.trace(features)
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
    /// Numerical parameters and experiment identity are preserved.
    ///
    /// This operation does not select or optimize a threshold.
    /// Experimental evaluation must preserve the frozen threshold
    /// produced by the validation pipeline.
    #[must_use]
    pub fn with_threshold(mut self, threshold: DecisionThreshold) -> Self {
        self.threshold = threshold;

        self
    }

    /// Validates and replaces the numerical decision threshold.
    ///
    /// # Errors
    ///
    /// Returns an invalid threshold error.
    pub fn try_with_threshold(self, threshold: f64) -> InferenceResult<Self> {
        Ok(self.with_threshold(DecisionThreshold::try_new(threshold)?))
    }
}

impl<const N: usize> fmt::Debug for MultilayerPerceptron<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MultilayerPerceptron")
            .field("experiment", &self.experiment)
            .field("architecture", &self.architecture())
            .field("parameters", &self.parameters)
            .field("threshold", &self.threshold)
            .finish()
    }
}

// ================================================================
// Canonical Model Specializations
// ================================================================

/// Native MLP over lexical handcrafted features.
///
/// The canonical experiment is E03.
pub type LexicalMlp = MultilayerPerceptron<LEXICAL_FEATURE_COUNT>;

/// Native MLP over structural handcrafted features.
///
/// The canonical experiment is E06.
///
/// Lexical and structural aliases share the same numerical
/// dimension. Experimental identity distinguishes their semantic
/// representations.
pub type StructuralMlp = MultilayerPerceptron<STRUCTURAL_FEATURE_COUNT>;

/// Native MLP over hybrid handcrafted features.
///
/// The canonical experiment is E09.
pub type HybridMlp = MultilayerPerceptron<HYBRID_FEATURE_COUNT>;

// ================================================================
// Canonical Model Constructors
// ================================================================

/// Constructs the canonical lexical MLP.
///
/// # Errors
///
/// Returns a numerical parameter or threshold validation error.
pub fn lexical_mlp(
    arrays: MlpParameterArrays<LEXICAL_FEATURE_COUNT>,
    threshold: f64,
) -> InferenceResult<LexicalMlp> {
    MultilayerPerceptron::try_new(ExperimentId::E03, arrays, threshold)
}

/// Constructs the canonical structural MLP.
///
/// # Errors
///
/// Returns a numerical parameter or threshold validation error.
pub fn structural_mlp(
    arrays: MlpParameterArrays<STRUCTURAL_FEATURE_COUNT>,
    threshold: f64,
) -> InferenceResult<StructuralMlp> {
    MultilayerPerceptron::try_new(ExperimentId::E06, arrays, threshold)
}

/// Constructs the canonical hybrid MLP.
///
/// # Errors
///
/// Returns a numerical parameter or threshold validation error.
pub fn hybrid_mlp(
    arrays: MlpParameterArrays<HYBRID_FEATURE_COUNT>,
    threshold: f64,
) -> InferenceResult<HybridMlp> {
    MultilayerPerceptron::try_new(ExperimentId::E09, arrays, threshold)
}

// ================================================================
// Canonical Representation Integration
// ================================================================

#[cfg(any(feature = "lexical", feature = "structural", feature = "hybrid",))]
impl<const N: usize> MultilayerPerceptron<N> {
    fn numerical_features<'a>(
        &self,
        input: &'a aivora_representation::ModelInput,
    ) -> InferenceResult<&'a [f64]> {
        self.validate_representation(input.kind())?;

        self.validate_representation_route()?;

        input
            .as_features()
            .ok_or(InferenceError::UnsupportedConfiguration {
                model: ModelFamily::MultilayerPerceptron,
                representation: input.kind(),
            })
    }

    /// Executes inference over a canonical representation input.
    ///
    /// # Errors
    ///
    /// Returns a representation, route or numerical inference
    /// error.
    pub fn forward_input(
        &self,
        input: &aivora_representation::ModelInput,
    ) -> InferenceResult<MlpOutput> {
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

    /// Produces a diagnostic trace over a canonical representation.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn trace_input(
        &self,
        input: &aivora_representation::ModelInput,
    ) -> InferenceResult<MlpTrace> {
        self.trace(self.numerical_features(input)?)
    }
}

// ================================================================
// Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const TOLERANCE: f32 = 1e-6;

    fn assert_close(actual: f32, expected: f32) {
        let difference = (actual - expected).abs();

        assert!(
            difference <= TOLERANCE,
            "actual={actual}, expected={expected}, \
             difference={difference}"
        );
    }

    fn analytical_arrays() -> MlpParameterArrays<11> {
        let mut arrays = MlpParameterArrays::zeros();

        arrays.first_weights[0][0] = 2.0;
        arrays.first_weights[0][1] = -1.0;
        arrays.first_biases[0] = -0.25;

        arrays.first_weights[1][0] = -1.0;
        arrays.first_weights[1][1] = 2.0;
        arrays.first_biases[1] = -0.5;

        arrays.second_weights[0][0] = 2.0;
        arrays.second_weights[0][1] = 1.0;
        arrays.second_biases[0] = 0.5;

        arrays.output_weights[0][0] = 1.5;
        arrays.output_biases[0] = -0.25;

        arrays
    }

    fn analytical_features() -> [f64; 11] {
        let mut features = [0.0; 11];

        features[0] = 0.5;
        features[1] = 0.25;

        features
    }

    fn analytical_model() -> LexicalMlp {
        lexical_mlp(analytical_arrays(), 0.5).unwrap()
    }

    // ============================================================
    // Canonical Architecture
    // ============================================================

    #[test]
    fn canonical_dimensions_match_reference_architecture() {
        const {
            assert!(MLP_HIDDEN_ONE_DIM == 16);
            assert!(MLP_HIDDEN_TWO_DIM == 8);
            assert!(MLP_OUTPUT_DIM == 1);
        }
    }

    #[test]
    fn canonical_parameter_counts_are_exact() {
        const {
            assert!(LEXICAL_MLP_PARAMETER_COUNT == 337);
            assert!(STRUCTURAL_MLP_PARAMETER_COUNT == 337);
            assert!(HYBRID_MLP_PARAMETER_COUNT == 513);
        }
    }

    #[test]
    fn canonical_payload_sizes_are_exact() {
        const {
            assert!(LEXICAL_MLP_PARAMETER_BYTES == 1348);
            assert!(STRUCTURAL_MLP_PARAMETER_BYTES == 1348);
            assert!(HYBRID_MLP_PARAMETER_BYTES == 2052);
        }
    }

    #[test]
    fn independent_layer_parameter_counts_are_exact() {
        assert_eq!(first_layer_parameter_count(11), Some(192));
        assert_eq!(first_layer_parameter_count(22), Some(368));

        const {
            assert!(MLP_SECOND_LAYER_PARAMETER_COUNT == 136);
            assert!(MLP_OUTPUT_LAYER_PARAMETER_COUNT == 9);
            assert!(MLP_FIXED_PARAMETER_COUNT == 145);
        }
    }

    #[test]
    fn first_layer_count_detects_overflow() {
        assert_eq!(first_layer_parameter_count(usize::MAX), None);
    }

    #[test]
    fn canonical_experiment_ids_are_correct() {
        assert_eq!(
            MLP_EXPERIMENTS,
            [ExperimentId::E03, ExperimentId::E06, ExperimentId::E09,],
        );
    }

    #[test]
    fn lexical_model_has_canonical_architecture() {
        let model = analytical_model();

        assert_eq!(model.experiment(), ExperimentId::E03);
        assert_eq!(model.representation(), RepresentationKind::Lexical,);

        assert_eq!(model.architecture(), [11, 16, 8, 1]);
        assert_eq!(model.parameter_count(), 337);
        assert_eq!(model.parameter_payload_bytes(), 1348);
        assert_eq!(model.numerical_payload_bytes(), 1356);
    }

    #[test]
    fn structural_model_has_canonical_architecture() {
        let model = structural_mlp(MlpParameterArrays::zeros(), 0.5).unwrap();

        assert_eq!(model.experiment(), ExperimentId::E06);
        assert_eq!(model.representation(), RepresentationKind::Structural,);

        assert_eq!(model.architecture(), [11, 16, 8, 1]);
    }

    #[test]
    fn hybrid_model_has_canonical_architecture() {
        let model = hybrid_mlp(MlpParameterArrays::zeros(), 0.5).unwrap();

        assert_eq!(model.experiment(), ExperimentId::E09);
        assert_eq!(model.representation(), RepresentationKind::Hybrid,);

        assert_eq!(model.architecture(), [22, 16, 8, 1]);
        assert_eq!(model.parameter_count(), 513);
        assert_eq!(model.parameter_payload_bytes(), 2052);
        assert_eq!(model.numerical_payload_bytes(), 2060);
    }

    #[test]
    fn model_rejects_non_mlp_experiments() {
        for experiment in ExperimentId::ALL {
            if experiment.model_family() != ModelFamily::MultilayerPerceptron {
                assert!(matches!(
                    MultilayerPerceptron::<11>::try_new(
                        experiment,
                        MlpParameterArrays::zeros(),
                        0.5,
                    ),
                    Err(InferenceError::ModelFamilyMismatch { .. })
                ));
            }
        }
    }

    #[test]
    fn lexical_model_rejects_hybrid_dimension() {
        assert!(matches!(
            MultilayerPerceptron::<22>::try_new(
                ExperimentId::E03,
                MlpParameterArrays::zeros(),
                0.5,
            ),
            Err(InferenceError::InvalidParameterCount {
                parameter: ParameterKind::MlpFirstWeights,
                expected: 176,
                actual: 352,
            })
        ));
    }

    #[test]
    fn hybrid_model_rejects_lexical_dimension() {
        assert!(matches!(
            MultilayerPerceptron::<11>::try_new(
                ExperimentId::E09,
                MlpParameterArrays::zeros(),
                0.5,
            ),
            Err(InferenceError::InvalidParameterCount {
                parameter: ParameterKind::MlpFirstWeights,
                expected: 352,
                actual: 176,
            })
        ));
    }

    #[test]
    fn model_rejects_zero_input_dimension() {
        assert!(
            MultilayerPerceptron::<0>::try_new(
                ExperimentId::E03,
                MlpParameterArrays::zeros(),
                0.5,
            )
            .is_err()
        );
    }

    #[test]
    fn parameter_counts_match_upstream_schema() {
        let lexical = analytical_model();

        let hybrid = hybrid_mlp(MlpParameterArrays::zeros(), 0.5).unwrap();

        assert_eq!(
            lexical.schema().parameter_count(),
            Some(lexical.parameter_count()),
        );

        assert_eq!(
            hybrid.schema().parameter_count(),
            Some(hybrid.parameter_count()),
        );

        assert_eq!(
            lexical.schema().parameter_payload_bytes(),
            Some(lexical.parameter_payload_bytes()),
        );

        assert_eq!(
            hybrid.schema().parameter_payload_bytes(),
            Some(hybrid.parameter_payload_bytes()),
        );
    }

    // ============================================================
    // Dense Weight Matrix
    // ============================================================

    #[test]
    fn dense_weights_preserve_output_major_order() {
        let weights = DenseWeights::try_new(
            ParameterKind::MlpFirstWeights,
            [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
        )
        .unwrap();

        assert_eq!(weights.dimensions(), [2, 3]);

        assert_eq!(weights.as_flat_slice(), &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],);

        assert_eq!(weights.get(1, 2), Some(6.0));
        assert_eq!(weights.row(0), Some(&[1.0, 2.0, 3.0]));
    }

    #[test]
    fn dense_weights_construct_from_flat_tensor() {
        let weights = DenseWeights::<3, 2>::try_from_flat_slice(
            ParameterKind::MlpFirstWeights,
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        )
        .unwrap();

        assert_eq!(weights.as_array(), &[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0],],);
    }

    #[test]
    fn dense_weights_reject_incorrect_cardinality() {
        for count in [0, 5, 7, 12] {
            let values = vec![0.0; count];

            assert!(matches!(
                DenseWeights::<3, 2>::try_from_flat_slice(
                    ParameterKind::MlpFirstWeights,
                    &values,
                ),
                Err(InferenceError::InvalidParameterCount {
                    expected: 6,
                    actual,
                    ..
                }) if actual == count
            ));
        }
    }

    #[test]
    fn dense_weights_reject_invalid_coordinates() {
        let weights = DenseWeights::<3, 2>::zeros();

        assert_eq!(weights.get(2, 0), None);
        assert_eq!(weights.get(0, 3), None);
        assert_eq!(weights.get(usize::MAX, 0), None);
        assert_eq!(weights.row(2), None);
    }

    #[test]
    fn dense_weights_report_flat_nonfinite_index() {
        assert!(matches!(
            DenseWeights::try_new(
                ParameterKind::MlpFirstWeights,
                [[0.0, 0.0, 0.0], [0.0, f32::NAN, 0.0],],
            ),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::MlpFirstWeights,
                index: 4,
            })
        ));
    }

    #[test]
    fn dense_weights_reject_all_nonfinite_categories() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                DenseWeights::try_new(
                    ParameterKind::MlpFirstWeights,
                    [[value]],
                )
                .is_err()
            );
        }
    }

    #[test]
    fn dense_weights_preserve_finite_extreme_values() {
        let values = [[f32::MIN, f32::MAX], [-0.0, f32::from_bits(1)]];

        let weights =
            DenseWeights::try_new(ParameterKind::MlpFirstWeights, values)
                .unwrap();

        for (actual, expected) in
            weights.as_flat_slice().iter().zip(values.as_flattened())
        {
            assert_eq!(actual.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn dense_weights_have_no_storage_metadata() {
        assert_eq!(
            size_of::<DenseWeights<11, 16>>(),
            size_of::<[[f32; 11]; 16]>(),
        );

        assert_eq!(align_of::<DenseWeights<11, 16>>(), align_of::<f32>(),);
    }

    #[test]
    fn dense_weights_debug_redacts_numerical_values() {
        let weights = DenseWeights::try_new(
            ParameterKind::MlpFirstWeights,
            [[12345.125, -98765.25]],
        )
        .unwrap();

        let diagnostic = format!("{weights:?}");

        assert!(!diagnostic.contains("12345.125"));
        assert!(!diagnostic.contains("98765.25"));
    }

    // ============================================================
    // Dense Affine Transformations
    // ============================================================

    #[test]
    fn dense_layer_matches_analytical_matrix_product() {
        let layer = DenseLayer::try_new(
            ParameterKind::MlpFirstWeights,
            ParameterKind::MlpFirstBias,
            [[1.0, 2.0], [3.0, 4.0], [-1.0, 2.0]],
            [0.5, -0.5, 1.0],
        )
        .unwrap();

        let output = layer
            .affine(&[2.0, 3.0], ComputationStage::MlpFirstLayer)
            .unwrap();

        assert_eq!(output, [8.5, 17.5, 5.0]);
    }

    #[test]
    fn dense_layer_applies_relu_after_bias_addition() {
        let layer = DenseLayer::try_new(
            ParameterKind::MlpFirstWeights,
            ParameterKind::MlpFirstBias,
            [[2.0], [-2.0], [1.0]],
            [-3.0, 3.0, -1.0],
        )
        .unwrap();

        let output = layer
            .forward_relu(&[1.0], ComputationStage::MlpFirstLayer)
            .unwrap();

        assert_eq!(output, [0.0, 1.0, 0.0]);
    }

    #[test]
    fn dense_layer_preserves_output_order() {
        let layer = DenseLayer::try_new(
            ParameterKind::MlpFirstWeights,
            ParameterKind::MlpFirstBias,
            [[1.0, 0.0], [0.0, 1.0]],
            [0.0, 0.0],
        )
        .unwrap();

        let output = layer
            .affine(&[0.25, 0.75], ComputationStage::MlpFirstLayer)
            .unwrap();

        assert_eq!(output, [0.25, 0.75]);
    }

    #[test]
    fn dense_layer_rejects_nonfinite_input() {
        let layer = DenseLayer::<2, 2>::zeros();

        assert!(matches!(
            layer.affine(&[0.0, f32::NAN], ComputationStage::MlpFirstLayer,),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::MlpFirstLayer,
                index: Some(1),
            })
        ));
    }

    #[test]
    fn dense_layer_detects_multiplication_overflow() {
        let layer = DenseLayer::try_new(
            ParameterKind::MlpSecondWeights,
            ParameterKind::MlpSecondBias,
            [[f32::MAX]],
            [0.0],
        )
        .unwrap();

        assert!(matches!(
            layer.affine(&[2.0], ComputationStage::MlpSecondLayer,),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::MlpSecondLayer,
                index: Some(0),
            })
        ));
    }

    #[test]
    fn dense_layer_detects_accumulation_overflow() {
        let layer = DenseLayer::try_new(
            ParameterKind::MlpFirstWeights,
            ParameterKind::MlpFirstBias,
            [[f32::MAX, f32::MAX]],
            [0.0],
        )
        .unwrap();

        assert!(matches!(
            layer.affine(&[1.0, 1.0], ComputationStage::MlpFirstLayer,),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::MlpFirstLayer,
                index: Some(0),
            })
        ));
    }

    #[test]
    fn dense_layer_detects_bias_addition_overflow() {
        let layer = DenseLayer::try_new(
            ParameterKind::MlpFirstWeights,
            ParameterKind::MlpFirstBias,
            [[f32::MAX]],
            [f32::MAX],
        )
        .unwrap();

        assert!(
            layer
                .affine(&[1.0], ComputationStage::MlpFirstLayer,)
                .is_err()
        );
    }

    #[test]
    fn dense_layer_bias_follows_weighted_sum() {
        let layer = DenseLayer::try_new(
            ParameterKind::MlpFirstWeights,
            ParameterKind::MlpFirstBias,
            [[1e8, -1e8]],
            [1.0],
        )
        .unwrap();

        let output = layer
            .affine(&[1.0, 1.0], ComputationStage::MlpFirstLayer)
            .unwrap();

        assert_eq!(output, [1.0]);
    }

    #[test]
    fn dense_layer_preserves_accumulation_order() {
        let layer = DenseLayer::try_new(
            ParameterKind::MlpFirstWeights,
            ParameterKind::MlpFirstBias,
            [[1e8, 1.0, -1e8]],
            [0.0],
        )
        .unwrap();

        let output = layer
            .affine(&[1.0, 1.0, 1.0], ComputationStage::MlpFirstLayer)
            .unwrap();

        assert_eq!(output, [0.0]);
    }

    // ============================================================
    // Complete Parameter Validation
    // ============================================================

    #[test]
    fn zero_parameters_have_canonical_storage() {
        let lexical = MlpParameters::<11>::zeros();
        let hybrid = MlpParameters::<22>::zeros();

        assert_eq!(lexical.parameter_count(), 337);
        assert_eq!(hybrid.parameter_count(), 513);

        assert_eq!(size_of_val(&lexical), 1348);
        assert_eq!(size_of_val(&hybrid), 2052);
    }

    #[test]
    fn all_parameter_groups_have_canonical_dimensions() {
        let parameters = MlpParameters::<11>::zeros();

        let slices = parameters.as_slices();

        assert_eq!(slices.first_weights.len(), 176);
        assert_eq!(slices.first_biases.len(), 16);
        assert_eq!(slices.second_weights.len(), 128);
        assert_eq!(slices.second_biases.len(), 8);
        assert_eq!(slices.output_weights.len(), 8);
        assert_eq!(slices.output_biases.len(), 1);
    }

    #[test]
    fn first_weight_validation_preserves_parameter_identity() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_weights[3][5] = f32::NAN;

        assert!(matches!(
            MlpParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::MlpFirstWeights,
                index: 38,
            })
        ));
    }

    #[test]
    fn first_bias_validation_preserves_parameter_identity() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_biases[7] = f32::INFINITY;

        assert!(matches!(
            MlpParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::MlpFirstBias,
                index: 7,
            })
        ));
    }

    #[test]
    fn second_weight_validation_preserves_parameter_identity() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.second_weights[2][3] = f32::NEG_INFINITY;

        assert!(matches!(
            MlpParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::MlpSecondWeights,
                index: 35,
            })
        ));
    }

    #[test]
    fn second_bias_validation_preserves_parameter_identity() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.second_biases[4] = f32::NAN;

        assert!(matches!(
            MlpParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::MlpSecondBias,
                index: 4,
            })
        ));
    }

    #[test]
    fn output_weight_validation_preserves_parameter_identity() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.output_weights[0][7] = f32::NAN;

        assert!(matches!(
            MlpParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::MlpOutputWeights,
                index: 7,
            })
        ));
    }

    #[test]
    fn output_bias_validation_preserves_parameter_identity() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.output_biases[0] = f32::NAN;

        assert!(matches!(
            MlpParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::MlpOutputBias,
                index: 0,
            })
        ));
    }

    #[test]
    fn parameter_validation_preserves_forward_layer_order() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_biases[3] = f32::NAN;
        arrays.second_weights[0][0] = f32::NAN;
        arrays.output_biases[0] = f32::NAN;

        assert!(matches!(
            MlpParameters::try_new(arrays),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::MlpFirstBias,
                index: 3,
            })
        ));
    }

    #[test]
    fn borrowed_tensor_constructor_rejects_first_weight_count() {
        let parameters = MlpParameters::<11>::zeros();

        let mut slices = parameters.as_slices();

        slices.first_weights = &[0.0; 175];

        assert!(matches!(
            MlpParameters::<11>::try_from_slices(slices),
            Err(InferenceError::InvalidParameterCount {
                parameter: ParameterKind::MlpFirstWeights,
                expected: 176,
                actual: 175,
            })
        ));
    }

    #[test]
    fn borrowed_tensor_constructor_rejects_second_bias_count() {
        let parameters = MlpParameters::<11>::zeros();

        let mut slices = parameters.as_slices();

        slices.second_biases = &[0.0; 7];

        assert!(matches!(
            MlpParameters::<11>::try_from_slices(slices),
            Err(InferenceError::InvalidParameterCount {
                parameter: ParameterKind::MlpSecondBias,
                expected: 8,
                actual: 7,
            })
        ));
    }

    #[test]
    fn borrowed_tensor_constructor_rejects_output_weight_count() {
        let parameters = MlpParameters::<11>::zeros();

        let mut slices = parameters.as_slices();

        slices.output_weights = &[0.0; 9];

        assert!(matches!(
            MlpParameters::<11>::try_from_slices(slices),
            Err(InferenceError::InvalidParameterCount {
                parameter: ParameterKind::MlpOutputWeights,
                expected: 8,
                actual: 9,
            })
        ));
    }

    #[test]
    fn parameter_arrays_round_trip_without_modification() {
        let arrays = analytical_arrays();

        let parameters = MlpParameters::try_new(arrays.clone()).unwrap();

        assert_eq!(parameters.into_arrays(), arrays);
    }

    #[test]
    fn borrowed_parameter_tensors_round_trip() {
        let original = MlpParameters::try_new(analytical_arrays()).unwrap();

        let recovered =
            MlpParameters::<11>::try_from_slices(original.as_slices()).unwrap();

        assert_eq!(original, recovered);
    }

    #[test]
    fn borrowed_parameter_construction_owns_storage() {
        let parameters = {
            let source = MlpParameters::try_new(analytical_arrays()).unwrap();

            MlpParameters::<11>::try_from_slices(source.as_slices()).unwrap()
        };

        assert_eq!(parameters.first().weights().get(0, 0), Some(2.0),);
    }

    #[test]
    fn parameter_layers_round_trip() {
        let original = MlpParameters::try_new(analytical_arrays()).unwrap();

        let (first, second, output) = original.clone().into_layers();

        let recovered = MlpParameters::from_layers(first, second, output);

        assert_eq!(original, recovered);
    }

    // ============================================================
    // Model Construction
    // ============================================================

    #[test]
    fn model_constructs_from_validated_parameters() {
        let model = MultilayerPerceptron::from_parameters(
            ExperimentId::E03,
            MlpParameters::<11>::zeros(),
            DecisionThreshold::REFERENCE,
        )
        .unwrap();

        assert_eq!(model.parameter_count(), 337);
        assert_eq!(model.threshold_value(), 0.5);
    }

    #[test]
    fn validated_parameters_cannot_bypass_architecture() {
        assert!(
            MultilayerPerceptron::from_parameters(
                ExperimentId::E09,
                MlpParameters::<11>::zeros(),
                DecisionThreshold::REFERENCE,
            )
            .is_err()
        );
    }

    #[test]
    fn architecture_validation_precedes_parameter_validation() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_weights[0][0] = f32::NAN;

        assert!(matches!(
            MultilayerPerceptron::try_new(ExperimentId::E09, arrays, f64::NAN,),
            Err(InferenceError::InvalidParameterCount { .. })
        ));
    }

    #[test]
    fn parameters_are_validated_before_threshold() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.output_biases[0] = f32::NAN;

        assert!(matches!(
            lexical_mlp(arrays, f64::NAN),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::MlpOutputBias,
                index: 0,
            })
        ));
    }

    #[test]
    fn model_rejects_invalid_thresholds() {
        for threshold in [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        {
            assert!(matches!(
                lexical_mlp(MlpParameterArrays::zeros(), threshold,),
                Err(InferenceError::InvalidThreshold)
            ));
        }
    }

    #[test]
    fn model_accepts_threshold_endpoints() {
        for threshold in [0.0, 1.0] {
            assert!(
                lexical_mlp(MlpParameterArrays::zeros(), threshold,).is_ok()
            );
        }
    }

    #[test]
    fn model_components_round_trip() {
        let model = analytical_model();

        let (experiment, parameters, threshold) = model.clone().into_parts();

        let recovered = MultilayerPerceptron::from_parameters(
            experiment, parameters, threshold,
        )
        .unwrap();

        assert_eq!(recovered, model);
    }

    #[test]
    fn model_constructs_from_borrowed_tensors() {
        let original = analytical_model();

        let recovered = MultilayerPerceptron::<11>::try_from_slices(
            ExperimentId::E03,
            original.parameters().as_slices(),
            0.5,
        )
        .unwrap();

        assert_eq!(recovered, original);
    }

    // ============================================================
    // Canonical Input Validation
    // ============================================================

    #[test]
    fn model_rejects_short_input() {
        let model = analytical_model();

        assert!(matches!(
            model.forward(&[0.0; 10]),
            Err(InferenceError::InvalidInputCount {
                representation: RepresentationKind::Lexical,
                expected: 11,
                actual: 10,
            })
        ));
    }

    #[test]
    fn model_rejects_long_input() {
        let model = analytical_model();

        assert!(matches!(
            model.forward(&[0.0; 12]),
            Err(InferenceError::InvalidInputCount {
                expected: 11,
                actual: 12,
                ..
            })
        ));
    }

    #[test]
    fn model_rejects_nonfinite_inputs_at_every_position() {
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
    fn model_rejects_out_of_domain_features() {
        let model = analytical_model();

        for value in [-0.1, 1.1] {
            let mut features = [0.0; 11];

            features[2] = value;

            assert!(matches!(
                model.forward(&features),
                Err(InferenceError::InvalidInputValue { index: 2 })
            ));
        }
    }

    #[test]
    fn input_validation_precedes_precision_conversion() {
        let model = analytical_model();

        let mut features = [0.0; 11];

        features[0] = f64::from_bits(1.0_f64.to_bits() + 1);

        assert_eq!(features[0] as f32, 1.0);

        assert!(matches!(
            model.prepare_input(&features),
            Err(InferenceError::InvalidInputValue { index: 0 })
        ));
    }

    #[test]
    fn feature_conversion_preserves_canonical_order() {
        let model = analytical_model();

        let features = [
            0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 0.0, 0.25,
        ];

        let converted = model.prepare_input(&features).unwrap();

        assert_eq!(converted, features.map(|value| value as f32),);
    }

    #[test]
    fn lexical_and_structural_inputs_are_not_interchangeable() {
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
    fn representation_identity_precedes_input_validation() {
        let model = analytical_model();

        assert!(matches!(
            model.forward_for_representation(
                RepresentationKind::Structural,
                &[f64::NAN],
            ),
            Err(InferenceError::RepresentationMismatch { .. })
        ));
    }

    #[test]
    fn sequence_representation_is_rejected() {
        let model = analytical_model();

        assert!(
            model
                .forward_for_representation(
                    RepresentationKind::SequencePair,
                    &[0.0; 11],
                )
                .is_err()
        );
    }

    // ============================================================
    // Analytical Neural Forward Pass
    // ============================================================

    #[test]
    fn zero_parameters_produce_half_score() {
        let model = lexical_mlp(MlpParameterArrays::zeros(), 0.5).unwrap();

        let output = model.forward(&[0.75; 11]).unwrap();

        assert_eq!(output.logit(), 0.0);
        assert_eq!(output.score_f32(), 0.5);
        assert_eq!(output.class(), BinaryClass::Positive);
    }

    #[test]
    fn first_hidden_layer_matches_analytical_reference() {
        let model = analytical_model();

        let trace = model.trace(&analytical_features()).unwrap();

        let first = trace.first_activations();

        // h1[0] = relu(2*0.5 - 0.25 - 0.25) = 0.5.
        // h1[1] = relu(-0.5 + 2*0.25 - 0.5) = 0.

        assert_eq!(first[0], 0.5);
        assert_eq!(first[1], 0.0);

        assert!(first[2..].iter().all(|&value| value == 0.0));
    }

    #[test]
    fn second_hidden_layer_matches_analytical_reference() {
        let model = analytical_model();

        let trace = model.trace(&analytical_features()).unwrap();

        let second = trace.second_activations();

        // h2[0] = relu(2*0.5 + 1*0 + 0.5) = 1.5.

        assert_eq!(second[0], 1.5);

        assert!(second[1..].iter().all(|&value| value == 0.0));
    }

    #[test]
    fn output_logit_matches_analytical_reference() {
        let model = analytical_model();

        let output = model.forward(&analytical_features()).unwrap();

        // z = 1.5*1.5 - 0.25 = 2.

        assert_eq!(output.logit(), 2.0);
    }

    #[test]
    fn sigmoid_score_matches_analytical_reference() {
        let model = analytical_model();

        let output = model.forward(&analytical_features()).unwrap();

        assert_close(output.score_f32(), 0.880_797_1);
        assert!(output.is_positive());
    }

    #[test]
    fn first_layer_relu_blocks_negative_activation() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_biases[0] = -2.0;
        arrays.second_weights[0][0] = -10.0;
        arrays.output_weights[0][0] = 1.0;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        let trace = model.trace(&[0.0; 11]).unwrap();

        assert_eq!(trace.first_activations()[0], 0.0);
        assert_eq!(trace.second_activations()[0], 0.0);
        assert_eq!(trace.logit(), 0.0);
    }

    #[test]
    fn second_layer_relu_blocks_negative_activation() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_biases[0] = 2.0;
        arrays.second_weights[0][0] = -1.0;
        arrays.output_weights[0][0] = -10.0;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        let trace = model.trace(&[0.0; 11]).unwrap();

        assert_eq!(trace.first_activations()[0], 2.0);
        assert_eq!(trace.second_activations()[0], 0.0);
        assert_eq!(trace.logit(), 0.0);
    }

    #[test]
    fn output_layer_does_not_apply_relu() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.output_biases[0] = -2.0;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), -2.0);
        assert_close(output.score_f32(), 0.119_202_92);
        assert!(output.is_negative());
    }

    #[test]
    fn hidden_activations_can_exceed_feature_domain() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_biases[0] = 5.0;
        arrays.second_weights[0][0] = 2.0;
        arrays.output_weights[0][0] = 1.0;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        let trace = model.trace(&[0.0; 11]).unwrap();

        assert_eq!(trace.first_activations()[0], 5.0);
        assert_eq!(trace.second_activations()[0], 10.0);
        assert_eq!(trace.logit(), 10.0);
    }

    #[test]
    fn first_hidden_layer_uses_every_lexical_feature() {
        for index in 0..11 {
            let mut arrays = MlpParameterArrays::<11>::zeros();

            arrays.first_weights[0][index] = 2.0;
            arrays.second_weights[0][0] = 1.0;
            arrays.output_weights[0][0] = 1.0;

            let mut features = [0.0; 11];

            features[index] = 0.5;

            let model = lexical_mlp(arrays, 0.5).unwrap();

            assert_eq!(model.logit(&features).unwrap(), 1.0);
        }
    }

    #[test]
    fn first_hidden_layer_uses_every_hybrid_feature() {
        for index in 0..22 {
            let mut arrays = MlpParameterArrays::<22>::zeros();

            arrays.first_weights[0][index] = 4.0;
            arrays.second_weights[0][0] = 1.0;
            arrays.output_weights[0][0] = 1.0;

            let mut features = [0.0; 22];

            features[index] = 0.5;

            let model = hybrid_mlp(arrays, 0.5).unwrap();

            assert_eq!(model.logit(&features).unwrap(), 2.0);
        }
    }

    #[test]
    fn every_first_hidden_neuron_reaches_output() {
        for neuron in 0..MLP_HIDDEN_ONE_DIM {
            let mut arrays = MlpParameterArrays::<11>::zeros();

            arrays.first_biases[neuron] = 2.0;
            arrays.second_weights[0][neuron] = 3.0;
            arrays.output_weights[0][0] = 0.5;

            let model = lexical_mlp(arrays, 0.5).unwrap();

            assert_eq!(model.logit(&[0.0; 11]).unwrap(), 3.0);
        }
    }

    #[test]
    fn every_second_hidden_neuron_reaches_output() {
        for neuron in 0..MLP_HIDDEN_TWO_DIM {
            let mut arrays = MlpParameterArrays::<11>::zeros();

            arrays.second_biases[neuron] = 2.0;
            arrays.output_weights[0][neuron] = 3.0;

            let model = lexical_mlp(arrays, 0.5).unwrap();

            assert_eq!(model.logit(&[0.0; 11]).unwrap(), 6.0);
        }
    }

    #[test]
    fn all_dense_paths_contribute_to_final_logit() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_weights.fill([1.0; 11]);
        arrays.second_weights.fill([1.0; 16]);
        arrays.output_weights.fill([1.0; 8]);

        let model = lexical_mlp(arrays, 0.5).unwrap();

        // 11 * 16 * 8 = 1408.

        assert_eq!(model.logit(&[1.0; 11]).unwrap(), 1408.0,);
    }

    // ============================================================
    // Nonlinear Mathematical Behavior
    // ============================================================

    #[test]
    fn neural_network_represents_absolute_difference() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        // h1[0] = relu(x0 - x1).
        // h1[1] = relu(x1 - x0).

        arrays.first_weights[0][0] = 1.0;
        arrays.first_weights[0][1] = -1.0;

        arrays.first_weights[1][0] = -1.0;
        arrays.first_weights[1][1] = 1.0;

        arrays.second_weights[0][0] = 1.0;
        arrays.second_weights[0][1] = 1.0;

        arrays.output_weights[0][0] = 1.0;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        for first_step in 0..=16 {
            for second_step in 0..=16 {
                let first = f64::from(first_step) / 16.0;
                let second = f64::from(second_step) / 16.0;

                let mut features = [0.0; 11];

                features[0] = first;
                features[1] = second;

                let expected = (first - second).abs() as f32;

                assert_eq!(model.logit(&features).unwrap(), expected,);
            }
        }
    }

    #[test]
    fn neural_network_represents_xor_fixture() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        // |x0 - x1| is XOR for binary inputs.

        arrays.first_weights[0][0] = 1.0;
        arrays.first_weights[0][1] = -1.0;

        arrays.first_weights[1][0] = -1.0;
        arrays.first_weights[1][1] = 1.0;

        arrays.second_weights[0][0] = 1.0;
        arrays.second_weights[0][1] = 1.0;

        arrays.output_weights[0][0] = 4.0;
        arrays.output_biases[0] = -2.0;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        let fixtures = [
            (0.0, 0.0, BinaryClass::Negative),
            (0.0, 1.0, BinaryClass::Positive),
            (1.0, 0.0, BinaryClass::Positive),
            (1.0, 1.0, BinaryClass::Negative),
        ];

        for (first, second, expected) in fixtures {
            let mut features = [0.0; 11];

            features[0] = first;
            features[1] = second;

            assert_eq!(model.classify(&features).unwrap(), expected,);
        }
    }

    // ============================================================
    // Intermediate Numerical Integrity
    // ============================================================

    #[test]
    fn first_layer_overflow_is_rejected() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_weights[0][0] = f32::MAX;
        arrays.first_weights[0][1] = f32::MAX;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        assert!(matches!(
            model.forward(&[1.0; 11]),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::MlpFirstLayer,
                index: Some(0),
            })
        ));
    }

    #[test]
    fn negative_first_layer_overflow_is_not_hidden_by_relu() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_weights[0][0] = f32::MIN;
        arrays.first_weights[0][1] = f32::MIN;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        assert!(matches!(
            model.forward(&[1.0; 11]),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::MlpFirstLayer,
                index: Some(0),
            })
        ));
    }

    #[test]
    fn second_layer_overflow_is_rejected() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_biases[0] = 2.0;
        arrays.second_weights[3][0] = f32::MAX;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        assert!(matches!(
            model.forward(&[0.0; 11]),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::MlpSecondLayer,
                index: Some(3),
            })
        ));
    }

    #[test]
    fn output_layer_overflow_is_rejected() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.second_biases[0] = 2.0;
        arrays.output_weights[0][0] = f32::MAX;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        assert!(matches!(
            model.forward(&[0.0; 11]),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::MlpOutputLayer,
                index: Some(0),
            })
        ));
    }

    #[test]
    fn maximum_finite_output_logit_is_valid() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.output_biases[0] = f32::MAX;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), f32::MAX);
        assert_eq!(output.score_f32(), 1.0);
        assert!(output.is_positive());
    }

    #[test]
    fn minimum_finite_output_logit_is_valid() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.output_biases[0] = f32::MIN;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), f32::MIN);
        assert_eq!(output.score_f32(), 0.0);
        assert!(output.is_negative());
    }

    #[test]
    fn nonfinite_hidden_result_cannot_reach_prediction() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_biases[0] = f32::MAX;
        arrays.second_weights[0][0] = 2.0;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        assert!(model.predict(&[0.0; 11]).is_err());
        assert!(model.score(&[0.0; 11]).is_err());
        assert!(model.trace(&[0.0; 11]).is_err());
    }

    // ============================================================
    // Classification and Threshold Precision
    // ============================================================

    #[test]
    fn exact_threshold_equality_is_positive() {
        let model = lexical_mlp(MlpParameterArrays::zeros(), 0.5).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.score_f32(), 0.5);
        assert_eq!(output.class_id(), 1);
        assert!(output.prediction().is_on_boundary());
    }

    #[test]
    fn threshold_retains_double_precision() {
        let threshold = f64::from_bits(0.5_f64.to_bits() + 1);

        let model =
            lexical_mlp(MlpParameterArrays::zeros(), threshold).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.score_f32(), 0.5);

        assert_eq!(output.threshold().to_bits(), threshold.to_bits(),);

        assert!(output.is_negative());
    }

    #[test]
    fn zero_threshold_accepts_zero_score() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.output_biases[0] = -1000.0;

        let model = lexical_mlp(arrays, 0.0).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.score_f32(), 0.0);
        assert!(output.is_positive());
    }

    #[test]
    fn unit_threshold_accepts_saturated_unit_score() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.output_biases[0] = 1000.0;

        let model = lexical_mlp(arrays, 1.0).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.score_f32(), 1.0);
        assert!(output.is_positive());
    }

    #[test]
    fn replacing_threshold_preserves_neural_parameters() {
        let original = analytical_model();

        let changed = original.clone().with_threshold(DecisionThreshold::MAX);

        assert_eq!(original.parameters(), changed.parameters(),);

        assert_eq!(original.experiment(), changed.experiment(),);
    }

    #[test]
    fn replacing_threshold_preserves_logit_and_score() {
        let original = analytical_model();

        let changed = original.clone().try_with_threshold(1.0).unwrap();

        let features = analytical_features();

        let first = original.forward(&features).unwrap();
        let second = changed.forward(&features).unwrap();

        assert_eq!(first.logit(), second.logit());
        assert_eq!(first.score(), second.score());

        assert!(first.is_positive());
        assert!(second.is_negative());
    }

    #[test]
    fn replacing_threshold_rejects_invalid_values() {
        assert!(matches!(
            analytical_model().try_with_threshold(f64::NAN),
            Err(InferenceError::InvalidThreshold)
        ));
    }

    // ============================================================
    // Forward Result Integration
    // ============================================================

    #[test]
    fn forward_result_preserves_experimental_identity() {
        let model = analytical_model();

        let output = model.forward(&analytical_features()).unwrap();

        assert_eq!(output.experiment(), ExperimentId::E03);

        assert_eq!(
            output.prediction().model_family(),
            ModelFamily::MultilayerPerceptron,
        );

        assert_eq!(
            output.prediction().representation(),
            RepresentationKind::Lexical,
        );
    }

    #[test]
    fn score_widening_preserves_native_precision() {
        let model = analytical_model();

        let output = model.forward(&analytical_features()).unwrap();

        assert_eq!(
            output.score_value().to_bits(),
            f64::from(output.score_f32()).to_bits(),
        );
    }

    #[test]
    fn logit_widening_preserves_native_precision() {
        let model = analytical_model();

        let output = model.forward(&analytical_features()).unwrap();

        assert_eq!(
            output.logit_f64().to_bits(),
            f64::from(output.logit()).to_bits(),
        );
    }

    #[test]
    fn diagnostic_trace_matches_ordinary_forward_pass() {
        let model = analytical_model();
        let features = analytical_features();

        let trace = model.trace(&features).unwrap();

        assert_eq!(trace.output(), model.forward(&features).unwrap(),);

        assert_eq!(trace.prediction(), model.predict(&features).unwrap(),);
    }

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
    fn forward_output_converts_to_prediction() {
        let model = analytical_model();

        let output = model.forward(&analytical_features()).unwrap();

        assert_eq!(Prediction::from(output), output.prediction(),);
    }

    #[test]
    fn trace_components_preserve_all_values() {
        let model = analytical_model();

        let trace = model.trace(&analytical_features()).unwrap();

        let (first, second, output) = trace.into_parts();

        assert_eq!(&first, trace.first_activations());
        assert_eq!(&second, trace.second_activations());
        assert_eq!(output, trace.output());
    }

    #[test]
    fn model_debug_does_not_expose_numerical_weights() {
        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_weights[0][0] = 12345.125;
        arrays.output_biases[0] = -98765.25;

        let model = lexical_mlp(arrays, 0.5).unwrap();

        let diagnostic = format!("{model:#?}");

        assert!(diagnostic.contains("MultilayerPerceptron"));

        assert!(!diagnostic.contains("12345.125"));
        assert!(!diagnostic.contains("98765.25"));
    }

    // ============================================================
    // Feature-Independent Execution
    // ============================================================

    #[test]
    fn raw_lexical_inference_requires_no_extraction_route() {
        let model = analytical_model();

        assert!(model.forward(&[0.5; 11]).is_ok());
    }

    #[test]
    fn raw_structural_inference_requires_no_extraction_route() {
        let model = structural_mlp(MlpParameterArrays::zeros(), 0.5).unwrap();

        assert!(model.forward(&[0.5; 11]).is_ok());
    }

    #[test]
    fn raw_hybrid_inference_requires_no_extraction_route() {
        let model = hybrid_mlp(MlpParameterArrays::zeros(), 0.5).unwrap();

        assert!(model.forward(&[0.5; 22]).is_ok());
    }

    #[test]
    fn representation_availability_matches_schema() {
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

        assert_eq!(
            model.trace_input(&input).unwrap(),
            model.trace(&features).unwrap(),
        );
    }

    #[cfg(feature = "structural")]
    #[test]
    fn canonical_structural_input_matches_raw_inference() {
        let model = structural_mlp(analytical_arrays(), 0.5).unwrap();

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
        let model = hybrid_mlp(MlpParameterArrays::zeros(), 0.5).unwrap();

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
    // Numerical Parity
    // ============================================================

    #[test]
    fn model_uses_canonical_neural_parity_tolerance() {
        let model = analytical_model();

        assert_eq!(model.parity_tolerance(), 1e-5);

        assert_eq!(
            model.schema().parity_tolerance(),
            Some(model.parity_tolerance()),
        );
    }

    #[test]
    fn analytical_score_satisfies_prediction_parity() {
        let model = analytical_model();

        let output = model.forward(&analytical_features()).unwrap();

        let reference = Prediction::try_new(
            ExperimentId::E03,
            0.880_797_077_977_882_3,
            0.5,
        )
        .unwrap();

        assert_eq!(output.logit(), 2.0);

        let parity = output.prediction().compare(reference).unwrap();

        assert!(parity.is_complete());
    }

    // ============================================================
    // Determinism and Thread Safety
    // ============================================================

    #[test]
    fn neural_types_support_thread_safe_ownership() {
        fn assert_type<T: Send + Sync>() {}

        assert_type::<DenseWeights<11, 16>>();
        assert_type::<DenseLayer<11, 16>>();
        assert_type::<MlpParameters<11>>();
        assert_type::<MultilayerPerceptron<11>>();
        assert_type::<MultilayerPerceptron<22>>();
        assert_type::<MlpOutput>();
        assert_type::<MlpTrace>();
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
    fn cloned_model_preserves_numerical_behavior() {
        let model = analytical_model();

        let cloned = model.clone();

        assert_eq!(
            model.forward(&analytical_features()).unwrap(),
            cloned.forward(&analytical_features()).unwrap(),
        );
    }

    #[test]
    fn concurrent_inference_preserves_numerical_results() {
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
            let actual = handle.join().unwrap();

            assert_eq!(actual.logit().to_bits(), expected.logit().to_bits(),);

            assert_eq!(actual.score().to_bits(), expected.score().to_bits(),);

            assert_eq!(actual.class(), expected.class());
        }
    }
}
