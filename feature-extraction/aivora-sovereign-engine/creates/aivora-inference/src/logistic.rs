//! Native double-precision logistic regression.
//!
//! This module implements the canonical logistic regression model
//! used by the handcrafted representation experiments.
//!
//! # Supported Experiments
//!
//! | Experiment | Representation | Input dimension |
//! |------------|----------------|-----------------|
//! | E01        | Lexical        | 11              |
//! | E04        | Structural     | 11              |
//! | E07        | Hybrid         | 22              |
//!
//! # Mathematical Contract
//!
//! Logistic regression computes a linear decision score followed
//! by a numerically stable sigmoid activation.
//!
//! ```text
//! z = b + sum(w[i] * x[i])
//! p = sigmoid(z)
//! y = 1 if p >= threshold else 0
//! ```
//!
//! All parameters, handcrafted features and intermediate arithmetic
//! use double-precision floating-point values.
//!
//! The weighted sum is accumulated in ascending feature order.
//! The bias is added after the weighted sum.
//!
//! Explicit fused multiply-add operations are not used.
//!
//! # Validation Contract
//!
//! Model construction validates:
//!
//! - Canonical logistic regression experiment identity.
//! - Canonical representation dimension.
//! - Exact weight cardinality.
//! - Numerical finiteness of all weights and the bias.
//! - Valid classification threshold.
//!
//! Inference validates:
//!
//! - Input representation identity when explicitly supplied.
//! - Exact numerical input cardinality.
//! - Canonical handcrafted feature domain.
//! - Finiteness of intermediate arithmetic.
//!
//! # Architectural Boundary
//!
//! This module does not fit model parameters, optimize thresholds,
//! extract source-code features or serialize model artifacts.
//!
//! Mathematical inference can operate directly over numerical
//! features without enabling a source representation route.
//!
//! # Runtime Characteristics
//!
//! The model stores its numerical parameters in fixed-dimensional
//! immutable arrays.
//!
//! Construction and numerical inference require no heap allocation.
//!
//! The weighted sum has linear time complexity in the number of
//! input features and constant auxiliary space complexity.
//!
//! No external machine learning runtime is required.

use std::fmt;

use crate::activation::sigmoid_f64;

use crate::error::{
    ComputationStage, InferenceError, InferenceResult, ParameterKind,
};

use crate::parameters::{
    FixedParametersF64, validate_computation_f64, validate_feature_input,
    validate_parameter_count, validate_parameter_f64,
};

use crate::prediction::{
    BinaryClass, DecisionThreshold, Prediction, PredictionScore,
};

use crate::schema::{
    ExperimentId, ExperimentSchema, F64_BYTES, HYBRID_FEATURE_COUNT,
    LEXICAL_FEATURE_COUNT, LOGISTIC_PARITY_TOLERANCE, ModelFamily,
    RepresentationKind, STRUCTURAL_FEATURE_COUNT, validate_experiment_model,
    validate_model_representation, validate_representation_enabled,
};

// ================================================================
// Canonical Logistic Regression Dimensions
// ================================================================

/// Number of parameters in the lexical logistic regression model.
pub const LEXICAL_LOGISTIC_PARAMETER_COUNT: usize = LEXICAL_FEATURE_COUNT + 1;

/// Number of parameters in the structural logistic regression model.
pub const STRUCTURAL_LOGISTIC_PARAMETER_COUNT: usize =
    STRUCTURAL_FEATURE_COUNT + 1;

/// Number of parameters in the hybrid logistic regression model.
pub const HYBRID_LOGISTIC_PARAMETER_COUNT: usize = HYBRID_FEATURE_COUNT + 1;

/// Raw numerical payload of lexical logistic regression parameters.
pub const LEXICAL_LOGISTIC_PARAMETER_BYTES: usize =
    LEXICAL_LOGISTIC_PARAMETER_COUNT * F64_BYTES;

/// Raw numerical payload of structural logistic regression parameters.
pub const STRUCTURAL_LOGISTIC_PARAMETER_BYTES: usize =
    STRUCTURAL_LOGISTIC_PARAMETER_COUNT * F64_BYTES;

/// Raw numerical payload of hybrid logistic regression parameters.
pub const HYBRID_LOGISTIC_PARAMETER_BYTES: usize =
    HYBRID_LOGISTIC_PARAMETER_COUNT * F64_BYTES;

/// Canonical logistic regression experiment identities.
pub const LOGISTIC_EXPERIMENTS: [ExperimentId; 3] =
    [ExperimentId::E01, ExperimentId::E04, ExperimentId::E07];

// ================================================================
// Model Architecture Validation
// ================================================================

/// Validates a logistic regression experimental architecture.
///
/// Mathematical model identity is validated before representation
/// compatibility and input dimensionality.
///
/// Source representation availability is deliberately not required.
///
/// This allows native mathematical inference over precomputed
/// numerical feature vectors.
///
/// # Errors
///
/// Returns a model-family mismatch, unsupported configuration
/// or parameter-count error when validation fails.
fn validate_architecture<const N: usize>(
    experiment: ExperimentId,
) -> InferenceResult<()> {
    validate_experiment_model(experiment, ModelFamily::LogisticRegression)?;

    let representation = experiment.representation();

    validate_model_representation(
        ModelFamily::LogisticRegression,
        representation,
    )?;

    let expected = representation.feature_count().ok_or(
        InferenceError::UnsupportedConfiguration {
            model: ModelFamily::LogisticRegression,
            representation,
        },
    )?;

    validate_parameter_count(ParameterKind::LogisticWeights, expected, N)
}

// ================================================================
// Validated Logistic Regression Parameters
// ================================================================

/// Immutable numerical parameters for logistic regression.
///
/// The parameter container consists of exactly `N` finite weights
/// and one finite scalar bias.
///
/// Construction validates numerical invariants but does not
/// independently associate the parameters with an experiment.
///
/// The containing [`LogisticRegression`] model establishes
/// canonical experimental compatibility.
///
/// # Examples
///
/// ```
/// use aivora_inference::logistic::LogisticParameters;
///
/// let parameters = LogisticParameters::<11>::try_new(
///     [0.0; 11],
///     0.25,
/// ).unwrap();
///
/// assert_eq!(parameters.weights().len(), 11);
/// assert_eq!(parameters.bias(), 0.25);
/// assert_eq!(parameters.parameter_count(), 12);
/// ```
#[derive(Clone, PartialEq)]
pub struct LogisticParameters<const N: usize> {
    weights: FixedParametersF64<N>,
    bias: f64,
}

impl<const N: usize> LogisticParameters<N> {
    /// Constructs validated owned logistic regression parameters.
    ///
    /// Weight validation precedes bias validation.
    ///
    /// # Errors
    ///
    /// Returns a non-finite parameter error for the first invalid
    /// numerical parameter.
    pub fn try_new(weights: [f64; N], bias: f64) -> InferenceResult<Self> {
        let weights = FixedParametersF64::try_new(
            ParameterKind::LogisticWeights,
            weights,
        )?;

        let bias =
            validate_parameter_f64(ParameterKind::LogisticBias, 0, bias)?;

        Ok(Self { weights, bias })
    }

    /// Copies and validates borrowed numerical weights.
    ///
    /// The input slice must contain exactly `N` weights.
    ///
    /// # Errors
    ///
    /// Returns the first cardinality or numerical validation
    /// failure encountered.
    pub fn try_from_slice(weights: &[f64], bias: f64) -> InferenceResult<Self> {
        let weights = FixedParametersF64::try_from_slice(
            ParameterKind::LogisticWeights,
            weights,
        )?;

        let bias =
            validate_parameter_f64(ParameterKind::LogisticBias, 0, bias)?;

        Ok(Self { weights, bias })
    }

    /// Constructs zero-valued parameters for analytical fixtures.
    ///
    /// These parameters do not represent a trained model.
    #[must_use]
    pub const fn zeros() -> Self {
        Self {
            weights: FixedParametersF64::zeros(),
            bias: 0.0,
        }
    }

    /// Returns the number of numerical weights.
    #[must_use]
    pub const fn weight_count(&self) -> usize {
        N
    }

    /// Borrows the validated numerical weight container.
    #[must_use]
    pub const fn weights(&self) -> &FixedParametersF64<N> {
        &self.weights
    }

    /// Borrows the complete numerical weight array.
    #[must_use]
    pub const fn weight_array(&self) -> &[f64; N] {
        self.weights.as_array()
    }

    /// Borrows the numerical weights as a slice.
    #[must_use]
    pub fn weight_slice(&self) -> &[f64] {
        self.weights.as_slice()
    }

    /// Returns a numerical weight at the supplied index.
    ///
    /// Returns `None` for an out-of-range index.
    #[must_use]
    pub fn weight(&self, index: usize) -> Option<f64> {
        self.weights.get(index)
    }

    /// Returns the validated scalar bias.
    #[must_use]
    pub const fn bias(&self) -> f64 {
        self.bias
    }

    /// Returns the number of numerical parameters.
    ///
    /// The count includes the weight vector and scalar bias.
    #[must_use]
    pub const fn parameter_count(&self) -> usize {
        N + 1
    }

    /// Returns the raw numerical parameter payload size.
    ///
    /// The classification threshold and surrounding metadata are
    /// excluded.
    #[must_use]
    pub const fn parameter_payload_bytes(&self) -> usize {
        size_of::<[f64; N]>() + F64_BYTES
    }

    /// Consumes the parameter container.
    ///
    /// Returns the complete numerical weight array and scalar bias.
    #[must_use]
    pub fn into_parts(self) -> ([f64; N], f64) {
        (self.weights.into_array(), self.bias)
    }
}

impl<const N: usize> fmt::Debug for LogisticParameters<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LogisticParameters")
            .field("weight_count", &N)
            .field("parameter_count", &self.parameter_count())
            .field("parameter_payload_bytes", &self.parameter_payload_bytes())
            .finish_non_exhaustive()
    }
}

// ================================================================
// Logistic Regression Forward Result
// ================================================================

/// Validated numerical result of a logistic regression forward pass.
///
/// The logit contains the finite raw linear decision score.
///
/// The prediction contains the validated sigmoid score, canonical
/// experimental identity and applied classification threshold.
///
/// Exposing both values permits independent numerical verification
/// against the reference machine learning implementation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LogisticOutput {
    logit: f64,
    prediction: Prediction,
}

impl LogisticOutput {
    /// Returns the finite raw linear decision score.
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

    /// Returns the raw sigmoid score.
    #[must_use]
    pub const fn score_value(self) -> f64 {
        self.prediction.score_value()
    }

    /// Returns the applied classification threshold.
    #[must_use]
    pub const fn threshold(self) -> DecisionThreshold {
        self.prediction.threshold()
    }

    /// Returns the canonical predicted classification.
    #[must_use]
    pub const fn class(self) -> BinaryClass {
        self.prediction.class()
    }

    /// Returns the canonical experimental identity.
    #[must_use]
    pub const fn experiment(self) -> ExperimentId {
        self.prediction.experiment()
    }

    /// Returns the numerical classification identifier.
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

    /// Consumes the forward result.
    ///
    /// Returns the raw decision score and validated prediction.
    #[must_use]
    pub const fn into_parts(self) -> (f64, Prediction) {
        (self.logit, self.prediction)
    }
}

impl From<LogisticOutput> for Prediction {
    fn from(output: LogisticOutput) -> Self {
        output.prediction()
    }
}

impl fmt::Display for LogisticOutput {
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
// Native Logistic Regression Model
// ================================================================

/// Immutable native logistic regression model.
///
/// The const generic dimension determines the numerical weight
/// cardinality and is validated against the canonical experiment
/// during construction.
///
/// Model parameters are validated once and remain immutable
/// throughout inference.
///
/// Raw numerical inference is available independently of source
/// representation extraction.
///
/// # Examples
///
/// ```
/// use aivora_inference::logistic::LogisticRegression;
/// use aivora_inference::schema::ExperimentId;
///
/// let mut weights = [0.0; 11];
/// weights[0] = 2.0;
/// weights[1] = -1.0;
///
/// let model = LogisticRegression::<11>::try_new(
///     ExperimentId::E01,
///     weights,
///     0.0,
///     0.5,
/// ).unwrap();
///
/// let mut features = [0.0; 11];
/// features[0] = 0.5;
/// features[1] = 1.0;
///
/// let output = model.forward(&features).unwrap();
///
/// assert_eq!(output.logit(), 0.0);
/// assert_eq!(output.score_value(), 0.5);
/// assert_eq!(output.class_id(), 1);
/// ```
#[derive(Clone, PartialEq)]
pub struct LogisticRegression<const N: usize> {
    experiment: ExperimentId,
    parameters: LogisticParameters<N>,
    threshold: DecisionThreshold,
}

impl<const N: usize> LogisticRegression<N> {
    // ============================================================
    // Constructors
    // ============================================================

    /// Constructs a model from validated numerical components.
    ///
    /// The canonical experiment must belong to logistic regression
    /// and require exactly `N` handcrafted numerical features.
    ///
    /// # Errors
    ///
    /// Returns a configuration or parameter-count error for an
    /// incompatible experimental architecture.
    pub fn from_parameters(
        experiment: ExperimentId,
        parameters: LogisticParameters<N>,
        threshold: DecisionThreshold,
    ) -> InferenceResult<Self> {
        validate_architecture::<N>(experiment)?;

        Ok(Self {
            experiment,
            parameters,
            threshold,
        })
    }

    /// Constructs a model from owned numerical parameters.
    ///
    /// Validation order is:
    ///
    /// 1. Canonical mathematical architecture.
    /// 2. Numerical weights.
    /// 3. Scalar bias.
    /// 4. Classification threshold.
    ///
    /// # Errors
    ///
    /// Returns the first configuration or numerical validation
    /// error encountered.
    pub fn try_new(
        experiment: ExperimentId,
        weights: [f64; N],
        bias: f64,
        threshold: f64,
    ) -> InferenceResult<Self> {
        validate_architecture::<N>(experiment)?;

        let parameters = LogisticParameters::try_new(weights, bias)?;

        let threshold = DecisionThreshold::try_new(threshold)?;

        Ok(Self {
            experiment,
            parameters,
            threshold,
        })
    }

    /// Constructs a model from a borrowed weight collection.
    ///
    /// The supplied weight slice must contain exactly `N` values.
    ///
    /// # Errors
    ///
    /// Returns the first configuration, cardinality or numerical
    /// validation error encountered.
    pub fn try_from_slice(
        experiment: ExperimentId,
        weights: &[f64],
        bias: f64,
        threshold: f64,
    ) -> InferenceResult<Self> {
        validate_architecture::<N>(experiment)?;

        let parameters = LogisticParameters::try_from_slice(weights, bias)?;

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
        ModelFamily::LogisticRegression
    }

    /// Returns the required handcrafted representation identity.
    #[must_use]
    pub fn representation(&self) -> RepresentationKind {
        self.experiment.representation()
    }

    /// Returns the canonical numerical input dimension.
    #[must_use]
    pub const fn feature_count(&self) -> usize {
        N
    }

    /// Returns the number of numerical model parameters.
    #[must_use]
    pub const fn parameter_count(&self) -> usize {
        self.parameters.parameter_count()
    }

    /// Returns the raw model parameter payload size.
    ///
    /// The decision threshold and metadata are excluded.
    #[must_use]
    pub const fn parameter_payload_bytes(&self) -> usize {
        self.parameters.parameter_payload_bytes()
    }

    /// Returns the raw parameter and decision-threshold byte count.
    ///
    /// This value excludes artifact metadata, padding and any
    /// serialization overhead.
    #[must_use]
    pub const fn numerical_payload_bytes(&self) -> usize {
        self.parameter_payload_bytes() + F64_BYTES
    }

    /// Returns the native absolute numerical parity tolerance.
    #[must_use]
    pub const fn parity_tolerance(&self) -> f64 {
        LOGISTIC_PARITY_TOLERANCE
    }

    /// Returns whether the associated source representation route
    /// is enabled.
    ///
    /// A disabled representation route does not prevent inference
    /// over precomputed numerical feature vectors.
    #[must_use]
    pub fn is_representation_enabled(&self) -> bool {
        self.representation().is_enabled()
    }

    // ============================================================
    // Numerical Parameter Access
    // ============================================================

    /// Borrows the validated numerical model parameters.
    #[must_use]
    pub const fn parameters(&self) -> &LogisticParameters<N> {
        &self.parameters
    }

    /// Borrows the complete immutable weight array.
    #[must_use]
    pub const fn weights(&self) -> &[f64; N] {
        self.parameters.weight_array()
    }

    /// Returns the scalar model bias.
    #[must_use]
    pub const fn bias(&self) -> f64 {
        self.parameters.bias()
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

    /// Consumes the model and returns its validated components.
    #[must_use]
    pub fn into_parts(
        self,
    ) -> (ExperimentId, LogisticParameters<N>, DecisionThreshold) {
        (self.experiment, self.parameters, self.threshold)
    }

    // ============================================================
    // Input Validation
    // ============================================================

    /// Validates the semantic representation identity of an input.
    ///
    /// Lexical and structural representations have equal numerical
    /// dimensions but are not interchangeable.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::RepresentationMismatch`] when
    /// the representation differs from the model's required route.
    pub fn validate_representation(
        &self,
        actual: RepresentationKind,
    ) -> InferenceResult<()> {
        let expected = self.representation();

        if expected != actual {
            return Err(InferenceError::RepresentationMismatch {
                expected,
                actual,
            });
        }

        Ok(())
    }

    /// Validates the availability of the model's source route.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::DisabledRepresentation`] if
    /// the required source representation route is disabled.
    pub fn validate_representation_route(&self) -> InferenceResult<()> {
        validate_representation_enabled(self.representation())
    }

    /// Validates numerical input cardinality and feature values.
    ///
    /// This operation does not independently establish semantic
    /// representation identity.
    ///
    /// # Errors
    ///
    /// Returns the first input-count or numerical input error.
    pub fn validate_input(&self, features: &[f64]) -> InferenceResult<()> {
        validate_feature_input(self.representation(), N, features)
    }

    // ============================================================
    // Numerical Forward Pass
    // ============================================================

    /// Computes a linear score over validated numerical features.
    ///
    /// This private function assumes input cardinality and feature
    /// domain have already been validated.
    ///
    /// Intermediate arithmetic is still checked because finite
    /// parameters can produce non-finite accumulated results.
    fn linear_score_validated(&self, features: &[f64]) -> InferenceResult<f64> {
        let mut sum = 0.0_f64;

        for (index, (&weight, &feature)) in self
            .parameters
            .weights()
            .iter()
            .zip(features.iter())
            .enumerate()
        {
            let product = validate_computation_f64(
                ComputationStage::LogisticWeightedSum,
                Some(index),
                weight * feature,
            )?;

            sum = validate_computation_f64(
                ComputationStage::LogisticWeightedSum,
                Some(index),
                sum + product,
            )?;
        }

        validate_computation_f64(
            ComputationStage::LogisticWeightedSum,
            None,
            sum + self.parameters.bias(),
        )
    }

    /// Computes the raw linear decision score.
    ///
    /// Features are interpreted according to the model's canonical
    /// representation order.
    ///
    /// The caller is responsible for ensuring semantic identity
    /// when using this raw numerical API.
    ///
    /// # Errors
    ///
    /// Returns an input validation or non-finite computation
    /// error.
    pub fn logit(&self, features: &[f64]) -> InferenceResult<f64> {
        self.validate_input(features)?;

        self.linear_score_validated(features)
    }

    /// Computes the raw linear decision score from a fixed array.
    ///
    /// Numerical feature validation is still performed.
    ///
    /// # Errors
    ///
    /// Returns a numerical input or computation error.
    pub fn logit_array(&self, features: &[f64; N]) -> InferenceResult<f64> {
        self.logit(features)
    }

    /// Computes the raw linear score with explicit representation
    /// identity validation.
    ///
    /// This API accepts precomputed features even when the source
    /// extraction route is disabled.
    ///
    /// # Errors
    ///
    /// Returns a representation, input validation or numerical
    /// computation error.
    pub fn logit_for_representation(
        &self,
        representation: RepresentationKind,
        features: &[f64],
    ) -> InferenceResult<f64> {
        self.validate_representation(representation)?;

        self.logit(features)
    }

    /// Computes a validated sigmoid classification score.
    ///
    /// The score is not necessarily a calibrated probability.
    ///
    /// # Errors
    ///
    /// Returns the first input validation or numerical failure.
    pub fn score(&self, features: &[f64]) -> InferenceResult<PredictionScore> {
        let logit = self.logit(features)?;

        PredictionScore::try_new(sigmoid_f64(logit)?)
    }

    /// Executes the complete logistic regression forward pass.
    ///
    /// Returns the raw logit and complete validated prediction.
    ///
    /// # Errors
    ///
    /// Returns the first input validation or numerical computation
    /// error encountered.
    pub fn forward(&self, features: &[f64]) -> InferenceResult<LogisticOutput> {
        let logit = self.logit(features)?;

        let score = PredictionScore::try_new(sigmoid_f64(logit)?)?;

        let prediction =
            Prediction::new(self.experiment, score, self.threshold);

        Ok(LogisticOutput { logit, prediction })
    }

    /// Executes inference over a fixed-dimensional feature array.
    ///
    /// # Errors
    ///
    /// Returns a numerical input or computation error.
    pub fn forward_array(
        &self,
        features: &[f64; N],
    ) -> InferenceResult<LogisticOutput> {
        self.forward(features)
    }

    /// Executes inference with explicit representation identity.
    ///
    /// Representation identity is validated before numerical
    /// input cardinality and feature values.
    ///
    /// # Errors
    ///
    /// Returns the first representation, numerical input or
    /// computation error encountered.
    pub fn forward_for_representation(
        &self,
        representation: RepresentationKind,
        features: &[f64],
    ) -> InferenceResult<LogisticOutput> {
        self.validate_representation(representation)?;

        self.forward(features)
    }

    // ============================================================
    // Prediction Operations
    // ============================================================

    /// Produces a complete validated binary prediction.
    ///
    /// # Errors
    ///
    /// Returns the first numerical inference failure encountered.
    pub fn predict(&self, features: &[f64]) -> InferenceResult<Prediction> {
        Ok(self.forward(features)?.prediction())
    }

    /// Produces a prediction from a fixed-dimensional array.
    ///
    /// # Errors
    ///
    /// Returns a numerical input or computation error.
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
    /// Returns a representation, input validation or numerical
    /// computation error.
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
    /// Returns the first numerical inference failure encountered.
    pub fn classify(&self, features: &[f64]) -> InferenceResult<BinaryClass> {
        Ok(self.predict(features)?.class())
    }

    // ============================================================
    // Explicit Threshold Replacement
    // ============================================================

    /// Consumes the model and replaces its validated threshold.
    ///
    /// Numerical parameters and experimental identity remain
    /// unchanged.
    ///
    /// This operation does not optimize or select a threshold.
    ///
    /// Experimental evaluation must preserve the threshold frozen
    /// by the validation pipeline.
    #[must_use]
    pub fn with_threshold(mut self, threshold: DecisionThreshold) -> Self {
        self.threshold = threshold;

        self
    }

    /// Validates and replaces the model's decision threshold.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidThreshold`] when the
    /// supplied threshold is invalid.
    pub fn try_with_threshold(self, threshold: f64) -> InferenceResult<Self> {
        Ok(self.with_threshold(DecisionThreshold::try_new(threshold)?))
    }
}

impl<const N: usize> fmt::Debug for LogisticRegression<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LogisticRegression")
            .field("experiment", &self.experiment)
            .field("representation", &self.representation())
            .field("feature_count", &N)
            .field("parameters", &self.parameters)
            .field("threshold", &self.threshold)
            .finish()
    }
}

// ================================================================
// Canonical Model Specializations
// ================================================================

/// Native logistic regression over lexical numerical features.
///
/// The canonical experiment is E01.
pub type LexicalLogisticRegression = LogisticRegression<LEXICAL_FEATURE_COUNT>;

/// Native logistic regression over structural numerical features.
///
/// The canonical experiment is E04.
///
/// This specialization has the same numerical dimensions as the
/// lexical model. The experiment identity establishes the semantic
/// distinction.
pub type StructuralLogisticRegression =
    LogisticRegression<STRUCTURAL_FEATURE_COUNT>;

/// Native logistic regression over hybrid numerical features.
///
/// The canonical experiment is E07.
pub type HybridLogisticRegression = LogisticRegression<HYBRID_FEATURE_COUNT>;

// ================================================================
// Canonical Experiment Constructors
// ================================================================

/// Constructs the canonical lexical logistic regression model.
///
/// # Errors
///
/// Returns a parameter or threshold validation error.
pub fn lexical_logistic_regression(
    weights: [f64; LEXICAL_FEATURE_COUNT],
    bias: f64,
    threshold: f64,
) -> InferenceResult<LexicalLogisticRegression> {
    LogisticRegression::try_new(ExperimentId::E01, weights, bias, threshold)
}

/// Constructs the canonical structural logistic regression model.
///
/// # Errors
///
/// Returns a parameter or threshold validation error.
pub fn structural_logistic_regression(
    weights: [f64; STRUCTURAL_FEATURE_COUNT],
    bias: f64,
    threshold: f64,
) -> InferenceResult<StructuralLogisticRegression> {
    LogisticRegression::try_new(ExperimentId::E04, weights, bias, threshold)
}

/// Constructs the canonical hybrid logistic regression model.
///
/// # Errors
///
/// Returns a parameter or threshold validation error.
pub fn hybrid_logistic_regression(
    weights: [f64; HYBRID_FEATURE_COUNT],
    bias: f64,
    threshold: f64,
) -> InferenceResult<HybridLogisticRegression> {
    LogisticRegression::try_new(ExperimentId::E07, weights, bias, threshold)
}

// ================================================================
// Canonical Representation Integration
// ================================================================

#[cfg(any(feature = "lexical", feature = "structural", feature = "hybrid",))]
impl<const N: usize> LogisticRegression<N> {
    /// Executes inference over a canonical representation input.
    ///
    /// The semantic representation identity is validated before
    /// accessing numerical features.
    ///
    /// This prevents accidental interchange of equal-dimensional
    /// lexical and structural representations.
    ///
    /// # Errors
    ///
    /// Returns a representation mismatch, unavailable route,
    /// unsupported configuration or numerical inference error.
    pub fn forward_input(
        &self,
        input: &aivora_representation::ModelInput,
    ) -> InferenceResult<LogisticOutput> {
        self.validate_representation(input.kind())?;

        self.validate_representation_route()?;

        let features = input.as_features().ok_or(
            InferenceError::UnsupportedConfiguration {
                model: ModelFamily::LogisticRegression,
                representation: input.kind(),
            },
        )?;

        self.forward(features)
    }

    /// Produces a prediction over a canonical representation.
    ///
    /// # Errors
    ///
    /// Returns the first representation or numerical inference
    /// error encountered.
    pub fn predict_input(
        &self,
        input: &aivora_representation::ModelInput,
    ) -> InferenceResult<Prediction> {
        Ok(self.forward_input(input)?.prediction())
    }
}

// ================================================================
// Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    const REFERENCE_TOLERANCE: f64 = 1e-14;

    fn assert_close(actual: f64, expected: f64) {
        let difference = (actual - expected).abs();

        assert!(
            difference <= REFERENCE_TOLERANCE,
            "actual={actual}, expected={expected}, \
             difference={difference}"
        );
    }

    fn lexical_fixture() -> LexicalLogisticRegression {
        let mut weights = [0.0; LEXICAL_FEATURE_COUNT];

        weights[0] = 2.0;
        weights[1] = -1.0;
        weights[2] = 0.5;

        lexical_logistic_regression(weights, -0.25, 0.5).unwrap()
    }

    // ============================================================
    // Canonical Architecture
    // ============================================================

    #[test]
    fn canonical_parameter_counts_are_correct() {
        const {
            assert!(LEXICAL_LOGISTIC_PARAMETER_COUNT == 12);
            assert!(STRUCTURAL_LOGISTIC_PARAMETER_COUNT == 12);
            assert!(HYBRID_LOGISTIC_PARAMETER_COUNT == 23);
        }
    }

    #[test]
    fn canonical_parameter_payloads_are_correct() {
        const {
            assert!(LEXICAL_LOGISTIC_PARAMETER_BYTES == 96);
            assert!(STRUCTURAL_LOGISTIC_PARAMETER_BYTES == 96);
            assert!(HYBRID_LOGISTIC_PARAMETER_BYTES == 184);
        }
    }

    #[test]
    fn canonical_logistic_experiments_are_correct() {
        assert_eq!(
            LOGISTIC_EXPERIMENTS,
            [ExperimentId::E01, ExperimentId::E04, ExperimentId::E07,],
        );

        for experiment in LOGISTIC_EXPERIMENTS {
            assert_eq!(
                experiment.model_family(),
                ModelFamily::LogisticRegression,
            );
        }
    }

    #[test]
    fn lexical_model_has_canonical_identity() {
        let model = lexical_fixture();

        assert_eq!(model.experiment(), ExperimentId::E01);

        assert_eq!(model.representation(), RepresentationKind::Lexical,);

        assert_eq!(model.feature_count(), 11);
    }

    #[test]
    fn structural_model_has_canonical_identity() {
        let model = structural_logistic_regression(
            [0.0; STRUCTURAL_FEATURE_COUNT],
            0.0,
            0.5,
        )
        .unwrap();

        assert_eq!(model.experiment(), ExperimentId::E04);

        assert_eq!(model.representation(), RepresentationKind::Structural,);

        assert_eq!(model.feature_count(), 11);
    }

    #[test]
    fn hybrid_model_has_canonical_identity() {
        let model =
            hybrid_logistic_regression([0.0; HYBRID_FEATURE_COUNT], 0.0, 0.5)
                .unwrap();

        assert_eq!(model.experiment(), ExperimentId::E07);

        assert_eq!(model.representation(), RepresentationKind::Hybrid,);

        assert_eq!(model.feature_count(), 22);
    }

    #[test]
    fn model_rejects_nonlogistic_experiments() {
        for experiment in ExperimentId::ALL {
            if experiment.model_family() != ModelFamily::LogisticRegression {
                assert!(matches!(
                    LogisticRegression::<11>::try_new(
                        experiment, [0.0; 11], 0.0, 0.5,
                    ),
                    Err(InferenceError::ModelFamilyMismatch { .. })
                ));
            }
        }
    }

    #[test]
    fn lexical_model_rejects_hybrid_dimension() {
        assert!(matches!(
            LogisticRegression::<22>::try_new(
                ExperimentId::E01,
                [0.0; 22],
                0.0,
                0.5,
            ),
            Err(InferenceError::InvalidParameterCount {
                parameter: ParameterKind::LogisticWeights,
                expected: 11,
                actual: 22,
            })
        ));
    }

    #[test]
    fn hybrid_model_rejects_lexical_dimension() {
        assert!(matches!(
            LogisticRegression::<11>::try_new(
                ExperimentId::E07,
                [0.0; 11],
                0.0,
                0.5,
            ),
            Err(InferenceError::InvalidParameterCount {
                parameter: ParameterKind::LogisticWeights,
                expected: 22,
                actual: 11,
            })
        ));
    }

    #[test]
    fn model_rejects_zero_input_dimension() {
        assert!(
            LogisticRegression::<0>::try_new(ExperimentId::E01, [], 0.0, 0.5,)
                .is_err()
        );
    }

    #[test]
    fn model_dimension_validation_precedes_numerical_validation() {
        assert!(matches!(
            LogisticRegression::<22>::try_new(
                ExperimentId::E01,
                [f64::NAN; 22],
                f64::NAN,
                f64::NAN,
            ),
            Err(InferenceError::InvalidParameterCount { .. })
        ));
    }

    // ============================================================
    // Numerical Parameter Construction
    // ============================================================

    #[test]
    fn parameter_constructor_preserves_weights_and_bias() {
        let weights = [1.0, -2.0, 3.0];

        let parameters = LogisticParameters::try_new(weights, -0.5).unwrap();

        assert_eq!(parameters.weight_array(), &weights);
        assert_eq!(parameters.weight_slice(), &weights);
        assert_eq!(parameters.bias(), -0.5);
        assert_eq!(parameters.weight_count(), 3);
        assert_eq!(parameters.parameter_count(), 4);
    }

    #[test]
    fn parameter_constructor_rejects_every_nonfinite_weight() {
        for index in 0..11 {
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut weights = [0.0; 11];

                weights[index] = value;

                assert!(matches!(
                    LogisticParameters::try_new(
                        weights,
                        0.0,
                    ),
                    Err(InferenceError::NonFiniteParameter {
                        parameter: ParameterKind::LogisticWeights,
                        index: actual,
                    }) if actual == index
                ));
            }
        }
    }

    #[test]
    fn parameter_constructor_rejects_nonfinite_bias() {
        for bias in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                LogisticParameters::try_new([0.0; 11], bias,),
                Err(InferenceError::NonFiniteParameter {
                    parameter: ParameterKind::LogisticBias,
                    index: 0,
                })
            ));
        }
    }

    #[test]
    fn parameter_constructor_preserves_signed_zero() {
        let parameters =
            LogisticParameters::try_new([-0.0, 0.0], -0.0).unwrap();

        assert_eq!(
            parameters.weight(0).unwrap().to_bits(),
            (-0.0_f64).to_bits(),
        );

        assert_eq!(parameters.bias().to_bits(), (-0.0_f64).to_bits(),);
    }

    #[test]
    fn parameter_constructor_preserves_finite_extremes() {
        let parameters =
            LogisticParameters::try_new([f64::MIN, f64::MAX], f64::MAX)
                .unwrap();

        assert_eq!(parameters.weight_array(), &[f64::MIN, f64::MAX],);

        assert_eq!(parameters.bias(), f64::MAX);
    }

    #[test]
    fn parameter_slice_constructor_rejects_short_input() {
        assert!(matches!(
            LogisticParameters::<11>::try_from_slice(&[0.0; 10], 0.0,),
            Err(InferenceError::InvalidParameterCount {
                parameter: ParameterKind::LogisticWeights,
                expected: 11,
                actual: 10,
            })
        ));
    }

    #[test]
    fn parameter_slice_constructor_rejects_long_input() {
        assert!(
            LogisticParameters::<11>::try_from_slice(&[0.0; 12], 0.0,).is_err()
        );
    }

    #[test]
    fn parameter_slice_constructor_owns_its_values() {
        let mut weights = [1.0; 11];

        let parameters =
            LogisticParameters::<11>::try_from_slice(&weights, 0.0).unwrap();

        weights.fill(99.0);

        assert_eq!(parameters.weight_array(), &[1.0; 11]);
        assert_eq!(weights, [99.0; 11]);
    }

    #[test]
    fn parameter_validation_reports_first_invalid_weight() {
        let parameters = LogisticParameters::try_new(
            [0.0, f64::NAN, f64::INFINITY],
            f64::NAN,
        );

        assert!(matches!(
            parameters,
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::LogisticWeights,
                index: 1,
            })
        ));
    }

    #[test]
    fn parameter_zero_fixture_contains_positive_zero() {
        let parameters = LogisticParameters::<11>::zeros();

        for weight in parameters.weight_array() {
            assert_eq!(weight.to_bits(), 0);
        }

        assert_eq!(parameters.bias().to_bits(), 0);
    }

    #[test]
    fn parameter_access_rejects_out_of_range_index() {
        let parameters = LogisticParameters::<11>::zeros();

        assert_eq!(parameters.weight(11), None);
        assert_eq!(parameters.weight(usize::MAX), None);
    }

    #[test]
    fn parameter_components_round_trip() {
        let parameters =
            LogisticParameters::try_new([1.0, -2.0, 3.0], 0.75).unwrap();

        let (weights, bias) = parameters.clone().into_parts();

        let recovered = LogisticParameters::try_new(weights, bias).unwrap();

        assert_eq!(recovered, parameters);
    }

    // ============================================================
    // Model Constructor Validation
    // ============================================================

    #[test]
    fn model_constructs_from_validated_parameters() {
        let parameters = LogisticParameters::<11>::zeros();

        let model = LogisticRegression::from_parameters(
            ExperimentId::E01,
            parameters,
            DecisionThreshold::REFERENCE,
        )
        .unwrap();

        assert_eq!(model.weights(), &[0.0; 11]);
        assert_eq!(model.bias(), 0.0);
        assert_eq!(model.threshold_value(), 0.5);
    }

    #[test]
    fn validated_parameters_cannot_bypass_architecture_validation() {
        assert!(
            LogisticRegression::from_parameters(
                ExperimentId::E07,
                LogisticParameters::<11>::zeros(),
                DecisionThreshold::REFERENCE,
            )
            .is_err()
        );
    }

    #[test]
    fn model_accepts_borrowed_weights() {
        let model = LogisticRegression::<11>::try_from_slice(
            ExperimentId::E01,
            &[0.25; 11],
            0.5,
            0.75,
        )
        .unwrap();

        assert_eq!(model.weights(), &[0.25; 11]);
        assert_eq!(model.bias(), 0.5);
        assert_eq!(model.threshold_value(), 0.75);
    }

    #[test]
    fn model_rejects_invalid_thresholds() {
        for threshold in [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        {
            assert!(matches!(
                lexical_logistic_regression([0.0; 11], 0.0, threshold,),
                Err(InferenceError::InvalidThreshold)
            ));
        }
    }

    #[test]
    fn model_accepts_threshold_endpoints() {
        for threshold in [0.0, 1.0] {
            assert!(
                lexical_logistic_regression([0.0; 11], 0.0, threshold,).is_ok()
            );
        }
    }

    #[test]
    fn model_validates_bias_before_threshold() {
        assert!(matches!(
            lexical_logistic_regression([0.0; 11], f64::NAN, f64::NAN,),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::LogisticBias,
                index: 0,
            })
        ));
    }

    #[test]
    fn model_components_round_trip() {
        let model = lexical_fixture();

        let (experiment, parameters, threshold) = model.clone().into_parts();

        let recovered = LogisticRegression::from_parameters(
            experiment, parameters, threshold,
        )
        .unwrap();

        assert_eq!(recovered, model);
    }

    // ============================================================
    // Raw Numerical Storage
    // ============================================================

    #[test]
    fn lexical_parameter_payload_matches_schema() {
        let model = lexical_fixture();

        assert_eq!(model.parameter_count(), 12);
        assert_eq!(model.parameter_payload_bytes(), 96);
        assert_eq!(model.numerical_payload_bytes(), 104);

        assert_eq!(
            model.schema().parameter_count(),
            Some(model.parameter_count()),
        );

        assert_eq!(
            model.schema().parameter_payload_bytes(),
            Some(model.parameter_payload_bytes()),
        );
    }

    #[test]
    fn hybrid_parameter_payload_matches_schema() {
        let model = hybrid_logistic_regression([0.0; 22], 0.0, 0.5).unwrap();

        assert_eq!(model.parameter_count(), 23);
        assert_eq!(model.parameter_payload_bytes(), 184);
        assert_eq!(model.numerical_payload_bytes(), 192);

        assert_eq!(
            model.schema().parameter_count(),
            Some(model.parameter_count()),
        );
    }

    #[test]
    fn parameter_storage_contains_only_numerical_values() {
        assert_eq!(size_of::<LogisticParameters<11>>(), 96,);

        assert_eq!(size_of::<LogisticParameters<22>>(), 184,);
    }

    #[test]
    fn parameter_debug_redacts_numerical_weights_and_bias() {
        let parameters =
            LogisticParameters::try_new([12345.125, -98765.25], 54321.5)
                .unwrap();

        for diagnostic in
            [format!("{parameters:?}"), format!("{parameters:#?}")]
        {
            assert!(!diagnostic.contains("12345.125"));
            assert!(!diagnostic.contains("98765.25"));
            assert!(!diagnostic.contains("54321.5"));
        }
    }

    #[test]
    fn model_debug_preserves_identity_without_weights() {
        let model =
            lexical_logistic_regression([12345.125; 11], -98765.25, 0.5)
                .unwrap();

        let diagnostic = format!("{model:?}");

        assert!(diagnostic.contains("LogisticRegression"));
        assert!(!diagnostic.contains("12345.125"));
        assert!(!diagnostic.contains("98765.25"));
    }

    // ============================================================
    // Numerical Input Validation
    // ============================================================

    #[test]
    fn model_accepts_zero_features() {
        let model = lexical_fixture();

        assert!(model.validate_input(&[0.0; 11]).is_ok());
    }

    #[test]
    fn model_accepts_unit_features() {
        let model = lexical_fixture();

        assert!(model.validate_input(&[1.0; 11]).is_ok());
    }

    #[test]
    fn model_rejects_short_feature_vector() {
        let model = lexical_fixture();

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
    fn model_rejects_long_feature_vector() {
        let model = lexical_fixture();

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
    fn model_rejects_nonfinite_features_at_every_position() {
        let model = lexical_fixture();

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
        let model = lexical_fixture();

        for value in [
            -0.1,
            1.1,
            -f64::from_bits(1),
            f64::from_bits(1.0_f64.to_bits() + 1),
        ] {
            let mut features = [0.0; 11];

            features[4] = value;

            assert!(matches!(
                model.forward(&features),
                Err(InferenceError::InvalidInputValue { index: 4 })
            ));
        }
    }

    #[test]
    fn model_input_cardinality_precedes_value_validation() {
        let model = lexical_fixture();

        assert!(matches!(
            model.forward(&[f64::NAN]),
            Err(InferenceError::InvalidInputCount { .. })
        ));
    }

    #[test]
    fn model_accepts_signed_zero_features() {
        let model = lexical_fixture();

        assert_eq!(
            model.forward(&[-0.0; 11]).unwrap(),
            model.forward(&[0.0; 11]).unwrap(),
        );
    }

    // ============================================================
    // Semantic Representation Validation
    // ============================================================

    #[test]
    fn lexical_model_accepts_lexical_representation() {
        let model = lexical_fixture();

        assert!(
            model
                .forward_for_representation(
                    RepresentationKind::Lexical,
                    &[0.0; 11],
                )
                .is_ok()
        );
    }

    #[test]
    fn lexical_model_rejects_structural_representation() {
        let model = lexical_fixture();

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
    fn structural_model_rejects_lexical_representation() {
        let model =
            structural_logistic_regression([0.0; 11], 0.0, 0.5).unwrap();

        assert!(matches!(
            model.forward_for_representation(
                RepresentationKind::Lexical,
                &[0.0; 11],
            ),
            Err(InferenceError::RepresentationMismatch {
                expected: RepresentationKind::Structural,
                actual: RepresentationKind::Lexical,
            })
        ));
    }

    #[test]
    fn representation_validation_precedes_numerical_validation() {
        let model = lexical_fixture();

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
        let model = lexical_fixture();

        assert!(matches!(
            model.forward_for_representation(
                RepresentationKind::SequencePair,
                &[0.0; 11],
            ),
            Err(InferenceError::RepresentationMismatch { .. })
        ));
    }

    // ============================================================
    // Analytical Mathematical Fixtures
    // ============================================================

    #[test]
    fn zero_parameters_produce_half_score() {
        let model = lexical_logistic_regression([0.0; 11], 0.0, 0.5).unwrap();

        let output = model.forward(&[0.75; 11]).unwrap();

        assert_eq!(output.logit(), 0.0);
        assert_eq!(output.score_value(), 0.5);
        assert_eq!(output.class(), BinaryClass::Positive);
    }

    #[test]
    fn zero_features_produce_bias_as_logit() {
        let model = lexical_fixture();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), model.bias());

        assert_close(output.score_value(), 0.437_823_499_114_201_9);
    }

    #[test]
    fn positive_bias_produces_positive_prediction() {
        let model = lexical_logistic_regression([0.0; 11], 2.0, 0.5).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), 2.0);

        assert_close(output.score_value(), 0.880_797_077_977_882_3);

        assert!(output.is_positive());
    }

    #[test]
    fn negative_bias_produces_negative_prediction() {
        let model = lexical_logistic_regression([0.0; 11], -2.0, 0.5).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), -2.0);

        assert_close(output.score_value(), 0.119_202_922_022_117_55);

        assert!(output.is_negative());
    }

    #[test]
    fn mixed_weights_produce_analytical_logit() {
        let model = lexical_fixture();

        let mut features = [0.0; 11];

        features[0] = 0.5;
        features[1] = 0.25;
        features[2] = 1.0;

        let output = model.forward(&features).unwrap();

        // 2(0.5) - 1(0.25) + 0.5(1.0) - 0.25 = 1.

        assert_eq!(output.logit(), 1.0);

        assert_close(output.score_value(), 0.731_058_578_630_004_9);

        assert!(output.is_positive());
    }

    #[test]
    fn cancellation_produces_exact_zero_logit() {
        let mut weights = [0.0; 11];

        weights[0] = 2.0;
        weights[1] = -2.0;

        let model = lexical_logistic_regression(weights, 0.0, 0.5).unwrap();

        let output = model.forward(&[0.5; 11]).unwrap();

        assert_eq!(output.logit(), 0.0);
        assert_eq!(output.score_value(), 0.5);
        assert!(output.is_positive());
    }

    #[test]
    fn all_unit_weights_accumulate_every_feature() {
        let model = lexical_logistic_regression([1.0; 11], 0.0, 0.5).unwrap();

        assert_eq!(model.logit(&[1.0; 11]).unwrap(), 11.0,);
    }

    #[test]
    fn hybrid_model_accumulates_all_twenty_two_features() {
        let model = hybrid_logistic_regression([1.0; 22], 0.0, 0.5).unwrap();

        assert_eq!(model.logit(&[1.0; 22]).unwrap(), 22.0,);
    }

    #[test]
    fn bias_is_added_after_weighted_sum() {
        let mut weights = [0.0; 11];

        weights[0] = 1e16;
        weights[1] = -1e16;

        let model = lexical_logistic_regression(weights, 1.0, 0.5).unwrap();

        // Adding the bias before accumulation can lose it through
        // floating-point rounding.

        assert_eq!(model.logit(&[1.0; 11]).unwrap(), 1.0,);
    }

    #[test]
    fn accumulation_preserves_canonical_feature_order() {
        let mut weights = [0.0; 11];

        weights[0] = 1e16;
        weights[1] = 1.0;
        weights[2] = -1e16;

        let model = lexical_logistic_regression(weights, 0.0, 0.5).unwrap();

        // Sequential accumulation loses the middle unit term.

        assert_eq!(model.logit(&[1.0; 11]).unwrap(), 0.0,);
    }

    // ============================================================
    // Numerical Reference Fixtures
    // ============================================================

    #[test]
    fn bias_only_scores_match_analytical_reference_values() {
        let fixtures = [
            (-4.0, 0.017_986_209_962_091_56),
            (-2.0, 0.119_202_922_022_117_55),
            (-1.0, 0.268_941_421_369_995_1),
            (0.0, 0.5),
            (1.0, 0.731_058_578_630_004_9),
            (2.0, 0.880_797_077_977_882_3),
            (4.0, 0.982_013_790_037_908_5),
        ];

        for (bias, expected) in fixtures {
            let model =
                lexical_logistic_regression([0.0; 11], bias, 0.5).unwrap();

            let output = model.forward(&[0.0; 11]).unwrap();

            assert_eq!(output.logit(), bias);
            assert_close(output.score_value(), expected);
        }
    }

    #[test]
    fn every_lexical_weight_has_correct_feature_address() {
        for index in 0..11 {
            let mut weights = [0.0; 11];
            let mut features = [0.0; 11];

            weights[index] = 2.0;
            features[index] = 0.25;

            let model = lexical_logistic_regression(weights, 0.0, 0.5).unwrap();

            assert_eq!(model.logit(&features).unwrap(), 0.5);
        }
    }

    #[test]
    fn every_hybrid_weight_has_correct_feature_address() {
        for index in 0..22 {
            let mut weights = [0.0; 22];
            let mut features = [0.0; 22];

            weights[index] = -4.0;
            features[index] = 0.5;

            let model = hybrid_logistic_regression(weights, 0.0, 0.5).unwrap();

            assert_eq!(model.logit(&features).unwrap(), -2.0);
        }
    }

    #[test]
    fn hybrid_feature_halves_are_not_interchanged() {
        let mut weights = [0.0; 22];
        let mut features = [0.0; 22];

        weights[..11].fill(1.0);
        weights[11..].fill(-2.0);

        features[..11].fill(1.0);
        features[11..].fill(0.25);

        let model = hybrid_logistic_regression(weights, 0.0, 0.5).unwrap();

        // Lexical contribution: 11.
        // Structural contribution: -5.5.

        assert_eq!(model.logit(&features).unwrap(), 5.5);
    }

    // ============================================================
    // Numerical Failure Detection
    // ============================================================

    #[test]
    fn finite_parameters_can_trigger_accumulation_overflow() {
        let model =
            lexical_logistic_regression([f64::MAX; 11], 0.0, 0.5).unwrap();

        assert!(matches!(
            model.forward(&[1.0; 11]),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::LogisticWeightedSum,
                index: Some(1),
            })
        ));
    }

    #[test]
    fn negative_accumulation_overflow_is_rejected() {
        let model =
            lexical_logistic_regression([f64::MIN; 11], 0.0, 0.5).unwrap();

        assert!(matches!(
            model.forward(&[1.0; 11]),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::LogisticWeightedSum,
                index: Some(1),
            })
        ));
    }

    #[test]
    fn scalar_bias_addition_overflow_is_rejected() {
        let mut weights = [0.0; 11];

        weights[0] = f64::MAX;

        let model =
            lexical_logistic_regression(weights, f64::MAX, 0.5).unwrap();

        assert!(matches!(
            model.forward(&[1.0; 11]),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::LogisticWeightedSum,
                index: None,
            })
        ));
    }

    #[test]
    fn overflowing_logit_is_not_silently_saturated() {
        let model =
            lexical_logistic_regression([f64::MAX; 11], 0.0, 0.5).unwrap();

        assert!(model.score(&[1.0; 11]).is_err());
        assert!(model.predict(&[1.0; 11]).is_err());
        assert!(model.classify(&[1.0; 11]).is_err());
    }

    #[test]
    fn maximum_finite_logit_is_valid() {
        let model =
            lexical_logistic_regression([0.0; 11], f64::MAX, 0.5).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), f64::MAX);
        assert_eq!(output.score_value(), 1.0);
        assert!(output.is_positive());
    }

    #[test]
    fn minimum_finite_logit_is_valid() {
        let model =
            lexical_logistic_regression([0.0; 11], f64::MIN, 0.5).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), f64::MIN);
        assert_eq!(output.score_value(), 0.0);
        assert!(output.is_negative());
    }

    #[test]
    fn extreme_finite_weights_accept_zero_features() {
        let model =
            lexical_logistic_regression([f64::MAX; 11], 0.0, 0.5).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.logit(), 0.0);
        assert_eq!(output.score_value(), 0.5);
    }

    #[test]
    fn stable_sigmoid_preserves_negative_subnormal_score() {
        let model =
            lexical_logistic_regression([0.0; 11], -710.0, 0.5).unwrap();

        let score = model.score(&[0.0; 11]).unwrap().value();

        assert!(score > 0.0);
        assert!(score < f64::MIN_POSITIVE);
    }

    // ============================================================
    // Classification Contract
    // ============================================================

    #[test]
    fn equality_with_threshold_is_positive() {
        let model = lexical_logistic_regression([0.0; 11], 0.0, 0.5).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.score_value(), 0.5);
        assert_eq!(output.class_id(), 1);
        assert!(output.prediction().is_on_boundary());
    }

    #[test]
    fn score_below_threshold_is_negative() {
        let model = lexical_logistic_regression([0.0; 11], 0.0, 0.75).unwrap();

        assert_eq!(model.classify(&[0.0; 11]).unwrap(), BinaryClass::Negative,);
    }

    #[test]
    fn zero_threshold_accepts_saturated_zero_score() {
        let model =
            lexical_logistic_regression([0.0; 11], -1000.0, 0.0).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.score_value(), 0.0);
        assert!(output.is_positive());
    }

    #[test]
    fn unit_threshold_accepts_saturated_unit_score() {
        let model =
            lexical_logistic_regression([0.0; 11], 1000.0, 1.0).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.score_value(), 1.0);
        assert!(output.is_positive());
    }

    #[test]
    fn unit_threshold_rejects_interior_score() {
        let model = lexical_logistic_regression([0.0; 11], 0.0, 1.0).unwrap();

        assert_eq!(model.classify(&[0.0; 11]).unwrap(), BinaryClass::Negative,);
    }

    // ============================================================
    // Forward Output and Prediction Integration
    // ============================================================

    #[test]
    fn forward_output_preserves_experimental_identity() {
        let model = lexical_fixture();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.experiment(), model.experiment());

        assert_eq!(
            output.prediction().representation(),
            RepresentationKind::Lexical,
        );

        assert_eq!(
            output.prediction().model_family(),
            ModelFamily::LogisticRegression,
        );
    }

    #[test]
    fn forward_output_preserves_model_threshold() {
        let model = lexical_fixture();

        let output = model.forward(&[0.0; 11]).unwrap();

        assert_eq!(output.threshold(), model.threshold());
    }

    #[test]
    fn forward_output_matches_independent_public_operations() {
        let model = lexical_fixture();
        let features = [0.5; 11];

        let output = model.forward(&features).unwrap();

        assert_eq!(output.logit(), model.logit(&features).unwrap(),);

        assert_eq!(output.score(), model.score(&features).unwrap(),);

        assert_eq!(output.prediction(), model.predict(&features).unwrap(),);

        assert_eq!(output.class(), model.classify(&features).unwrap(),);
    }

    #[test]
    fn fixed_array_and_slice_operations_agree() {
        let model = lexical_fixture();
        let features = [0.375; 11];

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
        let model = lexical_fixture();

        let output = model.forward(&[0.0; 11]).unwrap();

        let prediction = Prediction::from(output);

        assert_eq!(prediction, output.prediction());
    }

    #[test]
    fn forward_output_components_preserve_values() {
        let model = lexical_fixture();

        let output = model.forward(&[0.25; 11]).unwrap();

        let (logit, prediction) = output.into_parts();

        assert_eq!(logit, output.logit());
        assert_eq!(prediction, output.prediction());
    }

    #[test]
    fn forward_output_display_contains_logit_and_score() {
        let model = lexical_logistic_regression([0.0; 11], 0.0, 0.5).unwrap();

        let output = model.forward(&[0.0; 11]).unwrap();

        let diagnostic = output.to_string();

        assert!(diagnostic.contains("logit=0"));
        assert!(diagnostic.contains("score=0.5"));
        assert!(diagnostic.contains("threshold=0.5"));
        assert!(diagnostic.contains("class=positive"));
    }

    // ============================================================
    // Threshold Replacement
    // ============================================================

    #[test]
    fn threshold_replacement_preserves_model_parameters() {
        let original = lexical_fixture();

        let modified = original.clone().with_threshold(DecisionThreshold::MAX);

        assert_eq!(modified.parameters(), original.parameters(),);

        assert_eq!(modified.experiment(), original.experiment(),);

        assert_eq!(modified.threshold(), DecisionThreshold::MAX,);
    }

    #[test]
    fn threshold_replacement_preserves_logit_and_score() {
        let original = lexical_fixture();

        let modified = original.clone().try_with_threshold(1.0).unwrap();

        let features = [0.5; 11];

        let first = original.forward(&features).unwrap();
        let second = modified.forward(&features).unwrap();

        assert_eq!(first.logit(), second.logit());
        assert_eq!(first.score(), second.score());
    }

    #[test]
    fn threshold_replacement_can_change_classification() {
        let original =
            lexical_logistic_regression([0.0; 11], 0.0, 0.5).unwrap();

        let modified = original.clone().try_with_threshold(0.75).unwrap();

        assert!(original.predict(&[0.0; 11]).unwrap().is_positive());

        assert!(modified.predict(&[0.0; 11]).unwrap().is_negative());
    }

    #[test]
    fn threshold_replacement_rejects_invalid_values() {
        let model = lexical_fixture();

        assert!(matches!(
            model.try_with_threshold(f64::NAN),
            Err(InferenceError::InvalidThreshold)
        ));
    }

    // ============================================================
    // Mathematical Properties
    // ============================================================

    #[test]
    fn increasing_positive_weight_feature_increases_score() {
        let mut weights = [0.0; 11];

        weights[0] = 2.0;

        let model = lexical_logistic_regression(weights, 0.0, 0.5).unwrap();

        let mut previous = 0.0;

        for step in 0..=1000 {
            let mut features = [0.0; 11];

            features[0] = f64::from(step) / 1000.0;

            let score = model.score(&features).unwrap().value();

            assert!(score >= previous);

            previous = score;
        }
    }

    #[test]
    fn increasing_negative_weight_feature_decreases_score() {
        let mut weights = [0.0; 11];

        weights[0] = -2.0;

        let model = lexical_logistic_regression(weights, 0.0, 0.5).unwrap();

        let mut previous = 1.0;

        for step in 0..=1000 {
            let mut features = [0.0; 11];

            features[0] = f64::from(step) / 1000.0;

            let score = model.score(&features).unwrap().value();

            assert!(score <= previous);

            previous = score;
        }
    }

    #[test]
    fn zero_weight_features_do_not_change_prediction() {
        let model = lexical_logistic_regression([0.0; 11], 0.75, 0.5).unwrap();

        let expected = model.forward(&[0.0; 11]).unwrap();

        for step in 0..=1000 {
            let value = f64::from(step) / 1000.0;

            assert_eq!(model.forward(&[value; 11]).unwrap(), expected,);
        }
    }

    #[test]
    fn negated_parameters_produce_complementary_scores() {
        let weights =
            [1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0, 9.0, -10.0, 11.0];

        let first = lexical_logistic_regression(weights, 0.5, 0.5).unwrap();

        let second = lexical_logistic_regression(
            weights.map(|weight| -weight),
            -0.5,
            0.5,
        )
        .unwrap();

        let features = [0.25; 11];

        let first_output = first.forward(&features).unwrap();
        let second_output = second.forward(&features).unwrap();

        assert_eq!(first_output.logit(), -second_output.logit(),);

        assert_close(
            first_output.score_value() + second_output.score_value(),
            1.0,
        );
    }

    // ============================================================
    // Feature Independence
    // ============================================================

    #[test]
    fn raw_lexical_inference_does_not_require_extraction_route() {
        let model = lexical_fixture();

        assert!(model.forward(&[0.5; 11]).is_ok());
    }

    #[test]
    fn raw_structural_inference_does_not_require_extraction_route() {
        let model =
            structural_logistic_regression([0.0; 11], 0.0, 0.5).unwrap();

        assert!(model.forward(&[0.5; 11]).is_ok());
    }

    #[test]
    fn raw_hybrid_inference_does_not_require_extraction_route() {
        let model = hybrid_logistic_regression([0.0; 22], 0.0, 0.5).unwrap();

        assert!(model.forward(&[0.5; 22]).is_ok());
    }

    #[test]
    fn representation_route_availability_matches_schema() {
        let model = lexical_fixture();

        assert_eq!(
            model.validate_representation_route().is_ok(),
            model.is_representation_enabled(),
        );

        assert_eq!(
            model.is_representation_enabled(),
            model.representation().is_enabled(),
        );
    }

    // ============================================================
    // Canonical Representation Integration
    // ============================================================

    #[cfg(feature = "lexical")]
    #[test]
    fn canonical_lexical_input_matches_raw_inference() {
        let model = lexical_fixture();
        let features = [0.5; 11];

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
            model.predict_input(&input).unwrap(),
            model.predict(&features).unwrap(),
        );
    }

    #[cfg(feature = "structural")]
    #[test]
    fn canonical_structural_input_matches_raw_inference() {
        let model =
            structural_logistic_regression([0.25; 11], 0.0, 0.5).unwrap();

        let features = [0.5; 11];

        let input = aivora_representation::ModelInput::try_from_features(
            RepresentationKind::Structural,
            &features,
        )
        .unwrap();

        assert_eq!(
            model.forward_input(&input).unwrap(),
            model.forward(&features).unwrap(),
        );
    }

    #[cfg(feature = "hybrid")]
    #[test]
    fn canonical_hybrid_input_matches_raw_inference() {
        let model = hybrid_logistic_regression([0.25; 22], 0.0, 0.5).unwrap();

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
        let model = lexical_fixture();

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

    #[cfg(feature = "lexical")]
    #[test]
    fn typed_lexical_input_is_rejected_by_hybrid_model() {
        let model = hybrid_logistic_regression([0.0; 22], 0.0, 0.5).unwrap();

        let input = aivora_representation::ModelInput::try_from_features(
            RepresentationKind::Lexical,
            &[0.5; 11],
        )
        .unwrap();

        assert!(matches!(
            model.forward_input(&input),
            Err(InferenceError::RepresentationMismatch {
                expected: RepresentationKind::Hybrid,
                actual: RepresentationKind::Lexical,
            })
        ));
    }

    // ============================================================
    // Numerical Parity Metadata
    // ============================================================

    #[test]
    fn logistic_parity_tolerance_matches_canonical_schema() {
        let model = lexical_fixture();

        assert_eq!(model.parity_tolerance(), 1e-8);

        assert_eq!(
            model.schema().parity_tolerance(),
            Some(model.parity_tolerance()),
        );
    }

    #[test]
    fn analytical_prediction_matches_reference_fixture() {
        let mut weights = [0.0; 11];
        let mut features = [0.0; 11];

        weights[0] = 4.0;
        features[0] = 0.5;

        let model = lexical_logistic_regression(weights, 0.0, 0.5).unwrap();

        let output = model.forward(&features).unwrap();

        let reference = Prediction::try_new(
            ExperimentId::E01,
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
    fn model_supports_thread_safe_immutable_ownership() {
        fn assert_type<T: Send + Sync>() {}

        assert_type::<LogisticRegression<11>>();
        assert_type::<LogisticRegression<22>>();
        assert_type::<LogisticParameters<11>>();
        assert_type::<LogisticOutput>();
    }

    #[test]
    fn repeated_inference_preserves_numerical_bits() {
        let model = lexical_fixture();
        let features = [0.375; 11];

        let expected = model.forward(&features).unwrap();

        for _ in 0..1000 {
            let actual = model.forward(&features).unwrap();

            assert_eq!(actual.logit().to_bits(), expected.logit().to_bits(),);

            assert_eq!(actual.score().to_bits(), expected.score().to_bits(),);

            assert_eq!(actual.class(), expected.class(),);
        }
    }

    #[test]
    fn cloned_model_preserves_predictions() {
        let model = lexical_fixture();
        let cloned = model.clone();

        let features = [0.625; 11];

        assert_eq!(
            model.forward(&features).unwrap(),
            cloned.forward(&features).unwrap(),
        );
    }

    #[test]
    fn concurrent_inference_preserves_numerical_results() {
        let model = std::sync::Arc::new(lexical_fixture());

        let features = [0.375; 11];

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
