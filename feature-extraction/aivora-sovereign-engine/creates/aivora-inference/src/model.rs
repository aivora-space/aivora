//! Unified native model execution and numerical dispatch.
//!
//! This module provides a common execution interface for the
//! canonical machine learning experiments of the Aivora
//! Sovereign Engine.
//!
//! # Architectural Responsibility
//!
//! The unified model layer coordinates model ownership,
//! representation validation, numerical dispatch and prediction
//! construction.
//!
//! Mathematical operations remain implemented exclusively by
//! their corresponding native model modules.
//!
//! # Supported Models
//!
//! - Logistic regression.
//! - Gradient boosting.
//! - Multilayer perceptron.
//! - Siamese convolutional neural network.
//!
//! Each mathematical model family is independently controlled
//! through its corresponding Cargo feature.
//!
//! # Representation Integrity
//!
//! Handcrafted lexical and structural representations remain
//! semantically distinct even when their numerical dimensions
//! are identical.
//!
//! Raw numerical inference requires an explicit representation
//! identity.
//!
//! Canonical typed inference obtains representation identity
//! directly from the validated upstream model input.
//!
//! Sequence-based inference preserves vocabulary identity and
//! convolution-window validity through the native CNN interface.
//!
//! # Numerical Integrity
//!
//! Double-precision models retain their original f64 logits.
//!
//! Single-precision neural models retain their original f32
//! logits without introducing additional numerical operations.
//!
//! Classification scores and thresholds follow the canonical
//! prediction contract.
//!
//! # Ownership
//!
//! The unified model owns exactly one validated native model.
//!
//! Concrete models are boxed to prevent the largest supported
//! architecture from determining the inline storage size of
//! every unified model instance.
//!
//! Model ownership construction may allocate memory.
//!
//! Ordinary inference introduces no additional heap allocation.
//!
//! # Architectural Boundaries
//!
//! This module does not train models, fit parameters, optimize
//! thresholds, extract source-code representations, serialize
//! model artifacts or perform experimental evaluation.
//!
//! Prediction scores are not necessarily calibrated
//! probabilities.
//!
//! Binary classifications do not independently establish
//! plagiarism, authorship or semantic equivalence.

use std::fmt;

use crate::error::{InferenceError, InferenceResult};

use crate::prediction::{
    BinaryClass, DecisionThreshold, Prediction, PredictionScore,
};

use crate::schema::{
    ExperimentId, ExperimentSchema, F64_BYTES, ModelFamily, NumericPrecision,
    RepresentationKind, validate_representation_enabled,
};

use crate::parameters::checked_resource_add;

use crate::error::ResourceKind;

#[cfg(feature = "logistic")]
use crate::logistic::LogisticRegression;

#[cfg(feature = "boosting")]
use crate::boosting::GradientBoosting;

#[cfg(feature = "mlp")]
use crate::mlp::MultilayerPerceptron;

#[cfg(feature = "cnn")]
use crate::cnn::SiameseCnn;

#[cfg(feature = "cnn")]
use aivora_representation::sequence::EncodedPair;

#[cfg(feature = "cnn")]
use aivora_representation::vocabulary::VocabularyDigest;

#[cfg(any(
    feature = "lexical",
    feature = "structural",
    feature = "hybrid",
    feature = "cnn",
))]
use aivora_representation::ModelInput;

// ================================================================
// AIVORA AI
// Sovereign Engine / Research Division
//
// Unified Native Model Interface
// ================================================================

// ================================================================
// Native Numerical Precision
// ================================================================

/// Native raw classification score.
///
/// Preserves the original numerical precision of the underlying
/// mathematical model.
///
/// Logistic regression and gradient boosting use f64 logits.
///
/// Multilayer perceptrons and Siamese CNNs use f32 logits.
///
/// Public variants can represent arbitrary floating-point values.
/// Only logits produced through validated [`ModelOutput`]
/// instances are guaranteed to be finite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NativeLogit {
    /// Double-precision raw classification score.
    F64(f64),

    /// Single-precision raw classification score.
    F32(f32),
}

impl NativeLogit {
    /// Returns the native numerical precision.
    #[must_use]
    pub const fn precision(self) -> NumericPrecision {
        match self {
            Self::F64(_) => NumericPrecision::F64,
            Self::F32(_) => NumericPrecision::F32,
        }
    }

    /// Returns whether this logit uses double precision.
    #[must_use]
    pub const fn is_f64(self) -> bool {
        matches!(self, Self::F64(_))
    }

    /// Returns whether this logit uses single precision.
    #[must_use]
    pub const fn is_f32(self) -> bool {
        matches!(self, Self::F32(_))
    }

    /// Returns the numerical value as f64.
    ///
    /// Single-precision values are widened exactly.
    ///
    /// No classification or activation is performed.
    #[must_use]
    pub fn value(self) -> f64 {
        match self {
            Self::F64(value) => value,
            Self::F32(value) => f64::from(value),
        }
    }

    /// Returns the original double-precision value when present.
    ///
    /// Single-precision logits return `None`.
    #[must_use]
    pub const fn as_f64(self) -> Option<f64> {
        match self {
            Self::F64(value) => Some(value),
            Self::F32(_) => None,
        }
    }

    /// Returns the original single-precision value when present.
    ///
    /// Double-precision logits return `None`.
    #[must_use]
    pub const fn as_f32(self) -> Option<f32> {
        match self {
            Self::F64(_) => None,
            Self::F32(value) => Some(value),
        }
    }

    /// Returns whether the represented value is finite.
    #[must_use]
    pub fn is_finite(self) -> bool {
        match self {
            Self::F64(value) => value.is_finite(),
            Self::F32(value) => value.is_finite(),
        }
    }

    /// Returns the number of bytes in the native numerical value.
    ///
    /// Excludes enumeration discriminants and native alignment.
    #[must_use]
    pub const fn payload_bytes(self) -> usize {
        match self {
            Self::F64(_) => size_of::<f64>(),
            Self::F32(_) => size_of::<f32>(),
        }
    }
}

impl fmt::Display for NativeLogit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F64(value) => write!(f, "{value}"),
            Self::F32(value) => write!(f, "{value}"),
        }
    }
}

// ================================================================
// Unified Forward Output
// ================================================================

/// Complete validated result of native model inference.
///
/// Preserves the original mathematical model's raw logit and
/// validated prediction without recalculating either value.
///
/// Construction is restricted to validated native model outputs.
///
/// The original numerical precision is retained through
/// [`NativeLogit`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ModelOutput {
    logit: NativeLogit,
    prediction: Prediction,
}

impl ModelOutput {
    /// Returns the original native numerical logit.
    #[must_use]
    pub const fn native_logit(self) -> NativeLogit {
        self.logit
    }

    /// Returns the raw classification score as f64.
    ///
    /// Single-precision logits are widened exactly.
    #[must_use]
    pub fn logit(self) -> f64 {
        self.logit.value()
    }

    /// Returns the native numerical logit precision.
    #[must_use]
    pub const fn logit_precision(self) -> NumericPrecision {
        self.logit.precision()
    }

    /// Returns the complete validated prediction.
    #[must_use]
    pub const fn prediction(self) -> Prediction {
        self.prediction
    }

    /// Returns the validated classification score.
    #[must_use]
    pub const fn score(self) -> PredictionScore {
        self.prediction.score()
    }

    /// Returns the numerical classification score.
    #[must_use]
    pub const fn score_value(self) -> f64 {
        self.prediction.score_value()
    }

    /// Returns the canonical experiment identity.
    #[must_use]
    pub const fn experiment(self) -> ExperimentId {
        self.prediction.experiment()
    }

    /// Returns the canonical experiment schema.
    #[must_use]
    pub const fn schema(self) -> ExperimentSchema {
        ExperimentSchema::new(self.experiment())
    }

    /// Returns the mathematical model family.
    #[must_use]
    pub fn model_family(self) -> ModelFamily {
        self.prediction.model_family()
    }

    /// Returns the canonical input representation.
    #[must_use]
    pub fn representation(self) -> RepresentationKind {
        self.prediction.representation()
    }

    /// Returns the applied classification threshold.
    #[must_use]
    pub const fn threshold(self) -> DecisionThreshold {
        self.prediction.threshold()
    }

    /// Returns the numerical classification threshold.
    #[must_use]
    pub const fn threshold_value(self) -> f64 {
        self.threshold().value()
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

    /// Returns the signed distance between score and threshold.
    #[must_use]
    pub fn signed_margin(self) -> f64 {
        self.prediction.signed_margin()
    }

    /// Returns the absolute distance from the decision boundary.
    #[must_use]
    pub fn absolute_margin(self) -> f64 {
        self.prediction.absolute_margin()
    }

    /// Returns whether the score equals the decision threshold.
    #[must_use]
    pub fn is_on_boundary(self) -> bool {
        self.prediction.is_on_boundary()
    }

    /// Returns the canonical model parity tolerance.
    #[must_use]
    pub fn parity_tolerance(self) -> Option<f64> {
        self.schema().parity_tolerance()
    }

    /// Consumes the result and returns its validated components.
    #[must_use]
    pub const fn into_parts(self) -> (NativeLogit, Prediction) {
        (self.logit, self.prediction)
    }
}

impl From<ModelOutput> for Prediction {
    fn from(output: ModelOutput) -> Self {
        output.prediction()
    }
}

impl fmt::Display for ModelOutput {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: logit={}, score={}, threshold={}, class={}",
            self.experiment(),
            self.native_logit(),
            self.score(),
            self.threshold(),
            self.class(),
        )
    }
}

// ================================================================
// Validated Native Output Conversions
// ================================================================

#[cfg(feature = "logistic")]
impl From<crate::logistic::LogisticOutput> for ModelOutput {
    fn from(output: crate::logistic::LogisticOutput) -> Self {
        Self {
            logit: NativeLogit::F64(output.logit()),
            prediction: output.prediction(),
        }
    }
}

#[cfg(feature = "boosting")]
impl From<crate::boosting::BoostingOutput> for ModelOutput {
    fn from(output: crate::boosting::BoostingOutput) -> Self {
        Self {
            logit: NativeLogit::F64(output.logit()),
            prediction: output.prediction(),
        }
    }
}

#[cfg(feature = "mlp")]
impl From<crate::mlp::MlpOutput> for ModelOutput {
    fn from(output: crate::mlp::MlpOutput) -> Self {
        Self {
            logit: NativeLogit::F32(output.logit()),
            prediction: output.prediction(),
        }
    }
}

#[cfg(feature = "cnn")]
impl From<crate::cnn::CnnOutput> for ModelOutput {
    fn from(output: crate::cnn::CnnOutput) -> Self {
        Self {
            logit: NativeLogit::F32(output.logit()),
            prediction: output.prediction(),
        }
    }
}

// ================================================================
// Unified Borrowed Input
// ================================================================

/// Borrowed numerical input for unified model inference.
///
/// This enumeration distinguishes handcrafted numerical
/// features from validated encoded token sequences.
///
/// Input construction does not independently validate
/// handcrafted numerical values.
///
/// Validation occurs during model execution.
///
/// Encoded token pairs retain the invariants established by
/// the canonical sequence representation.
#[derive(Clone, Copy)]
#[non_exhaustive]
pub enum InferenceInput<'a> {
    /// Handcrafted numerical representation.
    Features {
        /// Explicit semantic representation identity.
        representation: RepresentationKind,

        /// Borrowed canonical double-precision features.
        values: &'a [f64],
    },

    /// Canonical encoded token-sequence pair.
    #[cfg(feature = "cnn")]
    SequencePair(&'a EncodedPair),
}

impl<'a> InferenceInput<'a> {
    /// Constructs a borrowed handcrafted numerical input.
    ///
    /// Semantic compatibility, cardinality and numerical
    /// validity are checked during model execution.
    #[must_use]
    pub const fn features(
        representation: RepresentationKind,
        values: &'a [f64],
    ) -> Self {
        Self::Features {
            representation,
            values,
        }
    }

    /// Constructs a borrowed canonical encoded pair input.
    #[cfg(feature = "cnn")]
    #[must_use]
    pub const fn sequence_pair(pair: &'a EncodedPair) -> Self {
        Self::SequencePair(pair)
    }

    /// Returns the declared semantic representation identity.
    #[must_use]
    pub const fn representation(self) -> RepresentationKind {
        match self {
            Self::Features { representation, .. } => representation,

            #[cfg(feature = "cnn")]
            Self::SequencePair(_) => RepresentationKind::SequencePair,
        }
    }

    /// Returns whether this input contains numerical features.
    #[must_use]
    pub const fn is_features(self) -> bool {
        matches!(self, Self::Features { .. })
    }

    /// Returns whether this input contains a token-sequence pair.
    #[must_use]
    pub const fn is_sequence_pair(self) -> bool {
        !self.is_features()
    }

    /// Returns the borrowed numerical feature slice when present.
    #[must_use]
    pub const fn as_features(self) -> Option<&'a [f64]> {
        match self {
            Self::Features { values, .. } => Some(values),

            #[cfg(feature = "cnn")]
            Self::SequencePair(_) => None,
        }
    }

    /// Returns the borrowed encoded token pair when present.
    #[cfg(feature = "cnn")]
    #[must_use]
    pub const fn as_sequence_pair(self) -> Option<&'a EncodedPair> {
        match self {
            Self::Features { .. } => None,
            Self::SequencePair(pair) => Some(pair),
        }
    }

    /// Returns the numerical feature count when applicable.
    #[must_use]
    pub const fn feature_count(self) -> Option<usize> {
        match self {
            Self::Features { values, .. } => Some(values.len()),

            #[cfg(feature = "cnn")]
            Self::SequencePair(_) => None,
        }
    }
}

impl fmt::Debug for InferenceInput<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("InferenceInput")
            .field("representation", &self.representation())
            .field("feature_count", &self.feature_count())
            .finish_non_exhaustive()
    }
}

// ================================================================
// Canonical Typed Input Conversion
// ================================================================

#[cfg(any(
    feature = "lexical",
    feature = "structural",
    feature = "hybrid",
    feature = "cnn",
))]
impl<'a> TryFrom<&'a ModelInput> for InferenceInput<'a> {
    type Error = InferenceError;

    fn try_from(input: &'a ModelInput) -> InferenceResult<Self> {
        if let Some(features) = input.as_features() {
            return Ok(Self::features(input.kind(), features));
        }

        #[cfg(feature = "cnn")]
        if let Some(pair) = input.as_sequence_pair() {
            return Ok(Self::sequence_pair(pair));
        }

        // This branch also handles upstream representation
        // variants enabled through Cargo feature unification
        // but unavailable through the local inference interface.

        Err(InferenceError::DisabledRepresentation {
            representation: input.kind(),
        })
    }
}

// ================================================================
// Unified Model Ownership
// ================================================================

/// Owned validated native inference model.
///
/// The enumeration contains only mathematical model families
/// enabled through Cargo features.
///
/// Eleven-dimensional lexical and structural models share
/// storage types but retain their independent canonical
/// experiment identities.
///
/// Twenty-two-dimensional hybrid models use independent
/// const-generic specializations.
///
/// Concrete model boxing prevents large neural parameter
/// collections from inflating the inline storage of every
/// unified model.
///
/// No mutable parameter access is exposed by this interface.
#[derive(Debug, PartialEq)]
#[non_exhaustive]
pub enum InferenceModel {
    /// Eleven-dimensional logistic regression.
    ///
    /// Supports E01 and E04.
    #[cfg(feature = "logistic")]
    Logistic11(Box<LogisticRegression<11>>),

    /// Twenty-two-dimensional logistic regression.
    ///
    /// Supports E07.
    #[cfg(feature = "logistic")]
    Logistic22(Box<LogisticRegression<22>>),

    /// Eleven-dimensional gradient boosting.
    ///
    /// Supports E02 and E05.
    #[cfg(feature = "boosting")]
    Boosting11(Box<GradientBoosting<11>>),

    /// Twenty-two-dimensional gradient boosting.
    ///
    /// Supports E08.
    #[cfg(feature = "boosting")]
    Boosting22(Box<GradientBoosting<22>>),

    /// Eleven-dimensional multilayer perceptron.
    ///
    /// Supports E03 and E06.
    #[cfg(feature = "mlp")]
    Mlp11(Box<MultilayerPerceptron<11>>),

    /// Twenty-two-dimensional multilayer perceptron.
    ///
    /// Supports E09.
    #[cfg(feature = "mlp")]
    Mlp22(Box<MultilayerPerceptron<22>>),

    /// Canonical shared-encoder Siamese CNN.
    ///
    /// Supports E10.
    #[cfg(feature = "cnn")]
    Cnn(Box<SiameseCnn>),
}

// ================================================================
// Internal Exhaustive Model Dispatch
// ================================================================

// This internal macro centralizes model-family dispatch for
// operations implemented consistently by every native model.
//
// Feature conditions are maintained at each match arm.
//
// No model operation is dynamically looked up, and no trait
// object or runtime registry is required.

macro_rules! dispatch_model {
    ($model:expr, $method:ident $(, $argument:expr)* $(,)?) => {
        match $model {
            #[cfg(feature = "logistic")]
            InferenceModel::Logistic11(model) => {
                model.$method($($argument),*)
            }

            #[cfg(feature = "logistic")]
            InferenceModel::Logistic22(model) => {
                model.$method($($argument),*)
            }

            #[cfg(feature = "boosting")]
            InferenceModel::Boosting11(model) => {
                model.$method($($argument),*)
            }

            #[cfg(feature = "boosting")]
            InferenceModel::Boosting22(model) => {
                model.$method($($argument),*)
            }

            #[cfg(feature = "mlp")]
            InferenceModel::Mlp11(model) => {
                model.$method($($argument),*)
            }

            #[cfg(feature = "mlp")]
            InferenceModel::Mlp22(model) => {
                model.$method($($argument),*)
            }

            #[cfg(feature = "cnn")]
            InferenceModel::Cnn(model) => {
                model.$method($($argument),*)
            }
        }
    };
}

// ================================================================
// Unified Model Metadata
// ================================================================

impl InferenceModel {
    /// Returns the canonical experiment identity.
    #[must_use]
    pub fn experiment(&self) -> ExperimentId {
        dispatch_model!(self, experiment)
    }

    /// Returns the canonical experiment schema.
    #[must_use]
    pub fn schema(&self) -> ExperimentSchema {
        ExperimentSchema::new(self.experiment())
    }

    /// Returns the underlying mathematical model family.
    #[must_use]
    pub fn model_family(&self) -> ModelFamily {
        dispatch_model!(self, model_family)
    }

    /// Returns the required semantic input representation.
    #[must_use]
    pub fn representation(&self) -> RepresentationKind {
        dispatch_model!(self, representation)
    }

    /// Returns the required handcrafted numerical dimension.
    ///
    /// Sequence-based architectures return `None`.
    #[must_use]
    pub fn feature_count(&self) -> Option<usize> {
        self.schema().feature_count()
    }

    /// Returns the original numerical parameter precision.
    #[must_use]
    pub fn parameter_precision(&self) -> Option<NumericPrecision> {
        self.schema().parameter_precision()
    }

    /// Returns the native numerical score precision.
    #[must_use]
    pub fn score_precision(&self) -> Option<NumericPrecision> {
        self.schema().score_precision()
    }

    /// Returns the canonical numerical parity tolerance.
    #[must_use]
    pub fn parity_tolerance(&self) -> Option<f64> {
        self.schema().parity_tolerance()
    }

    /// Returns whether the model requires handcrafted features.
    #[must_use]
    pub fn requires_features(&self) -> bool {
        self.feature_count().is_some()
    }

    /// Returns whether the model requires encoded sequences.
    #[must_use]
    pub fn requires_sequence_pair(&self) -> bool {
        self.representation() == RepresentationKind::SequencePair
    }

    /// Returns whether the model requires vocabulary identity.
    #[must_use]
    pub fn requires_vocabulary(&self) -> bool {
        self.schema().requires_vocabulary()
    }

    /// Returns whether the model has variable parameter dimensions.
    #[must_use]
    pub fn has_variable_parameters(&self) -> bool {
        self.schema().has_variable_parameters()
    }

    /// Returns whether the mathematical model is enabled.
    ///
    /// Owned model variants are available by construction.
    #[must_use]
    pub fn is_model_enabled(&self) -> bool {
        self.schema().is_model_enabled()
    }

    /// Returns whether the required source representation
    /// route is enabled.
    ///
    /// Raw handcrafted numerical execution does not require
    /// the corresponding source extraction route.
    #[must_use]
    pub fn is_representation_enabled(&self) -> bool {
        self.schema().is_representation_enabled()
    }

    /// Returns whether the complete experimental configuration
    /// is enabled.
    #[must_use]
    pub fn is_experiment_enabled(&self) -> bool {
        self.schema().is_enabled()
    }
}

// ================================================================
// Numerical Model Metadata
// ================================================================

impl InferenceModel {
    /// Returns the actual number of numerical model parameters.
    ///
    /// Unlike fixed architectural metadata, this includes the
    /// actual fitted parameter count for boosting ensembles.
    ///
    /// Decision thresholds and integer tree topology are
    /// excluded.
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        dispatch_model!(self, parameter_count)
    }

    /// Returns the raw floating-point parameter payload size.
    ///
    /// Excludes integer tree topology, vocabulary contents,
    /// vocabulary identity, thresholds and artifact metadata.
    ///
    /// This value is not the complete native memory footprint
    /// or serialized artifact size.
    #[must_use]
    pub fn parameter_payload_bytes(&self) -> usize {
        dispatch_model!(self, parameter_payload_bytes)
    }

    /// Returns the numerical payload including the threshold.
    ///
    /// Every decision threshold uses f64 storage.
    ///
    /// # Errors
    ///
    /// Returns a resource size-overflow error.
    pub fn numerical_payload_bytes(&self) -> InferenceResult<usize> {
        checked_resource_add(
            ResourceKind::ParameterBytes,
            self.parameter_payload_bytes(),
            F64_BYTES,
        )
    }

    /// Returns the validated classification threshold.
    #[must_use]
    pub fn threshold(&self) -> DecisionThreshold {
        dispatch_model!(self, threshold)
    }

    /// Returns the numerical classification threshold.
    #[must_use]
    pub fn threshold_value(&self) -> f64 {
        self.threshold().value()
    }

    /// Returns the expected vocabulary digest when applicable.
    ///
    /// Handcrafted models return `None`.
    #[cfg(feature = "cnn")]
    #[must_use]
    pub fn vocabulary_digest(&self) -> Option<&VocabularyDigest> {
        #[allow(unreachable_patterns)]
        match self {
            Self::Cnn(model) => Some(model.vocabulary_digest()),
            _ => None,
        }
    }
}

// ================================================================
// Representation Validation
// ================================================================

impl InferenceModel {
    /// Validates the semantic representation identity.
    ///
    /// Equal numerical dimensions do not establish semantic
    /// compatibility between representations.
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

    /// Validates availability of the source representation route.
    ///
    /// This operation is independent of raw numerical execution.
    ///
    /// # Errors
    ///
    /// Returns a disabled representation error.
    pub fn validate_representation_route(&self) -> InferenceResult<()> {
        validate_representation_enabled(self.representation())
    }

    /// Validates the declared representation and input encoding.
    ///
    /// Underlying model engines remain responsible for numerical
    /// feature validation and vocabulary identity validation.
    ///
    /// # Errors
    ///
    /// Returns a representation mismatch or unsupported
    /// input configuration error.
    pub fn validate_input(
        &self,
        input: InferenceInput<'_>,
    ) -> InferenceResult<()> {
        self.validate_representation(input.representation())?;

        if input.is_features() != self.requires_features() {
            return Err(InferenceError::UnsupportedConfiguration {
                model: self.model_family(),
                representation: input.representation(),
            });
        }

        Ok(())
    }
}

// ================================================================
// Raw Handcrafted Numerical Execution
// ================================================================

impl InferenceModel {
    /// Executes inference over raw handcrafted numerical features.
    ///
    /// Explicit representation identity prevents accidental
    /// interchange of lexical and structural feature vectors.
    ///
    /// Numerical validation and precision conversion are
    /// delegated to the corresponding native model.
    ///
    /// Source representation extraction does not need to be
    /// enabled for this operation.
    ///
    /// # Errors
    ///
    /// Returns a representation, cardinality, numerical or
    /// unsupported configuration error.
    pub fn forward_features(
        &self,
        representation: RepresentationKind,
        features: &[f64],
    ) -> InferenceResult<ModelOutput> {
        let input = InferenceInput::features(representation, features);

        self.validate_input(input)?;

        // Retains warning-free compilation when CNN is the only
        // enabled model family.
        let _ = features;

        match self {
            #[cfg(feature = "logistic")]
            Self::Logistic11(model) => {
                model.forward(features).map(ModelOutput::from)
            }

            #[cfg(feature = "logistic")]
            Self::Logistic22(model) => {
                model.forward(features).map(ModelOutput::from)
            }

            #[cfg(feature = "boosting")]
            Self::Boosting11(model) => {
                model.forward(features).map(ModelOutput::from)
            }

            #[cfg(feature = "boosting")]
            Self::Boosting22(model) => {
                model.forward(features).map(ModelOutput::from)
            }

            #[cfg(feature = "mlp")]
            Self::Mlp11(model) => {
                model.forward(features).map(ModelOutput::from)
            }

            #[cfg(feature = "mlp")]
            Self::Mlp22(model) => {
                model.forward(features).map(ModelOutput::from)
            }

            #[cfg(feature = "cnn")]
            Self::Cnn(_) => Err(InferenceError::UnsupportedConfiguration {
                model: self.model_family(),
                representation,
            }),
        }
    }

    /// Produces a prediction from raw handcrafted features.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn predict_features(
        &self,
        representation: RepresentationKind,
        features: &[f64],
    ) -> InferenceResult<Prediction> {
        Ok(self
            .forward_features(representation, features)?
            .prediction())
    }

    /// Returns the native logit for handcrafted features.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn logit_features(
        &self,
        representation: RepresentationKind,
        features: &[f64],
    ) -> InferenceResult<NativeLogit> {
        Ok(self
            .forward_features(representation, features)?
            .native_logit())
    }

    /// Returns the classification score for handcrafted features.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn score_features(
        &self,
        representation: RepresentationKind,
        features: &[f64],
    ) -> InferenceResult<PredictionScore> {
        Ok(self.forward_features(representation, features)?.score())
    }

    /// Returns the predicted class for handcrafted features.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn classify_features(
        &self,
        representation: RepresentationKind,
        features: &[f64],
    ) -> InferenceResult<BinaryClass> {
        Ok(self.predict_features(representation, features)?.class())
    }
}

// ================================================================
// Encoded Sequence Execution
// ================================================================

#[cfg(feature = "cnn")]
impl InferenceModel {
    /// Executes inference over a canonical encoded token pair.
    ///
    /// Vocabulary identity and numerical execution remain
    /// delegated to the native Siamese CNN.
    ///
    /// # Errors
    ///
    /// Returns a representation, vocabulary or numerical
    /// inference error.
    pub fn forward_sequence(
        &self,
        pair: &EncodedPair,
    ) -> InferenceResult<ModelOutput> {
        self.validate_representation(RepresentationKind::SequencePair)?;

        #[allow(unreachable_patterns)]
        match self {
            Self::Cnn(model) => model.forward(pair).map(ModelOutput::from),

            _ => Err(InferenceError::UnsupportedConfiguration {
                model: self.model_family(),
                representation: RepresentationKind::SequencePair,
            }),
        }
    }

    /// Produces a prediction from an encoded token pair.
    ///
    /// # Errors
    ///
    /// Returns a representation, vocabulary or numerical error.
    pub fn predict_sequence(
        &self,
        pair: &EncodedPair,
    ) -> InferenceResult<Prediction> {
        Ok(self.forward_sequence(pair)?.prediction())
    }

    /// Returns the original neural logit for an encoded pair.
    ///
    /// # Errors
    ///
    /// Returns a representation, vocabulary or numerical error.
    pub fn logit_sequence(
        &self,
        pair: &EncodedPair,
    ) -> InferenceResult<NativeLogit> {
        Ok(self.forward_sequence(pair)?.native_logit())
    }

    /// Returns the classification score for an encoded pair.
    ///
    /// # Errors
    ///
    /// Returns a representation, vocabulary or numerical error.
    pub fn score_sequence(
        &self,
        pair: &EncodedPair,
    ) -> InferenceResult<PredictionScore> {
        Ok(self.forward_sequence(pair)?.score())
    }

    /// Returns the predicted binary class for an encoded pair.
    ///
    /// # Errors
    ///
    /// Returns a representation, vocabulary or numerical error.
    pub fn classify_sequence(
        &self,
        pair: &EncodedPair,
    ) -> InferenceResult<BinaryClass> {
        Ok(self.predict_sequence(pair)?.class())
    }
}

// ================================================================
// Unified Inference Operations
// ================================================================

impl InferenceModel {
    /// Executes a unified borrowed numerical input.
    ///
    /// Dispatch preserves the native numerical execution path.
    ///
    /// No intermediate representation is copied or allocated
    /// by the unified model layer.
    ///
    /// # Errors
    ///
    /// Returns the first representation, vocabulary or
    /// numerical inference error encountered.
    pub fn forward(
        &self,
        input: InferenceInput<'_>,
    ) -> InferenceResult<ModelOutput> {
        match input {
            InferenceInput::Features {
                representation,
                values,
            } => self.forward_features(representation, values),

            #[cfg(feature = "cnn")]
            InferenceInput::SequencePair(pair) => self.forward_sequence(pair),
        }
    }

    /// Produces a validated prediction for a unified input.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn predict(
        &self,
        input: InferenceInput<'_>,
    ) -> InferenceResult<Prediction> {
        Ok(self.forward(input)?.prediction())
    }

    /// Returns the original native classification logit.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn logit(
        &self,
        input: InferenceInput<'_>,
    ) -> InferenceResult<NativeLogit> {
        Ok(self.forward(input)?.native_logit())
    }

    /// Returns the validated classification score.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn score(
        &self,
        input: InferenceInput<'_>,
    ) -> InferenceResult<PredictionScore> {
        Ok(self.forward(input)?.score())
    }

    /// Returns the predicted binary classification.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn classify(
        &self,
        input: InferenceInput<'_>,
    ) -> InferenceResult<BinaryClass> {
        Ok(self.predict(input)?.class())
    }
}

// ================================================================
// Canonical Representation Integration
// ================================================================

#[cfg(any(
    feature = "lexical",
    feature = "structural",
    feature = "hybrid",
    feature = "cnn",
))]
impl InferenceModel {
    /// Executes a canonical upstream model input.
    ///
    /// Semantic representation identity is checked before
    /// representation route availability or numerical execution.
    ///
    /// The validated upstream representation is borrowed.
    ///
    /// # Errors
    ///
    /// Returns a representation, disabled route, vocabulary
    /// or numerical inference error.
    pub fn forward_input(
        &self,
        input: &ModelInput,
    ) -> InferenceResult<ModelOutput> {
        self.validate_representation(input.kind())?;

        self.validate_representation_route()?;

        let input = InferenceInput::try_from(input)?;

        self.forward(input)
    }

    /// Produces a prediction from a canonical model input.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn predict_input(
        &self,
        input: &ModelInput,
    ) -> InferenceResult<Prediction> {
        Ok(self.forward_input(input)?.prediction())
    }

    /// Returns the native logit for a canonical model input.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn logit_input(
        &self,
        input: &ModelInput,
    ) -> InferenceResult<NativeLogit> {
        Ok(self.forward_input(input)?.native_logit())
    }

    /// Returns the classification score for a canonical input.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn score_input(
        &self,
        input: &ModelInput,
    ) -> InferenceResult<PredictionScore> {
        Ok(self.forward_input(input)?.score())
    }

    /// Returns the predicted class for a canonical model input.
    ///
    /// # Errors
    ///
    /// Returns a representation or numerical inference error.
    pub fn classify_input(
        &self,
        input: &ModelInput,
    ) -> InferenceResult<BinaryClass> {
        Ok(self.predict_input(input)?.class())
    }
}

// ================================================================
// Explicit Classification Threshold Replacement
// ================================================================

impl InferenceModel {
    /// Consumes the model and replaces its validated threshold.
    ///
    /// The native model is preserved without modifying its
    /// numerical parameters or canonical experiment identity.
    ///
    /// The boxed model may be reallocated during replacement.
    ///
    /// This operation is not part of ordinary inference.
    ///
    /// Threshold selection and optimization remain external.
    #[must_use]
    pub fn with_threshold(self, threshold: DecisionThreshold) -> Self {
        match self {
            #[cfg(feature = "logistic")]
            Self::Logistic11(model) => {
                Self::from((*model).with_threshold(threshold))
            }

            #[cfg(feature = "logistic")]
            Self::Logistic22(model) => {
                Self::from((*model).with_threshold(threshold))
            }

            #[cfg(feature = "boosting")]
            Self::Boosting11(model) => {
                Self::from((*model).with_threshold(threshold))
            }

            #[cfg(feature = "boosting")]
            Self::Boosting22(model) => {
                Self::from((*model).with_threshold(threshold))
            }

            #[cfg(feature = "mlp")]
            Self::Mlp11(model) => {
                Self::from((*model).with_threshold(threshold))
            }

            #[cfg(feature = "mlp")]
            Self::Mlp22(model) => {
                Self::from((*model).with_threshold(threshold))
            }

            #[cfg(feature = "cnn")]
            Self::Cnn(model) => Self::from((*model).with_threshold(threshold)),
        }
    }

    /// Validates and replaces the classification threshold.
    ///
    /// # Errors
    ///
    /// Returns an invalid threshold error.
    pub fn try_with_threshold(self, threshold: f64) -> InferenceResult<Self> {
        let threshold = DecisionThreshold::try_new(threshold)?;

        Ok(self.with_threshold(threshold))
    }
}

// ================================================================
// Concrete Model Access
// ================================================================

impl InferenceModel {
    /// Borrows an eleven-dimensional logistic regression model.
    #[cfg(feature = "logistic")]
    #[must_use]
    pub fn as_logistic11(&self) -> Option<&LogisticRegression<11>> {
        match self {
            Self::Logistic11(model) => Some(model.as_ref()),
            _ => None,
        }
    }

    /// Borrows a twenty-two-dimensional logistic regression model.
    #[cfg(feature = "logistic")]
    #[must_use]
    pub fn as_logistic22(&self) -> Option<&LogisticRegression<22>> {
        match self {
            Self::Logistic22(model) => Some(model.as_ref()),
            _ => None,
        }
    }

    /// Borrows an eleven-dimensional gradient boosting model.
    #[cfg(feature = "boosting")]
    #[must_use]
    pub fn as_boosting11(&self) -> Option<&GradientBoosting<11>> {
        match self {
            Self::Boosting11(model) => Some(model.as_ref()),
            _ => None,
        }
    }

    /// Borrows a twenty-two-dimensional gradient boosting model.
    #[cfg(feature = "boosting")]
    #[must_use]
    pub fn as_boosting22(&self) -> Option<&GradientBoosting<22>> {
        match self {
            Self::Boosting22(model) => Some(model.as_ref()),
            _ => None,
        }
    }

    /// Borrows an eleven-dimensional multilayer perceptron.
    #[cfg(feature = "mlp")]
    #[must_use]
    pub fn as_mlp11(&self) -> Option<&MultilayerPerceptron<11>> {
        match self {
            Self::Mlp11(model) => Some(model.as_ref()),
            _ => None,
        }
    }

    /// Borrows a twenty-two-dimensional multilayer perceptron.
    #[cfg(feature = "mlp")]
    #[must_use]
    pub fn as_mlp22(&self) -> Option<&MultilayerPerceptron<22>> {
        match self {
            Self::Mlp22(model) => Some(model.as_ref()),
            _ => None,
        }
    }

    /// Borrows the native Siamese convolutional classifier.
    #[cfg(feature = "cnn")]
    #[must_use]
    pub fn as_cnn(&self) -> Option<&SiameseCnn> {
        #[allow(unreachable_patterns)]
        match self {
            Self::Cnn(model) => Some(model.as_ref()),
            _ => None,
        }
    }
}

// ================================================================
// Native Model Ownership Conversions
// ================================================================

// Every concrete model has already established its architectural
// and numerical invariants before conversion.
//
// Converting an owned concrete model allocates its boxed storage.
//
// Converting an existing Box transfers ownership without
// introducing another allocation.

macro_rules! implement_model_conversion {
    ($feature:literal, $model:ty, $variant:ident) => {
        #[cfg(feature = $feature)]
        impl From<$model> for InferenceModel {
            fn from(model: $model) -> Self {
                Self::$variant(Box::new(model))
            }
        }

        #[cfg(feature = $feature)]
        impl From<Box<$model>> for InferenceModel {
            fn from(model: Box<$model>) -> Self {
                Self::$variant(model)
            }
        }
    };
}

implement_model_conversion!("logistic", LogisticRegression<11>, Logistic11);

implement_model_conversion!("logistic", LogisticRegression<22>, Logistic22);

implement_model_conversion!("boosting", GradientBoosting<11>, Boosting11);

implement_model_conversion!("boosting", GradientBoosting<22>, Boosting22);

implement_model_conversion!("mlp", MultilayerPerceptron<11>, Mlp11);

implement_model_conversion!("mlp", MultilayerPerceptron<22>, Mlp22);

implement_model_conversion!("cnn", SiameseCnn, Cnn);

// ================================================================
// Display
// ================================================================

impl fmt::Display for InferenceModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: model={}, representation={}, parameters={}",
            self.experiment(),
            self.model_family(),
            self.representation(),
            self.parameter_count(),
        )
    }
}

// ================================================================
// Unit Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ============================================================
    // Shared Model Fixtures
    // ============================================================

    #[cfg(feature = "logistic")]
    fn logistic11(experiment: ExperimentId) -> InferenceModel {
        let model =
            LogisticRegression::<11>::try_new(experiment, [0.0; 11], 0.25, 0.5)
                .unwrap();

        InferenceModel::from(model)
    }

    #[cfg(feature = "logistic")]
    fn logistic22() -> InferenceModel {
        let model = LogisticRegression::<22>::try_new(
            ExperimentId::E07,
            [0.0; 22],
            0.25,
            0.5,
        )
        .unwrap();

        InferenceModel::from(model)
    }

    #[cfg(feature = "boosting")]
    fn boosting11(experiment: ExperimentId) -> InferenceModel {
        let trees = vec![vec![crate::boosting::TreeNode::leaf(2.0)]];

        let model = GradientBoosting::<11>::try_new(
            experiment,
            trees,
            0.25,
            0.5,
            0.5,
            crate::boosting::BoostingLimits::default(),
        )
        .unwrap();

        InferenceModel::from(model)
    }
    #[cfg(feature = "boosting")]
    fn boosting22() -> InferenceModel {
        let trees = vec![vec![crate::boosting::TreeNode::leaf(2.0)]];

        let model = GradientBoosting::<22>::try_new(
            ExperimentId::E08,
            trees,
            0.25,
            0.5,
            0.5,
            crate::boosting::BoostingLimits::default(),
        )
        .unwrap();

        InferenceModel::from(model)
    }

    #[cfg(feature = "mlp")]
    fn mlp11(experiment: ExperimentId) -> InferenceModel {
        let model = MultilayerPerceptron::<11>::try_new(
            experiment,
            crate::mlp::MlpParameterArrays::zeros(),
            0.5,
        )
        .unwrap();

        InferenceModel::from(model)
    }

    #[cfg(feature = "mlp")]
    fn mlp22() -> InferenceModel {
        let model = MultilayerPerceptron::<22>::try_new(
            ExperimentId::E09,
            crate::mlp::MlpParameterArrays::zeros(),
            0.5,
        )
        .unwrap();

        InferenceModel::from(model)
    }

    #[cfg(feature = "cnn")]
    fn cnn_model(
        vocabulary: &aivora_representation::vocabulary::Vocabulary,
    ) -> InferenceModel {
        let model = SiameseCnn::try_new(
            crate::cnn::CnnParameterArrays::zeros(),
            *vocabulary.digest(),
            0.5,
        )
        .unwrap();

        InferenceModel::from(model)
    }

    // ============================================================
    // Native Numerical Precision
    // ============================================================

    #[test]
    fn native_logit_preserves_double_precision() {
        let value = f64::from_bits(0.5_f64.to_bits() + 1);

        let logit = NativeLogit::F64(value);

        assert!(logit.is_f64());
        assert!(!logit.is_f32());

        assert_eq!(logit.precision(), NumericPrecision::F64);
        assert_eq!(logit.value().to_bits(), value.to_bits());
        assert_eq!(logit.as_f64(), Some(value));
        assert_eq!(logit.as_f32(), None);
        assert_eq!(logit.payload_bytes(), 8);
    }

    #[test]
    fn native_logit_preserves_single_precision() {
        let value = f32::from_bits(0.5_f32.to_bits() + 1);

        let logit = NativeLogit::F32(value);

        assert!(logit.is_f32());
        assert!(!logit.is_f64());

        assert_eq!(logit.precision(), NumericPrecision::F32);
        assert_eq!(logit.as_f32(), Some(value));
        assert_eq!(logit.as_f64(), None);

        assert_eq!(logit.value().to_bits(), f64::from(value).to_bits(),);

        assert_eq!(logit.payload_bytes(), 4);
    }

    #[test]
    fn native_logit_preserves_signed_zero() {
        let first = NativeLogit::F64(-0.0);
        let second = NativeLogit::F32(-0.0);

        assert_eq!(first.value().to_bits(), (-0.0_f64).to_bits(),);

        assert_eq!(second.value().to_bits(), (-0.0_f64).to_bits(),);
    }

    #[test]
    fn native_logit_preserves_finite_extremes() {
        for value in [f64::MIN, f64::MAX] {
            let logit = NativeLogit::F64(value);

            assert!(logit.is_finite());
            assert_eq!(logit.value(), value);
        }

        for value in [f32::MIN, f32::MAX] {
            let logit = NativeLogit::F32(value);

            assert!(logit.is_finite());
            assert_eq!(logit.as_f32(), Some(value));
        }
    }

    #[test]
    fn native_logit_reports_nonfinite_values() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!NativeLogit::F64(value).is_finite());
        }

        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(!NativeLogit::F32(value).is_finite());
        }
    }

    #[test]
    fn native_logit_display_preserves_numerical_value() {
        assert_eq!(NativeLogit::F64(0.25).to_string(), "0.25",);

        assert_eq!(NativeLogit::F32(-0.5).to_string(), "-0.5",);
    }

    // ============================================================
    // Borrowed Input
    // ============================================================

    #[test]
    fn handcrafted_input_preserves_representation() {
        let values = [0.5; 11];

        let input =
            InferenceInput::features(RepresentationKind::Lexical, &values);

        assert_eq!(input.representation(), RepresentationKind::Lexical,);

        assert!(input.is_features());
        assert!(!input.is_sequence_pair());

        assert_eq!(input.feature_count(), Some(11));
        assert_eq!(input.as_features(), Some(values.as_slice()));
    }

    #[test]
    fn handcrafted_input_borrows_original_storage() {
        let values = [0.5; 22];

        let input =
            InferenceInput::features(RepresentationKind::Hybrid, &values);

        let borrowed = input.as_features().unwrap();

        assert_eq!(borrowed.as_ptr(), values.as_ptr());
    }

    #[test]
    fn input_debug_does_not_expose_numerical_features() {
        let values = [0.123_456_789; 11];

        let input =
            InferenceInput::features(RepresentationKind::Lexical, &values);

        let diagnostic = format!("{input:?}");

        assert!(!diagnostic.contains("0.123456789"));
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn encoded_input_preserves_sequence_identity() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();
        let pair = EncodedPair::empty(&vocabulary);

        let input = InferenceInput::sequence_pair(&pair);

        assert_eq!(input.representation(), RepresentationKind::SequencePair,);

        assert!(input.is_sequence_pair());
        assert!(!input.is_features());

        assert_eq!(input.as_features(), None);
        assert_eq!(input.feature_count(), None);

        assert_eq!(input.as_sequence_pair(), Some(&pair));
    }

    // ============================================================
    // Logistic Regression Dispatch
    // ============================================================

    #[cfg(feature = "logistic")]
    #[test]
    fn lexical_logistic_model_preserves_experiment_identity() {
        let model = logistic11(ExperimentId::E01);

        assert_eq!(model.experiment(), ExperimentId::E01);

        assert_eq!(model.model_family(), ModelFamily::LogisticRegression,);

        assert_eq!(model.representation(), RepresentationKind::Lexical,);

        assert_eq!(model.feature_count(), Some(11));
        assert_eq!(model.parameter_count(), 12);
        assert_eq!(model.parameter_payload_bytes(), 96);
        assert_eq!(model.numerical_payload_bytes().unwrap(), 104);

        assert!(model.requires_features());
        assert!(!model.requires_sequence_pair());
        assert!(!model.requires_vocabulary());
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn structural_logistic_model_preserves_experiment_identity() {
        let model = logistic11(ExperimentId::E04);

        assert_eq!(model.experiment(), ExperimentId::E04);

        assert_eq!(model.representation(), RepresentationKind::Structural,);

        assert_eq!(model.feature_count(), Some(11));
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn hybrid_logistic_model_preserves_experiment_identity() {
        let model = logistic22();

        assert_eq!(model.experiment(), ExperimentId::E07);

        assert_eq!(model.representation(), RepresentationKind::Hybrid,);

        assert_eq!(model.feature_count(), Some(22));
        assert_eq!(model.parameter_count(), 23);
        assert_eq!(model.parameter_payload_bytes(), 184);
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn logistic_dispatch_preserves_native_output() {
        let model = logistic11(ExperimentId::E01);

        let features = [0.5; 11];

        let native = model.as_logistic11().unwrap().forward(&features).unwrap();

        let output = model
            .forward_features(RepresentationKind::Lexical, &features)
            .unwrap();

        assert_eq!(output.native_logit(), NativeLogit::F64(native.logit()),);

        assert_eq!(output.prediction(), native.prediction());

        assert_eq!(output.logit().to_bits(), native.logit().to_bits(),);
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn hybrid_logistic_dispatch_preserves_native_output() {
        let model = logistic22();

        let features = [0.5; 22];

        let native = model.as_logistic22().unwrap().forward(&features).unwrap();

        let output = model
            .forward_features(RepresentationKind::Hybrid, &features)
            .unwrap();

        assert_eq!(output, ModelOutput::from(native));
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn equal_dimension_does_not_establish_semantic_compatibility() {
        let model = logistic11(ExperimentId::E01);

        assert!(matches!(
            model.forward_features(RepresentationKind::Structural, &[0.5; 11],),
            Err(InferenceError::RepresentationMismatch {
                expected: RepresentationKind::Lexical,
                actual: RepresentationKind::Structural,
            })
        ));
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn representation_validation_precedes_numerical_validation() {
        let model = logistic11(ExperimentId::E01);

        assert!(matches!(
            model
                .forward_features(RepresentationKind::Structural, &[f64::NAN],),
            Err(InferenceError::RepresentationMismatch { .. })
        ));
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn logistic_input_cardinality_errors_are_preserved() {
        let model = logistic11(ExperimentId::E01);

        assert!(matches!(
            model.forward_features(RepresentationKind::Lexical, &[0.0; 10],),
            Err(InferenceError::InvalidInputCount {
                expected: 11,
                actual: 10,
                ..
            })
        ));
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn logistic_nonfinite_input_errors_are_preserved() {
        let model = logistic11(ExperimentId::E01);

        let mut values = [0.0; 11];

        values[4] = f64::NAN;

        assert!(matches!(
            model.forward_features(RepresentationKind::Lexical, &values,),
            Err(InferenceError::NonFiniteInput { index: 4 })
        ));
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn raw_logistic_execution_does_not_require_extraction() {
        let model = logistic11(ExperimentId::E01);

        assert!(
            model
                .forward_features(RepresentationKind::Lexical, &[0.0; 11],)
                .is_ok()
        );
    }

    // ============================================================
    // Gradient Boosting Dispatch
    // ============================================================

    #[cfg(feature = "boosting")]
    #[test]
    fn lexical_boosting_model_preserves_experiment_identity() {
        let model = boosting11(ExperimentId::E02);

        assert_eq!(model.experiment(), ExperimentId::E02);

        assert_eq!(model.model_family(), ModelFamily::GradientBoosting,);

        assert_eq!(model.representation(), RepresentationKind::Lexical,);

        assert!(model.has_variable_parameters());

        assert_eq!(model.parameter_count(), 3);
        assert_eq!(model.parameter_payload_bytes(), 24);
        assert_eq!(model.numerical_payload_bytes().unwrap(), 32);
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn structural_boosting_model_preserves_experiment_identity() {
        let model = boosting11(ExperimentId::E05);

        assert_eq!(model.experiment(), ExperimentId::E05);

        assert_eq!(model.representation(), RepresentationKind::Structural,);
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn hybrid_boosting_model_preserves_experiment_identity() {
        let model = boosting22();

        assert_eq!(model.experiment(), ExperimentId::E08);

        assert_eq!(model.representation(), RepresentationKind::Hybrid,);

        assert_eq!(model.feature_count(), Some(22));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn boosting_dispatch_preserves_native_output() {
        let model = boosting11(ExperimentId::E02);

        let values = [0.5; 11];

        let native = model.as_boosting11().unwrap().forward(&values).unwrap();

        let output = model
            .forward_features(RepresentationKind::Lexical, &values)
            .unwrap();

        assert_eq!(output.logit(), 1.25);

        assert_eq!(output.native_logit(), NativeLogit::F64(native.logit()),);

        assert_eq!(output.prediction(), native.prediction());
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn hybrid_boosting_dispatch_preserves_native_output() {
        let model = boosting22();

        let values = [0.5; 22];

        let native = model.as_boosting22().unwrap().forward(&values).unwrap();

        let output = model
            .forward_features(RepresentationKind::Hybrid, &values)
            .unwrap();

        assert_eq!(output, ModelOutput::from(native));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn boosting_parameter_count_remains_dynamic() {
        let model = boosting11(ExperimentId::E02);

        assert_eq!(model.schema().parameter_count(), None);

        assert_eq!(model.parameter_count(), 3);
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn boosting_numerical_errors_are_preserved() {
        use crate::boosting::{BoostingLimits, TreeNode};

        use crate::error::ComputationStage;

        let native = GradientBoosting::<11>::try_new(
            ExperimentId::E02,
            vec![vec![TreeNode::leaf(f64::MAX)]],
            0.0,
            2.0,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        let model = InferenceModel::from(native);

        assert!(matches!(
            model.forward_features(RepresentationKind::Lexical, &[0.0; 11],),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::BoostingTreeContribution,
                index: Some(0),
            })
        ));
    }

    // ============================================================
    // Multilayer Perceptron Dispatch
    // ============================================================

    #[cfg(feature = "mlp")]
    #[test]
    fn lexical_mlp_preserves_experiment_identity() {
        let model = mlp11(ExperimentId::E03);

        assert_eq!(model.experiment(), ExperimentId::E03);

        assert_eq!(model.model_family(), ModelFamily::MultilayerPerceptron,);

        assert_eq!(model.representation(), RepresentationKind::Lexical,);

        assert_eq!(model.feature_count(), Some(11));
        assert_eq!(model.parameter_count(), 337);
        assert_eq!(model.parameter_payload_bytes(), 1348);
    }

    #[cfg(feature = "mlp")]
    #[test]
    fn structural_mlp_preserves_experiment_identity() {
        let model = mlp11(ExperimentId::E06);

        assert_eq!(model.experiment(), ExperimentId::E06);

        assert_eq!(model.representation(), RepresentationKind::Structural,);
    }

    #[cfg(feature = "mlp")]
    #[test]
    fn hybrid_mlp_preserves_experiment_identity() {
        let model = mlp22();

        assert_eq!(model.experiment(), ExperimentId::E09);

        assert_eq!(model.representation(), RepresentationKind::Hybrid,);

        assert_eq!(model.parameter_count(), 513);
        assert_eq!(model.parameter_payload_bytes(), 2052);
    }

    #[cfg(feature = "mlp")]
    #[test]
    fn mlp_dispatch_preserves_single_precision_output() {
        let model = mlp11(ExperimentId::E03);

        let values = [0.5; 11];

        let native = model.as_mlp11().unwrap().forward(&values).unwrap();

        let output = model
            .forward_features(RepresentationKind::Lexical, &values)
            .unwrap();

        assert_eq!(output.native_logit(), NativeLogit::F32(native.logit()),);

        assert_eq!(output.logit_precision(), NumericPrecision::F32,);

        assert_eq!(output.prediction(), native.prediction());
    }

    #[cfg(feature = "mlp")]
    #[test]
    fn hybrid_mlp_dispatch_preserves_native_output() {
        let model = mlp22();

        let values = [0.5; 22];

        let native = model.as_mlp22().unwrap().forward(&values).unwrap();

        let output = model
            .forward_features(RepresentationKind::Hybrid, &values)
            .unwrap();

        assert_eq!(output, ModelOutput::from(native));
    }

    #[cfg(feature = "mlp")]
    #[test]
    fn neural_threshold_retains_double_precision() {
        let threshold = f64::from_bits(0.5_f64.to_bits() + 1);

        let model = mlp11(ExperimentId::E03)
            .try_with_threshold(threshold)
            .unwrap();

        let output = model
            .forward_features(RepresentationKind::Lexical, &[0.0; 11])
            .unwrap();

        assert_eq!(output.score_value(), 0.5);
        assert!(output.is_negative());

        assert_eq!(output.threshold_value().to_bits(), threshold.to_bits(),);
    }

    // ============================================================
    // Siamese CNN Dispatch
    // ============================================================

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_preserves_canonical_experiment_identity() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();
        let model = cnn_model(&vocabulary);

        assert_eq!(model.experiment(), ExperimentId::E10);

        assert_eq!(model.model_family(), ModelFamily::SiameseCnn,);

        assert_eq!(model.representation(), RepresentationKind::SequencePair,);

        assert_eq!(model.feature_count(), None);

        assert!(model.requires_sequence_pair());
        assert!(model.requires_vocabulary());
        assert!(!model.requires_features());

        assert_eq!(model.parameter_count(), 3649);
        assert_eq!(model.parameter_payload_bytes(), 14596);

        assert_eq!(model.numerical_payload_bytes().unwrap(), 14604,);
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_dispatch_preserves_native_output() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let model = cnn_model(&vocabulary);

        let pair = EncodedPair::empty(&vocabulary);

        let native = model.as_cnn().unwrap().forward(&pair).unwrap();

        let output = model.forward_sequence(&pair).unwrap();

        assert_eq!(output.native_logit(), NativeLogit::F32(native.logit()),);

        assert_eq!(output.prediction(), native.prediction());
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_unified_input_matches_direct_sequence_execution() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let model = cnn_model(&vocabulary);

        let pair = EncodedPair::empty(&vocabulary);

        assert_eq!(
            model
                .forward(InferenceInput::sequence_pair(&pair),)
                .unwrap(),
            model.forward_sequence(&pair).unwrap(),
        );
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_preserves_vocabulary_identity() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let model = cnn_model(&vocabulary);

        assert_eq!(model.vocabulary_digest(), Some(vocabulary.digest()),);
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_rejects_handcrafted_features() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let model = cnn_model(&vocabulary);

        assert!(matches!(
            model.forward_features(RepresentationKind::Lexical, &[0.0; 11],),
            Err(InferenceError::RepresentationMismatch {
                expected: RepresentationKind::SequencePair,
                actual: RepresentationKind::Lexical,
            })
        ));
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn sequence_identity_cannot_disguise_handcrafted_input() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let model = cnn_model(&vocabulary);

        assert!(matches!(
            model.forward_features(
                RepresentationKind::SequencePair,
                &[0.0; 11],
            ),
            Err(InferenceError::UnsupportedConfiguration {
                model: ModelFamily::SiameseCnn,
                representation: RepresentationKind::SequencePair,
            })
        ));
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_vocabulary_mismatch_is_preserved() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let mut digest = *vocabulary.digest();

        digest[0] ^= 1;

        let native = SiameseCnn::try_new(
            crate::cnn::CnnParameterArrays::zeros(),
            digest,
            0.5,
        )
        .unwrap();

        let model = InferenceModel::from(native);

        let pair = EncodedPair::empty(&vocabulary);

        assert!(matches!(
            model.forward_sequence(&pair),
            Err(InferenceError::VocabularyMismatch)
        ));
    }

    #[cfg(all(feature = "cnn", feature = "logistic",))]
    #[test]
    fn handcrafted_model_rejects_sequence_input() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let pair = EncodedPair::empty(&vocabulary);

        let model = logistic11(ExperimentId::E01);

        assert!(matches!(
            model.forward_sequence(&pair),
            Err(InferenceError::RepresentationMismatch {
                expected: RepresentationKind::Lexical,
                actual: RepresentationKind::SequencePair,
            })
        ));
    }

    // ============================================================
    // Canonical Typed Representation Integration
    // ============================================================

    #[cfg(all(feature = "logistic", feature = "lexical",))]
    #[test]
    fn typed_lexical_input_matches_raw_execution() {
        let model = logistic11(ExperimentId::E01);

        let features = [0.5; 11];

        let input = ModelInput::try_from_features(
            RepresentationKind::Lexical,
            &features,
        )
        .unwrap();

        assert_eq!(
            model.forward_input(&input).unwrap(),
            model
                .forward_features(RepresentationKind::Lexical, &features,)
                .unwrap(),
        );
    }

    #[cfg(all(feature = "logistic", feature = "structural",))]
    #[test]
    fn typed_structural_input_matches_raw_execution() {
        let model = logistic11(ExperimentId::E04);

        let features = [0.5; 11];

        let input = ModelInput::try_from_features(
            RepresentationKind::Structural,
            &features,
        )
        .unwrap();

        assert_eq!(
            model.forward_input(&input).unwrap(),
            model
                .forward_features(RepresentationKind::Structural, &features,)
                .unwrap(),
        );
    }

    #[cfg(all(feature = "boosting", feature = "lexical",))]
    #[test]
    fn typed_boosting_input_matches_raw_execution() {
        let model = boosting11(ExperimentId::E02);

        let features = [0.5; 11];

        let input = ModelInput::try_from_features(
            RepresentationKind::Lexical,
            &features,
        )
        .unwrap();

        assert_eq!(
            model.forward_input(&input).unwrap(),
            model
                .forward_features(RepresentationKind::Lexical, &features,)
                .unwrap(),
        );
    }

    #[cfg(all(feature = "mlp", feature = "hybrid",))]
    #[test]
    fn typed_hybrid_input_matches_raw_execution() {
        let model = mlp22();

        let features = [0.5; 22];

        let input = ModelInput::try_from_features(
            RepresentationKind::Hybrid,
            &features,
        )
        .unwrap();

        assert_eq!(
            model.forward_input(&input).unwrap(),
            model
                .forward_features(RepresentationKind::Hybrid, &features,)
                .unwrap(),
        );
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn typed_sequence_input_matches_direct_execution() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let model = cnn_model(&vocabulary);

        let pair = EncodedPair::empty(&vocabulary);

        let input = ModelInput::from(pair.clone());

        assert_eq!(
            model.forward_input(&input).unwrap(),
            model.forward_sequence(&pair).unwrap(),
        );
    }

    #[cfg(all(feature = "logistic", feature = "structural",))]
    #[test]
    fn typed_representation_mismatch_precedes_execution() {
        let model = logistic11(ExperimentId::E01);

        let input = ModelInput::try_from_features(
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
    // Unified Prediction Operations
    // ============================================================

    #[cfg(feature = "logistic")]
    #[test]
    fn unified_public_prediction_operations_agree() {
        let model = logistic11(ExperimentId::E01);

        let features = [0.5; 11];

        let input =
            InferenceInput::features(RepresentationKind::Lexical, &features);

        let output = model.forward(input).unwrap();

        assert_eq!(output.native_logit(), model.logit(input).unwrap(),);

        assert_eq!(output.score(), model.score(input).unwrap(),);

        assert_eq!(output.prediction(), model.predict(input).unwrap(),);

        assert_eq!(output.class(), model.classify(input).unwrap(),);
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn unified_output_preserves_prediction_metadata() {
        let model = logistic11(ExperimentId::E01);

        let output = model
            .forward_features(RepresentationKind::Lexical, &[0.0; 11])
            .unwrap();

        assert_eq!(output.experiment(), model.experiment());
        assert_eq!(output.model_family(), model.model_family());
        assert_eq!(output.representation(), model.representation());
        assert_eq!(output.threshold(), model.threshold());

        assert_eq!(output.parity_tolerance(), model.parity_tolerance(),);

        assert_eq!(output.class_id(), output.class().id());
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn unified_output_converts_to_prediction_without_recalculation() {
        let model = logistic11(ExperimentId::E01);

        let output = model
            .forward_features(RepresentationKind::Lexical, &[0.0; 11])
            .unwrap();

        assert_eq!(Prediction::from(output), output.prediction(),);

        let (logit, prediction) = output.into_parts();

        assert_eq!(logit, output.native_logit());
        assert_eq!(prediction, output.prediction());
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn unified_output_preserves_decision_margins() {
        let model = logistic11(ExperimentId::E01);

        let output = model
            .forward_features(RepresentationKind::Lexical, &[0.0; 11])
            .unwrap();

        assert_eq!(output.signed_margin(), output.prediction().signed_margin(),);

        assert_eq!(
            output.absolute_margin(),
            output.prediction().absolute_margin(),
        );

        assert_eq!(
            output.is_on_boundary(),
            output.prediction().is_on_boundary(),
        );
    }

    // ============================================================
    // Threshold Replacement
    // ============================================================

    #[cfg(feature = "logistic")]
    #[test]
    fn threshold_replacement_preserves_native_logit_and_score() {
        let model = logistic11(ExperimentId::E01);

        let values = [0.5; 11];

        let input =
            InferenceInput::features(RepresentationKind::Lexical, &values);

        let original = model.forward(input).unwrap();

        let modified = model.with_threshold(DecisionThreshold::MAX);

        let output = modified.forward(input).unwrap();

        assert_eq!(output.native_logit(), original.native_logit(),);

        assert_eq!(output.score(), original.score());

        assert!(original.is_positive());
        assert!(output.is_negative());

        assert_eq!(modified.experiment(), ExperimentId::E01);
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn boosting_threshold_replacement_preserves_ensemble() {
        let model = boosting11(ExperimentId::E02);

        let count = model.parameter_count();

        let modified = model.with_threshold(DecisionThreshold::MAX);

        assert_eq!(modified.parameter_count(), count);

        assert_eq!(modified.as_boosting11().unwrap().tree_count(), 1,);

        assert_eq!(modified.experiment(), ExperimentId::E02);
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_threshold_replacement_preserves_vocabulary() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let model = cnn_model(&vocabulary);

        let modified = model.with_threshold(DecisionThreshold::MAX);

        assert_eq!(modified.vocabulary_digest(), Some(vocabulary.digest()),);

        let pair = EncodedPair::empty(&vocabulary);

        assert!(modified.forward_sequence(&pair).unwrap().is_negative());
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn invalid_replacement_threshold_is_rejected() {
        for threshold in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            let model = logistic11(ExperimentId::E01);

            assert!(matches!(
                model.try_with_threshold(threshold),
                Err(InferenceError::InvalidThreshold)
            ));
        }
    }

    // ============================================================
    // Ownership and Thread Safety
    // ============================================================

    #[cfg(feature = "logistic")]
    #[test]
    fn existing_box_conversion_preserves_allocation_identity() {
        let native = Box::new(
            LogisticRegression::<11>::try_new(
                ExperimentId::E01,
                [0.0; 11],
                0.0,
                0.5,
            )
            .unwrap(),
        );

        let original = native.as_ref() as *const _;

        let model = InferenceModel::from(native);

        let recovered = model.as_logistic11().unwrap() as *const _;

        assert_eq!(original, recovered);
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn incorrect_concrete_model_access_returns_none() {
        let model = logistic11(ExperimentId::E01);

        assert!(model.as_logistic11().is_some());
        assert!(model.as_logistic22().is_none());
    }

    #[test]
    fn unified_model_supports_thread_safe_ownership() {
        fn assert_type<T: Send + Sync>() {}

        assert_type::<InferenceModel>();
        assert_type::<ModelOutput>();
        assert_type::<NativeLogit>();
    }

    #[test]
    fn unified_model_inline_storage_remains_bounded() {
        assert!(size_of::<InferenceModel>() <= 2 * size_of::<usize>());
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn repeated_unified_inference_preserves_numerical_bits() {
        let model = logistic11(ExperimentId::E01);

        let values = [0.5; 11];

        let input =
            InferenceInput::features(RepresentationKind::Lexical, &values);

        let expected = model.forward(input).unwrap();

        for _ in 0..128 {
            let actual = model.forward(input).unwrap();

            assert_eq!(actual.logit().to_bits(), expected.logit().to_bits(),);

            assert_eq!(actual.score().to_bits(), expected.score().to_bits(),);
        }
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn concurrent_unified_inference_preserves_results() {
        use std::sync::Arc;

        let model = Arc::new(logistic11(ExperimentId::E01));

        let values = [0.5; 11];

        let expected = model
            .forward_features(RepresentationKind::Lexical, &values)
            .unwrap();

        let handles: Vec<_> = (0..4)
            .map(|_| {
                let model = Arc::clone(&model);

                std::thread::spawn(move || {
                    model
                        .forward_features(RepresentationKind::Lexical, &values)
                        .unwrap()
                })
            })
            .collect();

        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected,);
        }
    }

    // ============================================================
    // Complete Experiment Coverage
    // ============================================================

    #[cfg(all(
        feature = "logistic",
        feature = "boosting",
        feature = "mlp",
        feature = "cnn",
    ))]
    #[test]
    fn every_canonical_experiment_has_a_unified_model() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let models = [
            logistic11(ExperimentId::E01),
            boosting11(ExperimentId::E02),
            mlp11(ExperimentId::E03),
            logistic11(ExperimentId::E04),
            boosting11(ExperimentId::E05),
            mlp11(ExperimentId::E06),
            logistic22(),
            boosting22(),
            mlp22(),
            cnn_model(&vocabulary),
        ];

        for (model, experiment) in models.iter().zip(ExperimentId::ALL) {
            assert_eq!(model.experiment(), experiment);

            assert_eq!(model.model_family(), experiment.model_family(),);

            assert_eq!(model.representation(), experiment.representation(),);

            assert!(model.is_model_enabled());
        }
    }

    #[cfg(all(
        feature = "logistic",
        feature = "boosting",
        feature = "mlp",
        feature = "cnn",
    ))]
    #[test]
    fn all_ten_experiments_execute_through_one_interface() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let pair = EncodedPair::empty(&vocabulary);

        let lexical = [0.5; 11];
        let structural = [0.5; 11];
        let hybrid = [0.5; 22];

        let models = [
            logistic11(ExperimentId::E01),
            boosting11(ExperimentId::E02),
            mlp11(ExperimentId::E03),
            logistic11(ExperimentId::E04),
            boosting11(ExperimentId::E05),
            mlp11(ExperimentId::E06),
            logistic22(),
            boosting22(),
            mlp22(),
            cnn_model(&vocabulary),
        ];

        for model in &models {
            let input = match model.representation() {
                RepresentationKind::Lexical => InferenceInput::features(
                    RepresentationKind::Lexical,
                    &lexical,
                ),

                RepresentationKind::Structural => InferenceInput::features(
                    RepresentationKind::Structural,
                    &structural,
                ),

                RepresentationKind::Hybrid => InferenceInput::features(
                    RepresentationKind::Hybrid,
                    &hybrid,
                ),

                RepresentationKind::SequencePair => {
                    InferenceInput::sequence_pair(&pair)
                }

                #[allow(unreachable_patterns)]
                _ => panic!("Unsupported canonical representation"),
            };

            let output = model.forward(input).unwrap();

            assert_eq!(output.experiment(), model.experiment(),);

            assert_eq!(output.model_family(), model.model_family(),);

            assert!(output.native_logit().is_finite());

            assert!((0.0..=1.0).contains(&output.score_value()));

            assert_eq!(
                output.logit_precision(),
                model.score_precision().unwrap(),
            );
        }
    }

    #[cfg(all(
        feature = "logistic",
        feature = "boosting",
        feature = "mlp",
        feature = "cnn",
        feature = "lexical",
        feature = "structural",
        feature = "hybrid",
    ))]
    #[test]
    fn complete_configuration_enables_all_experiments() {
        assert_eq!(crate::schema::enabled_experiment_count(), 10,);
    }
}
