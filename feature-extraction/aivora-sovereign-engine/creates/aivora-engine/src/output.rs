//! Validated native prediction output.
//!
//! This module exposes the result of a complete native engine
//! prediction without recalculating its numerical components.
//!
//! The original inference output retains canonical experimental
//! identity, raw logit precision, validated score, classification
//! threshold, and binary decision.
//!
//! Application-specific serialization and presentation remain
//! outside the native engine.
//!
//! # Numerical Preservation
//!
//! Single-precision logits may be widened exactly to double
//! precision for application interoperability.
//!
//! Widening does not recalculate the original mathematical output.
//!
//! Classification remains the responsibility of the canonical
//! inference library.
//!
//! # Interpretation
//!
//! A model similarity score is not automatically a calibrated
//! probability of plagiarism or academic misconduct.

use aivora_inference::{
    BinaryClass, DecisionThreshold, ExperimentId, ExperimentSchema,
    ModelFamily, ModelOutput, NativeLogit, NumericPrecision, Prediction,
    PredictionScore, RepresentationKind,
};

// ================================================================
// Unified Engine Output
// ================================================================

/// Validated prediction returned by native engine execution.
///
/// The original mathematical inference result is preserved without
/// independently reconstructing its logit, score, or class.
///
/// This type contains no source-code buffers, representation
/// vectors, model parameters, or application transport metadata.
///
/// Artifact provenance belongs to the initialized engine and
/// the corresponding trusted release or experimental manifest.
///
/// Timing measurements are maintained separately so ordinary
/// predictive execution does not require instrumentation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineOutput {
    native: ModelOutput,
}

impl EngineOutput {
    /// Wraps an existing validated native model output.
    ///
    /// No numerical transformations or classification operations
    /// are performed.
    ///
    /// This conversion preserves the inference result. It does
    /// not independently establish the artifact provenance or
    /// source-pair identity associated with that result.
    #[must_use]
    pub const fn from_model_output(native: ModelOutput) -> Self {
        Self { native }
    }

    /// Borrows the original validated native inference output.
    #[must_use]
    pub const fn as_model_output(&self) -> &ModelOutput {
        &self.native
    }

    /// Returns the original validated native inference output.
    #[must_use]
    pub const fn into_model_output(self) -> ModelOutput {
        self.native
    }

    // ============================================================
    // Experimental Identity
    // ============================================================

    /// Returns the canonical experimental configuration.
    #[must_use]
    pub const fn experiment(self) -> ExperimentId {
        self.native.experiment()
    }

    /// Returns the canonical experiment schema.
    #[must_use]
    pub const fn schema(self) -> ExperimentSchema {
        self.native.schema()
    }

    /// Returns the underlying mathematical model family.
    #[must_use]
    pub fn model_family(self) -> ModelFamily {
        self.native.model_family()
    }

    /// Returns the representation consumed by the native model.
    #[must_use]
    pub fn representation(self) -> RepresentationKind {
        self.native.representation()
    }

    // ============================================================
    // Native Numerical Output
    // ============================================================

    /// Returns the raw logit with its original numerical precision.
    #[must_use]
    pub const fn native_logit(self) -> NativeLogit {
        self.native.native_logit()
    }

    /// Returns the raw logit represented as double precision.
    ///
    /// Single-precision logits are widened exactly.
    #[must_use]
    pub fn logit(self) -> f64 {
        self.native.logit()
    }

    /// Returns the original numerical precision of the raw logit.
    #[must_use]
    pub const fn logit_precision(self) -> NumericPrecision {
        self.native.logit_precision()
    }

    /// Returns the complete validated binary prediction.
    #[must_use]
    pub const fn prediction(self) -> Prediction {
        self.native.prediction()
    }

    /// Returns the validated similarity score.
    #[must_use]
    pub const fn score(self) -> PredictionScore {
        self.native.score()
    }

    /// Returns the similarity score as a numerical value.
    ///
    /// The value is finite and belongs to the inclusive interval
    /// [0, 1].
    ///
    /// No additional sigmoid operation or rounding is performed.
    #[must_use]
    pub const fn score_value(self) -> f64 {
        self.native.score_value()
    }

    /// Returns the classification threshold used by the model.
    #[must_use]
    pub const fn threshold(self) -> DecisionThreshold {
        self.native.threshold()
    }

    /// Returns the numerical classification threshold.
    #[must_use]
    pub const fn threshold_value(self) -> f64 {
        self.native.threshold_value()
    }

    // ============================================================
    // Binary Classification
    // ============================================================

    /// Returns the validated binary classification.
    ///
    /// Classification is preserved from the original native
    /// inference output.
    #[must_use]
    pub const fn class(self) -> BinaryClass {
        self.native.class()
    }

    /// Returns the canonical numerical class identifier.
    ///
    /// Class zero represents a negative prediction.
    /// Class one represents a positive prediction.
    #[must_use]
    pub const fn class_id(self) -> u8 {
        self.native.class_id()
    }

    /// Returns whether the predicted class is positive.
    #[must_use]
    pub const fn is_positive(self) -> bool {
        self.native.is_positive()
    }

    /// Returns whether the predicted class is negative.
    #[must_use]
    pub const fn is_negative(self) -> bool {
        self.native.is_negative()
    }

    // ============================================================
    // Decision Boundary Metadata
    // ============================================================

    /// Returns the signed distance between score and threshold.
    ///
    /// A positive margin indicates a score above the threshold.
    /// A negative margin indicates a score below the threshold.
    /// A zero margin indicates exact decision-boundary equality.
    #[must_use]
    pub fn signed_margin(self) -> f64 {
        self.native.signed_margin()
    }

    /// Returns the absolute distance from the decision boundary.
    #[must_use]
    pub fn absolute_margin(self) -> f64 {
        self.native.absolute_margin()
    }

    /// Returns whether the score equals the decision threshold.
    ///
    /// Equality is determined according to the original numerical
    /// inference contract.
    #[must_use]
    pub fn is_on_boundary(self) -> bool {
        self.native.is_on_boundary()
    }

    /// Returns the canonical numerical parity tolerance.
    ///
    /// The tolerance describes cross-runtime numerical comparison.
    /// It is not a classification threshold, calibration metric,
    /// or statistical confidence interval.
    #[must_use]
    pub fn parity_tolerance(self) -> Option<f64> {
        self.native.parity_tolerance()
    }

    // ============================================================
    // Numerical Interoperability
    // ============================================================

    /// Returns the numerical prediction components.
    ///
    /// The returned tuple contains:
    ///
    /// 1. Raw logit represented as f64.
    /// 2. Validated similarity score.
    /// 3. Applied classification threshold.
    /// 4. Canonical binary class identifier.
    ///
    /// The operation performs no serialization or classification.
    #[must_use]
    pub fn numerical_components(self) -> (f64, f64, f64, u8) {
        (
            self.logit(),
            self.score_value(),
            self.threshold_value(),
            self.class_id(),
        )
    }
}

// ================================================================
// Lossless Native Output Conversion
// ================================================================

impl From<ModelOutput> for EngineOutput {
    fn from(output: ModelOutput) -> Self {
        Self::from_model_output(output)
    }
}

impl From<EngineOutput> for ModelOutput {
    fn from(output: EngineOutput) -> Self {
        output.into_model_output()
    }
}

impl From<EngineOutput> for Prediction {
    fn from(output: EngineOutput) -> Self {
        output.prediction()
    }
}

impl AsRef<ModelOutput> for EngineOutput {
    fn as_ref(&self) -> &ModelOutput {
        self.as_model_output()
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(all(test, any(feature = "e01", feature = "e03")))]
mod tests {
    use super::*;

    #[cfg(feature = "e01")]
    fn logistic_output(bias: f64, threshold: f64) -> ModelOutput {
        use aivora_inference::{InferenceModel, LogisticRegression};

        let model = LogisticRegression::<11>::try_new(
            ExperimentId::E01,
            [0.0; 11],
            bias,
            threshold,
        )
        .unwrap();

        let model = InferenceModel::from(model);

        model
            .forward_features(RepresentationKind::Lexical, &[0.0; 11])
            .unwrap()
    }

    #[cfg(feature = "e03")]
    fn mlp_output() -> ModelOutput {
        use aivora_inference::{
            InferenceModel, MlpParameterArrays, MultilayerPerceptron,
        };

        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.output_biases[0] = -0.125;

        let model =
            MultilayerPerceptron::<11>::try_new(ExperimentId::E03, arrays, 0.5)
                .unwrap();

        let model = InferenceModel::from(model);

        model
            .forward_features(RepresentationKind::Lexical, &[0.0; 11])
            .unwrap()
    }

    #[cfg(feature = "e01")]
    #[test]
    fn native_output_round_trips_without_modification() {
        let native = logistic_output(0.25, 0.5);

        let output = EngineOutput::from(native);

        assert_eq!(output.into_model_output(), native);
        assert_eq!(output.as_model_output(), &native);
    }

    #[cfg(feature = "e01")]
    #[test]
    fn logistic_logit_preserves_double_precision() {
        let native = logistic_output(0.123456789, 0.5);

        let output = EngineOutput::from(native);

        assert_eq!(output.logit().to_bits(), native.logit().to_bits(),);

        assert!(matches!(output.native_logit(), NativeLogit::F64(_),));
    }

    #[cfg(feature = "e03")]
    #[test]
    fn neural_logit_preserves_single_precision() {
        let native = mlp_output();

        let output = EngineOutput::from(native);

        assert!(matches!(output.native_logit(), NativeLogit::F32(_),));

        assert_eq!(output.native_logit().as_f32(), Some(-0.125_f32),);

        assert_eq!(output.logit().to_bits(), f64::from(-0.125_f32).to_bits(),);
    }

    #[cfg(feature = "e03")]
    #[test]
    fn neural_score_is_not_recalculated() {
        let native = mlp_output();

        let output = EngineOutput::from(native);

        assert_eq!(
            output.score_value().to_bits(),
            native.score_value().to_bits(),
        );

        assert_eq!(output.class(), native.class());
    }

    #[cfg(feature = "e01")]
    #[test]
    fn experiment_metadata_is_preserved() {
        let native = logistic_output(0.0, 0.5);

        let output = EngineOutput::from(native);

        assert_eq!(output.experiment(), ExperimentId::E01);
        assert_eq!(output.model_family(), native.model_family());
        assert_eq!(output.representation(), native.representation());

        assert_eq!(output.parity_tolerance(), native.parity_tolerance(),);
    }

    #[cfg(feature = "e01")]
    #[test]
    fn classification_boundary_is_inclusive() {
        let output = EngineOutput::from(logistic_output(0.0, 0.5));

        assert_eq!(output.score_value(), 0.5);
        assert_eq!(output.threshold_value(), 0.5);
        assert_eq!(output.class_id(), 1);

        assert!(output.is_positive());
        assert!(!output.is_negative());
        assert!(output.is_on_boundary());

        assert_eq!(output.signed_margin(), 0.0);
        assert_eq!(output.absolute_margin(), 0.0);
    }

    #[cfg(feature = "e01")]
    #[test]
    fn double_precision_threshold_is_preserved() {
        let threshold = 0.5000000000000001;

        let output = EngineOutput::from(logistic_output(0.0, threshold));

        assert_eq!(output.threshold_value().to_bits(), threshold.to_bits(),);

        assert_eq!(output.class_id(), 0);
        assert!(output.is_negative());
        assert!(!output.is_on_boundary());
        assert!(output.signed_margin() < 0.0);
    }

    #[cfg(feature = "e01")]
    #[test]
    fn positive_margin_is_preserved() {
        let output = EngineOutput::from(logistic_output(1.0, 0.5));

        assert!(output.is_positive());
        assert!(output.signed_margin() > 0.0);

        assert_eq!(output.absolute_margin(), output.signed_margin(),);
    }

    #[cfg(feature = "e01")]
    #[test]
    fn numerical_components_preserve_native_values() {
        let native = logistic_output(-0.25, 0.4);

        let output = EngineOutput::from(native);

        let (logit, score, threshold, class) = output.numerical_components();

        assert_eq!(logit.to_bits(), native.logit().to_bits());

        assert_eq!(score.to_bits(), native.score_value().to_bits(),);

        assert_eq!(threshold.to_bits(), native.threshold_value().to_bits(),);

        assert_eq!(class, native.class_id());
    }

    #[cfg(feature = "e01")]
    #[test]
    fn prediction_conversion_preserves_validated_result() {
        let native = logistic_output(0.25, 0.5);

        let output = EngineOutput::from(native);

        let prediction: Prediction = output.into();

        assert_eq!(prediction, native.prediction());
    }

    #[test]
    fn engine_output_supports_thread_safe_copy_semantics() {
        fn assert_traits<T: Copy + Send + Sync>() {}

        assert_traits::<EngineOutput>();
    }
}
