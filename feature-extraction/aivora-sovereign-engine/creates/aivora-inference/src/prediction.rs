//! Validated binary classification predictions.
//!
//! This module establishes the common prediction contract shared
//! by every supported native inference algorithm.
//!
//! # Responsibilities
//!
//! - Canonical binary classification identities.
//! - Validated numerical prediction scores.
//! - Validated classification thresholds.
//! - Deterministic threshold application.
//! - Immutable experimental prediction metadata.
//! - Numerical and classification parity comparison.
//!
//! # Numerical Contract
//!
//! Prediction scores and decision thresholds must be finite and
//! belong to the inclusive interval from zero to one.
//!
//! A prediction is classified as positive when its score is
//! greater than or equal to the supplied decision threshold.
//!
//! Native single-precision model scores may be widened to
//! double precision without losing their original numerical value.
//!
//! # Scientific Interpretation
//!
//! A prediction score is not necessarily a calibrated probability.
//!
//! A positive classification does not independently establish
//! plagiarism, authorship, copying or semantic equivalence.
//!
//! Decision thresholds are selected outside the inference library
//! using the approved experimental protocol.
//!
//! This module applies supplied thresholds but does not optimize
//! them.
//!
//! # Feature Independence
//!
//! Prediction metadata remains available when all optional model
//! families and representation routes are disabled.
//!
//! Constructing prediction metadata does not execute a model or
//! establish that trained parameters are available.

use std::fmt;

use crate::error::{InferenceError, InferenceResult};

use crate::schema::{
    ExperimentId, ExperimentSchema, ModelFamily, REFERENCE_THRESHOLD,
    RepresentationKind, SCORE_MAX, SCORE_MIN, THRESHOLD_MAX, THRESHOLD_MIN,
};

// ================================================================
// Canonical Binary Classification
// ================================================================

/// Canonical identifier of a negative binary classification.
pub const NEGATIVE_CLASS_ID: u8 = 0;

/// Canonical identifier of a positive binary classification.
pub const POSITIVE_CLASS_ID: u8 = 1;

/// Number of supported binary classification identities.
pub const BINARY_CLASS_COUNT: usize = 2;

/// Binary classification produced by a native similarity model.
///
/// Negative and positive classifications describe the result of
/// applying a decision threshold to a numerical model score.
///
/// They do not independently establish semantic equivalence or
/// plagiarism.
///
/// # Examples
///
/// ```
/// use aivora_inference::prediction::BinaryClass;
///
/// assert_eq!(BinaryClass::Negative.id(), 0);
/// assert_eq!(BinaryClass::Positive.id(), 1);
/// assert!(BinaryClass::Positive.is_positive());
/// ```
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BinaryClass {
    /// Negative classification.
    Negative = NEGATIVE_CLASS_ID,

    /// Positive classification.
    Positive = POSITIVE_CLASS_ID,
}

impl BinaryClass {
    /// All canonical binary classifications.
    pub const ALL: [Self; BINARY_CLASS_COUNT] =
        [Self::Negative, Self::Positive];

    /// Returns the canonical numerical classification identifier.
    #[must_use]
    pub const fn id(self) -> u8 {
        self as u8
    }

    /// Returns the stable semantic classification name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Negative => "negative",
            Self::Positive => "positive",
        }
    }

    /// Returns the human-readable similarity classification.
    ///
    /// This label describes the predicted class rather than
    /// independently verified ground truth.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Negative => "dissimilar",
            Self::Positive => "similar",
        }
    }

    /// Returns whether this is the negative classification.
    #[must_use]
    pub const fn is_negative(self) -> bool {
        matches!(self, Self::Negative)
    }

    /// Returns whether this is the positive classification.
    #[must_use]
    pub const fn is_positive(self) -> bool {
        matches!(self, Self::Positive)
    }

    /// Returns the Boolean representation of the classification.
    #[must_use]
    pub const fn as_bool(self) -> bool {
        self.is_positive()
    }

    /// Constructs a classification from a Boolean value.
    #[must_use]
    pub const fn from_bool(value: bool) -> Self {
        if value {
            Self::Positive
        } else {
            Self::Negative
        }
    }

    /// Returns the opposite binary classification.
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::Negative => Self::Positive,
            Self::Positive => Self::Negative,
        }
    }

    /// Resolves a canonical numerical classification identifier.
    ///
    /// Returns `None` for identifiers other than zero or one.
    #[must_use]
    pub const fn from_id(id: u8) -> Option<Self> {
        match id {
            NEGATIVE_CLASS_ID => Some(Self::Negative),
            POSITIVE_CLASS_ID => Some(Self::Positive),
            _ => None,
        }
    }

    /// Resolves an exact semantic classification name.
    ///
    /// Names are case-sensitive and are not trimmed.
    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "negative" => Some(Self::Negative),
            "positive" => Some(Self::Positive),
            _ => None,
        }
    }

    /// Resolves an exact similarity classification label.
    ///
    /// Labels are case-sensitive and are not trimmed.
    #[must_use]
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "dissimilar" => Some(Self::Negative),
            "similar" => Some(Self::Positive),
            _ => None,
        }
    }

    /// Validates a numerical classification identifier.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidClass`] when the supplied
    /// identifier is not a canonical binary classification.
    pub fn try_from_id(id: u8) -> InferenceResult<Self> {
        Self::from_id(id).ok_or(InferenceError::InvalidClass { actual: id })
    }
}

impl fmt::Display for BinaryClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl From<bool> for BinaryClass {
    fn from(value: bool) -> Self {
        Self::from_bool(value)
    }
}

impl From<BinaryClass> for bool {
    fn from(class: BinaryClass) -> Self {
        class.as_bool()
    }
}

impl From<BinaryClass> for u8 {
    fn from(class: BinaryClass) -> Self {
        class.id()
    }
}

impl TryFrom<u8> for BinaryClass {
    type Error = InferenceError;

    fn try_from(value: u8) -> InferenceResult<Self> {
        Self::try_from_id(value)
    }
}

// ================================================================
// Numerical Score Validation
// ================================================================

/// Validates a numerical prediction score.
///
/// A valid score is finite and belongs to the inclusive canonical
/// prediction interval.
///
/// Signed zero is accepted and preserved.
///
/// # Errors
///
/// Returns [`InferenceError::InvalidScore`] if the value is
/// non-finite or outside the supported prediction domain.
#[inline]
pub fn validate_score(value: f64) -> InferenceResult<f64> {
    if !value.is_finite() || !(SCORE_MIN..=SCORE_MAX).contains(&value) {
        return Err(InferenceError::InvalidScore);
    }

    Ok(value)
}

/// Validates a numerical classification threshold.
///
/// A valid threshold is finite and belongs to the inclusive
/// canonical decision-threshold interval.
///
/// Signed zero is accepted and preserved.
///
/// # Errors
///
/// Returns [`InferenceError::InvalidThreshold`] if the value is
/// non-finite or outside the supported threshold domain.
#[inline]
pub fn validate_threshold(value: f64) -> InferenceResult<f64> {
    if !value.is_finite() || !(THRESHOLD_MIN..=THRESHOLD_MAX).contains(&value) {
        return Err(InferenceError::InvalidThreshold);
    }

    Ok(value)
}

// ================================================================
// Validated Prediction Score
// ================================================================

/// Immutable validated numerical classification score.
///
/// The score contains exactly one double-precision numerical
/// value.
///
/// A score produced by a single-precision model can be widened
/// without losing its original numerical value.
///
/// This type does not imply probability calibration.
///
/// # Examples
///
/// ```
/// use aivora_inference::prediction::PredictionScore;
///
/// let score = PredictionScore::try_new(0.75).unwrap();
///
/// assert_eq!(score.value(), 0.75);
/// assert!(PredictionScore::try_new(1.1).is_err());
/// assert!(PredictionScore::try_new(f64::NAN).is_err());
/// ```
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct PredictionScore {
    value: f64,
}

impl PredictionScore {
    /// Minimum valid numerical prediction score.
    pub const MIN: Self = Self { value: SCORE_MIN };

    /// Maximum valid numerical prediction score.
    pub const MAX: Self = Self { value: SCORE_MAX };

    /// Constructs a validated double-precision score.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidScore`] if the value is
    /// outside the supported numerical domain.
    #[inline]
    pub fn try_new(value: f64) -> InferenceResult<Self> {
        Ok(Self {
            value: validate_score(value)?,
        })
    }

    /// Constructs a score from a single-precision model output.
    ///
    /// Widening a finite `f32` to `f64` preserves its exact
    /// numerical value.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidScore`] if the supplied
    /// score is non-finite or outside the supported domain.
    #[inline]
    pub fn try_from_f32(value: f32) -> InferenceResult<Self> {
        Self::try_new(f64::from(value))
    }

    /// Returns the validated numerical score.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.value
    }

    /// Returns the IEEE 754 binary64 representation of the score.
    #[must_use]
    pub const fn to_bits(self) -> u64 {
        self.value.to_bits()
    }

    /// Returns whether the numerical score equals zero.
    ///
    /// Both signed zero representations satisfy this predicate.
    #[must_use]
    pub const fn is_zero(self) -> bool {
        self.value == SCORE_MIN
    }

    /// Returns whether the numerical score equals one.
    #[must_use]
    pub const fn is_one(self) -> bool {
        self.value == SCORE_MAX
    }

    /// Returns whether the score is at either domain boundary.
    #[must_use]
    pub const fn is_saturated(self) -> bool {
        self.is_zero() || self.is_one()
    }

    /// Returns the complementary numerical score.
    ///
    /// This operation does not establish that the original score
    /// represents a calibrated probability.
    #[must_use]
    pub fn complement(self) -> Self {
        Self {
            value: 1.0 - self.value,
        }
    }

    /// Returns the absolute difference between two scores.
    #[must_use]
    pub fn absolute_difference(self, other: Self) -> f64 {
        (self.value - other.value).abs()
    }

    /// Returns whether two scores agree within a valid tolerance.
    ///
    /// A negative or non-finite tolerance is rejected by returning
    /// `false`.
    ///
    /// The comparison includes the tolerance boundary.
    #[must_use]
    pub fn agrees_with(self, other: Self, tolerance: f64) -> bool {
        tolerance.is_finite()
            && tolerance >= 0.0
            && self.absolute_difference(other) <= tolerance
    }

    /// Applies a validated classification threshold.
    #[must_use]
    pub const fn classify(self, threshold: DecisionThreshold) -> BinaryClass {
        BinaryClass::from_bool(self.value >= threshold.value())
    }
}

impl fmt::Display for PredictionScore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.value, f)
    }
}

impl TryFrom<f64> for PredictionScore {
    type Error = InferenceError;

    fn try_from(value: f64) -> InferenceResult<Self> {
        Self::try_new(value)
    }
}

impl TryFrom<f32> for PredictionScore {
    type Error = InferenceError;

    fn try_from(value: f32) -> InferenceResult<Self> {
        Self::try_from_f32(value)
    }
}

impl From<PredictionScore> for f64 {
    fn from(score: PredictionScore) -> Self {
        score.value()
    }
}

// ================================================================
// Validated Decision Threshold
// ================================================================

/// Immutable validated binary classification threshold.
///
/// A score equal to the threshold produces a positive
/// classification.
///
/// Threshold selection belongs to the experimental training and
/// validation pipeline.
///
/// # Examples
///
/// ```
/// use aivora_inference::prediction::{
///     BinaryClass,
///     DecisionThreshold,
///     PredictionScore,
/// };
///
/// let threshold = DecisionThreshold::try_new(0.75).unwrap();
/// let score = PredictionScore::try_new(0.75).unwrap();
///
/// assert_eq!(
///     threshold.classify(score),
///     BinaryClass::Positive,
/// );
/// ```
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct DecisionThreshold {
    value: f64,
}

impl DecisionThreshold {
    /// Minimum valid decision threshold.
    pub const MIN: Self = Self {
        value: THRESHOLD_MIN,
    };

    /// Maximum valid decision threshold.
    pub const MAX: Self = Self {
        value: THRESHOLD_MAX,
    };

    /// Conventional threshold for synthetic reference fixtures.
    ///
    /// This constant is not a substitute for the validation-based
    /// threshold selected for a trained experimental model.
    pub const REFERENCE: Self = Self {
        value: REFERENCE_THRESHOLD,
    };

    /// Constructs a validated decision threshold.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidThreshold`] if the value
    /// is non-finite or outside the supported threshold domain.
    #[inline]
    pub fn try_new(value: f64) -> InferenceResult<Self> {
        Ok(Self {
            value: validate_threshold(value)?,
        })
    }

    /// Constructs a threshold from a single-precision value.
    ///
    /// The original numerical value is preserved through exact
    /// widening to double precision.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidThreshold`] if the value
    /// is outside the supported threshold domain.
    #[inline]
    pub fn try_from_f32(value: f32) -> InferenceResult<Self> {
        Self::try_new(f64::from(value))
    }

    /// Returns the validated numerical threshold.
    #[must_use]
    pub const fn value(self) -> f64 {
        self.value
    }

    /// Returns the IEEE 754 binary64 representation.
    #[must_use]
    pub const fn to_bits(self) -> u64 {
        self.value.to_bits()
    }

    /// Returns whether this is the minimum threshold.
    #[must_use]
    pub const fn is_minimum(self) -> bool {
        self.value == THRESHOLD_MIN
    }

    /// Returns whether this is the maximum threshold.
    #[must_use]
    pub const fn is_maximum(self) -> bool {
        self.value == THRESHOLD_MAX
    }

    /// Returns whether this equals the reference threshold.
    #[must_use]
    pub const fn is_reference(self) -> bool {
        self.value == REFERENCE_THRESHOLD
    }

    /// Applies this threshold to a validated numerical score.
    ///
    /// Equality produces a positive classification.
    #[must_use]
    pub const fn classify(self, score: PredictionScore) -> BinaryClass {
        score.classify(self)
    }

    /// Validates and classifies a double-precision numerical score.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidScore`] if the supplied
    /// numerical score is invalid.
    pub fn classify_f64(self, value: f64) -> InferenceResult<BinaryClass> {
        let score = PredictionScore::try_new(value)?;

        Ok(self.classify(score))
    }

    /// Validates and classifies a single-precision numerical score.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidScore`] if the supplied
    /// numerical score is invalid.
    pub fn classify_f32(self, value: f32) -> InferenceResult<BinaryClass> {
        let score = PredictionScore::try_from_f32(value)?;

        Ok(self.classify(score))
    }

    /// Returns the signed distance from the classification boundary.
    ///
    /// A negative margin lies below the decision threshold.
    /// A positive margin lies above the decision threshold.
    ///
    /// A zero margin corresponds to a positive classification
    /// under the canonical inclusive comparison rule.
    #[must_use]
    pub fn signed_margin(self, score: PredictionScore) -> f64 {
        score.value() - self.value
    }

    /// Returns the absolute distance from the decision threshold.
    #[must_use]
    pub fn absolute_margin(self, score: PredictionScore) -> f64 {
        self.signed_margin(score).abs()
    }
}

impl fmt::Display for DecisionThreshold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.value, f)
    }
}

impl TryFrom<f64> for DecisionThreshold {
    type Error = InferenceError;

    fn try_from(value: f64) -> InferenceResult<Self> {
        Self::try_new(value)
    }
}

impl TryFrom<f32> for DecisionThreshold {
    type Error = InferenceError;

    fn try_from(value: f32) -> InferenceResult<Self> {
        Self::try_from_f32(value)
    }
}

impl From<DecisionThreshold> for f64 {
    fn from(threshold: DecisionThreshold) -> Self {
        threshold.value()
    }
}

// ================================================================
// Complete Experimental Prediction
// ================================================================

/// Immutable binary classification result for a canonical experiment.
///
/// The prediction stores a validated score, a validated threshold
/// and the canonical experimental identity.
///
/// Model family and representation identity are derived from the
/// experiment rather than stored independently.
///
/// The predicted class is derived from the score and threshold.
/// Consequently, a prediction cannot contain an independently
/// inconsistent classification field.
///
/// Constructing this value does not prove that the corresponding
/// mathematical model was executed.
///
/// # Examples
///
/// ```
/// use aivora_inference::prediction::{
///     BinaryClass,
///     Prediction,
/// };
/// use aivora_inference::schema::ExperimentId;
///
/// let prediction = Prediction::try_new(
///     ExperimentId::E01,
///     0.875,
///     0.75,
/// ).unwrap();
///
/// assert_eq!(prediction.score().value(), 0.875);
/// assert_eq!(prediction.class(), BinaryClass::Positive);
/// assert_eq!(prediction.class_id(), 1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    experiment: ExperimentId,
    score: PredictionScore,
    threshold: DecisionThreshold,
}

impl Prediction {
    /// Constructs a prediction from validated numerical components.
    ///
    /// No further numerical validation is required.
    ///
    /// Construction is independent of model-family availability.
    #[must_use]
    pub const fn new(
        experiment: ExperimentId,
        score: PredictionScore,
        threshold: DecisionThreshold,
    ) -> Self {
        Self {
            experiment,
            score,
            threshold,
        }
    }

    /// Constructs a prediction from raw double-precision values.
    ///
    /// Score validation precedes threshold validation.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidScore`] or
    /// [`InferenceError::InvalidThreshold`] when the supplied
    /// numerical components are invalid.
    pub fn try_new(
        experiment: ExperimentId,
        score: f64,
        threshold: f64,
    ) -> InferenceResult<Self> {
        let score = PredictionScore::try_new(score)?;
        let threshold = DecisionThreshold::try_new(threshold)?;

        Ok(Self::new(experiment, score, threshold))
    }

    /// Constructs a prediction from a single-precision model score.
    ///
    /// The supplied threshold retains double precision.
    ///
    /// The original model score is widened without introducing
    /// additional numerical rounding.
    ///
    /// # Errors
    ///
    /// Returns the first invalid numerical component.
    pub fn try_from_f32(
        experiment: ExperimentId,
        score: f32,
        threshold: f64,
    ) -> InferenceResult<Self> {
        let score = PredictionScore::try_from_f32(score)?;
        let threshold = DecisionThreshold::try_new(threshold)?;

        Ok(Self::new(experiment, score, threshold))
    }

    /// Returns the canonical experimental identity.
    #[must_use]
    pub const fn experiment(self) -> ExperimentId {
        self.experiment
    }

    /// Returns the canonical experimental architecture metadata.
    #[must_use]
    pub const fn schema(self) -> ExperimentSchema {
        ExperimentSchema::new(self.experiment)
    }

    /// Returns the mathematical model family.
    #[must_use]
    pub fn model_family(self) -> ModelFamily {
        self.experiment.model_family()
    }

    /// Returns the required canonical representation.
    #[must_use]
    pub fn representation(self) -> RepresentationKind {
        self.experiment.representation()
    }

    /// Returns the validated prediction score.
    #[must_use]
    pub const fn score(self) -> PredictionScore {
        self.score
    }

    /// Returns the raw double-precision prediction score.
    #[must_use]
    pub const fn score_value(self) -> f64 {
        self.score.value()
    }

    /// Returns the applied validated classification threshold.
    #[must_use]
    pub const fn threshold(self) -> DecisionThreshold {
        self.threshold
    }

    /// Returns the raw double-precision threshold value.
    #[must_use]
    pub const fn threshold_value(self) -> f64 {
        self.threshold.value()
    }

    /// Returns the canonical predicted binary class.
    #[must_use]
    pub const fn class(self) -> BinaryClass {
        self.score.classify(self.threshold)
    }

    /// Returns the canonical numerical classification identifier.
    #[must_use]
    pub const fn class_id(self) -> u8 {
        self.class().id()
    }

    /// Returns the semantic classification label.
    #[must_use]
    pub const fn class_label(self) -> &'static str {
        self.class().label()
    }

    /// Returns whether the predicted class is positive.
    #[must_use]
    pub const fn is_positive(self) -> bool {
        self.class().is_positive()
    }

    /// Returns whether the predicted class is negative.
    #[must_use]
    pub const fn is_negative(self) -> bool {
        self.class().is_negative()
    }

    /// Returns the signed distance from the decision threshold.
    #[must_use]
    pub fn signed_margin(self) -> f64 {
        self.threshold.signed_margin(self.score)
    }

    /// Returns the absolute distance from the decision threshold.
    #[must_use]
    pub fn absolute_margin(self) -> f64 {
        self.threshold.absolute_margin(self.score)
    }

    /// Returns whether the score equals the decision threshold.
    #[must_use]
    pub const fn is_on_boundary(self) -> bool {
        self.score.value() == self.threshold.value()
    }

    /// Returns a prediction with a different validated threshold.
    ///
    /// The experiment identity and original score are preserved.
    ///
    /// The predicted classification is derived from the new
    /// threshold.
    #[must_use]
    pub const fn with_threshold(self, threshold: DecisionThreshold) -> Self {
        Self {
            experiment: self.experiment,
            score: self.score,
            threshold,
        }
    }

    /// Validates and applies a different numerical threshold.
    ///
    /// # Errors
    ///
    /// Returns [`InferenceError::InvalidThreshold`] if the supplied
    /// threshold is invalid.
    pub fn try_with_threshold(self, threshold: f64) -> InferenceResult<Self> {
        Ok(self.with_threshold(DecisionThreshold::try_new(threshold)?))
    }

    /// Returns the complete stored prediction components.
    #[must_use]
    pub const fn into_parts(
        self,
    ) -> (ExperimentId, PredictionScore, DecisionThreshold) {
        (self.experiment, self.score, self.threshold)
    }

    /// Returns the canonical numerical parity tolerance.
    ///
    /// Returns `None` if the inference schema does not recognize
    /// the experiment's mathematical model family.
    #[must_use]
    pub fn parity_tolerance(self) -> Option<f64> {
        self.schema().parity_tolerance()
    }

    /// Returns whether the complete experiment is enabled.
    ///
    /// This indicates compile-time availability rather than the
    /// availability of trained model parameters.
    #[must_use]
    pub fn is_experiment_enabled(self) -> bool {
        self.schema().is_enabled()
    }

    /// Compares this prediction against an independent reference.
    ///
    /// Returns `None` when the predictions refer to different
    /// experimental identities or different decision thresholds.
    ///
    /// Numerical and classification agreement are evaluated
    /// separately using the canonical model-family tolerance.
    #[must_use]
    pub fn compare(self, reference: Self) -> Option<PredictionParity> {
        PredictionParity::compare(self, reference)
    }
}

impl fmt::Display for Prediction {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: score={}, threshold={}, class={}",
            self.experiment,
            self.score,
            self.threshold,
            self.class(),
        )
    }
}

// ================================================================
// Numerical and Classification Parity
// ================================================================

/// Comparison between native and independent reference predictions.
///
/// Numerical parity and classification parity are evaluated
/// independently.
///
/// A small numerical difference may satisfy the canonical absolute
/// tolerance while crossing a classification threshold.
///
/// This type records the observed comparison. It does not establish
/// the validity or independence of the supplied reference prediction.
///
/// # Examples
///
/// ```
/// use aivora_inference::prediction::Prediction;
/// use aivora_inference::schema::ExperimentId;
///
/// let native = Prediction::try_new(
///     ExperimentId::E01,
///     0.500000001,
///     0.5,
/// ).unwrap();
///
/// let reference = Prediction::try_new(
///     ExperimentId::E01,
///     0.499999999,
///     0.5,
/// ).unwrap();
///
/// let parity = native.compare(reference).unwrap();
///
/// assert!(parity.score_agrees());
/// assert!(!parity.class_agrees());
/// assert!(!parity.is_complete());
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PredictionParity {
    native: Prediction,
    reference: Prediction,
    tolerance: f64,
}

impl PredictionParity {
    /// Compares predictions under the canonical parity tolerance.
    ///
    /// Both predictions must refer to the same experiment and
    /// numerically equal decision thresholds.
    ///
    /// Returns `None` for incompatible metadata or an unavailable
    /// model-family parity tolerance.
    #[must_use]
    pub fn compare(native: Prediction, reference: Prediction) -> Option<Self> {
        if native.experiment() != reference.experiment()
            || native.threshold() != reference.threshold()
        {
            return None;
        }

        let tolerance = native.parity_tolerance()?;

        if !tolerance.is_finite() || tolerance < 0.0 {
            return None;
        }

        Some(Self {
            native,
            reference,
            tolerance,
        })
    }

    /// Returns the native prediction.
    #[must_use]
    pub const fn native(self) -> Prediction {
        self.native
    }

    /// Returns the independent reference prediction.
    #[must_use]
    pub const fn reference(self) -> Prediction {
        self.reference
    }

    /// Returns the shared experimental identity.
    #[must_use]
    pub const fn experiment(self) -> ExperimentId {
        self.native.experiment()
    }

    /// Returns the shared decision threshold.
    #[must_use]
    pub const fn threshold(self) -> DecisionThreshold {
        self.native.threshold()
    }

    /// Returns the applied absolute numerical tolerance.
    #[must_use]
    pub const fn tolerance(self) -> f64 {
        self.tolerance
    }

    /// Returns the signed native-minus-reference score difference.
    #[must_use]
    pub fn signed_difference(self) -> f64 {
        self.native.score_value() - self.reference.score_value()
    }

    /// Returns the absolute score difference.
    #[must_use]
    pub fn absolute_difference(self) -> f64 {
        self.native
            .score()
            .absolute_difference(self.reference.score())
    }

    /// Returns whether the numerical scores agree.
    #[must_use]
    pub fn score_agrees(self) -> bool {
        self.native
            .score()
            .agrees_with(self.reference.score(), self.tolerance)
    }

    /// Returns whether the binary classifications agree.
    #[must_use]
    pub fn class_agrees(self) -> bool {
        self.native.class() == self.reference.class()
    }

    /// Returns whether both numerical and classification parity hold.
    #[must_use]
    pub fn is_complete(self) -> bool {
        self.score_agrees() && self.class_agrees()
    }

    /// Returns whether numerical parity holds but classifications
    /// differ.
    #[must_use]
    pub fn has_boundary_disagreement(self) -> bool {
        self.score_agrees() && !self.class_agrees()
    }

    /// Returns whether the observed score difference exceeds the
    /// canonical numerical tolerance.
    #[must_use]
    pub fn exceeds_tolerance(self) -> bool {
        !self.score_agrees()
    }

    /// Returns the distance of the native prediction from its
    /// decision threshold.
    #[must_use]
    pub fn native_margin(self) -> f64 {
        self.native.absolute_margin()
    }

    /// Returns the distance of the reference prediction from its
    /// decision threshold.
    #[must_use]
    pub fn reference_margin(self) -> f64 {
        self.reference.absolute_margin()
    }

    /// Returns whether the native score lies within one numerical
    /// parity tolerance of its decision threshold.
    #[must_use]
    pub fn native_is_near_boundary(self) -> bool {
        self.native_margin() <= self.tolerance
    }

    /// Returns whether the reference score lies within one numerical
    /// parity tolerance of its decision threshold.
    #[must_use]
    pub fn reference_is_near_boundary(self) -> bool {
        self.reference_margin() <= self.tolerance
    }
}

impl fmt::Display for PredictionParity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}: absolute_difference={}, tolerance={}, \
             score_agrees={}, class_agrees={}",
            self.experiment(),
            self.absolute_difference(),
            self.tolerance,
            self.score_agrees(),
            self.class_agrees(),
        )
    }
}

// ================================================================
// Public Prediction Operations
// ================================================================

/// Applies a validated threshold to a validated prediction score.
#[must_use]
pub const fn classify(
    score: PredictionScore,
    threshold: DecisionThreshold,
) -> BinaryClass {
    score.classify(threshold)
}

/// Validates and classifies a double-precision numerical score.
///
/// Score validation precedes threshold validation.
///
/// # Errors
///
/// Returns the first invalid numerical component.
pub fn classify_f64(
    score: f64,
    threshold: f64,
) -> InferenceResult<BinaryClass> {
    let score = PredictionScore::try_new(score)?;
    let threshold = DecisionThreshold::try_new(threshold)?;

    Ok(classify(score, threshold))
}

/// Validates and classifies a single-precision numerical score.
///
/// The threshold retains double precision.
///
/// # Errors
///
/// Returns the first invalid numerical component.
pub fn classify_f32(
    score: f32,
    threshold: f64,
) -> InferenceResult<BinaryClass> {
    let score = PredictionScore::try_from_f32(score)?;
    let threshold = DecisionThreshold::try_new(threshold)?;

    Ok(classify(score, threshold))
}

/// Compares two predictions using the canonical experimental
/// parity tolerance.
///
/// Returns `None` for incompatible experimental identities,
/// thresholds or unavailable parity metadata.
#[must_use]
pub fn compare_predictions(
    native: Prediction,
    reference: Prediction,
) -> Option<PredictionParity> {
    PredictionParity::compare(native, reference)
}

// ================================================================
// Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ============================================================
    // Binary Classification Identity
    // ============================================================

    #[test]
    fn binary_class_count_is_canonical() {
        assert_eq!(BinaryClass::ALL.len(), 2);
    }

    #[test]
    fn negative_class_identifier_is_zero() {
        assert_eq!(BinaryClass::Negative.id(), 0);
    }

    #[test]
    fn positive_class_identifier_is_one() {
        assert_eq!(BinaryClass::Positive.id(), 1);
    }

    #[test]
    fn classification_storage_occupies_one_byte() {
        assert_eq!(size_of::<BinaryClass>(), 1);
    }

    #[test]
    fn binary_class_identifiers_round_trip() {
        for class in BinaryClass::ALL {
            assert_eq!(BinaryClass::from_id(class.id()), Some(class),);

            assert_eq!(BinaryClass::try_from_id(class.id()).unwrap(), class,);
        }
    }

    #[test]
    fn every_invalid_class_identifier_is_rejected() {
        for id in 2..=u8::MAX {
            assert_eq!(BinaryClass::from_id(id), None);

            assert!(matches!(
                BinaryClass::try_from_id(id),
                Err(InferenceError::InvalidClass {
                    actual,
                }) if actual == id
            ));
        }
    }

    #[test]
    fn binary_class_names_round_trip() {
        for class in BinaryClass::ALL {
            assert_eq!(BinaryClass::from_name(class.name()), Some(class),);
        }
    }

    #[test]
    fn binary_class_labels_round_trip() {
        for class in BinaryClass::ALL {
            assert_eq!(BinaryClass::from_label(class.label()), Some(class),);
        }
    }

    #[test]
    fn class_names_are_case_sensitive() {
        for name in [
            "",
            "Negative",
            "Positive",
            "NEGATIVE",
            "POSITIVE",
            " negative",
            "positive ",
            "similar",
        ] {
            assert_eq!(BinaryClass::from_name(name), None);
        }
    }

    #[test]
    fn class_labels_are_case_sensitive() {
        for label in [
            "",
            "Similar",
            "Dissimilar",
            "SIMILAR",
            " similar",
            "dissimilar ",
            "positive",
        ] {
            assert_eq!(BinaryClass::from_label(label), None);
        }
    }

    #[test]
    fn negative_class_has_canonical_label() {
        assert_eq!(BinaryClass::Negative.label(), "dissimilar",);
    }

    #[test]
    fn positive_class_has_canonical_label() {
        assert_eq!(BinaryClass::Positive.label(), "similar",);
    }

    #[test]
    fn class_predicates_are_mutually_exclusive() {
        for class in BinaryClass::ALL {
            assert_ne!(class.is_positive(), class.is_negative(),);
        }
    }

    #[test]
    fn boolean_conversion_preserves_class_identity() {
        for value in [false, true] {
            let class = BinaryClass::from_bool(value);

            assert_eq!(class.as_bool(), value);
            assert_eq!(bool::from(class), value);
            assert_eq!(BinaryClass::from(value), class);
        }
    }

    #[test]
    fn numeric_conversion_preserves_class_identity() {
        for class in BinaryClass::ALL {
            let id = u8::from(class);

            assert_eq!(BinaryClass::try_from(id).unwrap(), class,);
        }
    }

    #[test]
    fn opposite_class_changes_classification() {
        for class in BinaryClass::ALL {
            assert_ne!(class.opposite(), class);
        }
    }

    #[test]
    fn applying_opposite_twice_preserves_identity() {
        for class in BinaryClass::ALL {
            assert_eq!(class.opposite().opposite(), class,);
        }
    }

    #[test]
    fn class_display_uses_semantic_name() {
        for class in BinaryClass::ALL {
            assert_eq!(class.to_string(), class.name(),);
        }
    }

    // ============================================================
    // Prediction Score Validation
    // ============================================================

    #[test]
    fn score_accepts_zero() {
        assert_eq!(
            PredictionScore::try_new(0.0).unwrap(),
            PredictionScore::MIN,
        );
    }

    #[test]
    fn score_accepts_one() {
        assert_eq!(
            PredictionScore::try_new(1.0).unwrap(),
            PredictionScore::MAX,
        );
    }

    #[test]
    fn score_accepts_half() {
        assert_eq!(PredictionScore::try_new(0.5).unwrap().value(), 0.5,);
    }

    #[test]
    fn score_accepts_sampled_canonical_domain() {
        for step in 0..=10000 {
            let value = f64::from(step) / 10000.0;

            let score = PredictionScore::try_new(value).unwrap();

            assert_eq!(score.to_bits(), value.to_bits(),);
        }
    }

    #[test]
    fn score_rejects_negative_values() {
        for value in [-0.1, -1.0, f64::MIN] {
            assert!(matches!(
                PredictionScore::try_new(value),
                Err(InferenceError::InvalidScore)
            ));
        }
    }

    #[test]
    fn score_rejects_values_above_one() {
        for value in [1.1, 2.0, f64::MAX] {
            assert!(matches!(
                PredictionScore::try_new(value),
                Err(InferenceError::InvalidScore)
            ));
        }
    }

    #[test]
    fn score_rejects_nonfinite_values() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                PredictionScore::try_new(value),
                Err(InferenceError::InvalidScore)
            ));
        }
    }

    #[test]
    fn score_rejects_immediate_value_above_one() {
        let value = f64::from_bits(1.0_f64.to_bits() + 1);

        assert!(PredictionScore::try_new(value).is_err());
    }

    #[test]
    fn score_rejects_negative_subnormal() {
        let value = -f64::from_bits(1);

        assert!(PredictionScore::try_new(value).is_err());
    }

    #[test]
    fn score_preserves_positive_subnormal() {
        let value = f64::from_bits(1);

        assert_eq!(
            PredictionScore::try_new(value).unwrap().to_bits(),
            value.to_bits(),
        );
    }

    #[test]
    fn score_preserves_negative_zero() {
        let score = PredictionScore::try_new(-0.0).unwrap();

        assert_eq!(score.to_bits(), (-0.0_f64).to_bits(),);

        assert!(score.is_zero());
    }

    #[test]
    fn score_signed_zeros_are_numerically_equal() {
        let positive = PredictionScore::try_new(0.0).unwrap();

        let negative = PredictionScore::try_new(-0.0).unwrap();

        assert_eq!(positive, negative);

        assert_ne!(positive.to_bits(), negative.to_bits(),);
    }

    #[test]
    fn score_domain_endpoints_are_saturated() {
        assert!(PredictionScore::MIN.is_saturated());
        assert!(PredictionScore::MAX.is_saturated());
    }

    #[test]
    fn interior_score_is_not_saturated() {
        let score = PredictionScore::try_new(0.5).unwrap();

        assert!(!score.is_saturated());
        assert!(!score.is_zero());
        assert!(!score.is_one());
    }

    #[test]
    fn score_storage_is_transparent() {
        assert_eq!(size_of::<PredictionScore>(), size_of::<f64>(),);

        assert_eq!(align_of::<PredictionScore>(), align_of::<f64>(),);
    }

    #[test]
    fn score_try_from_f64_preserves_value() {
        let score = PredictionScore::try_from(0.375_f64).unwrap();

        assert_eq!(f64::from(score), 0.375);
    }

    // ============================================================
    // Single-Precision Score Conversion
    // ============================================================

    #[test]
    fn single_precision_score_widens_exactly() {
        let value = 0.123_456_7_f32;

        let score = PredictionScore::try_from_f32(value).unwrap();

        assert_eq!(score.to_bits(), f64::from(value).to_bits(),);
    }

    #[test]
    fn single_precision_score_preserves_signed_zero() {
        let score = PredictionScore::try_from_f32(-0.0).unwrap();

        assert_eq!(score.to_bits(), (-0.0_f64).to_bits(),);
    }

    #[test]
    fn single_precision_score_preserves_subnormal() {
        let value = f32::from_bits(1);

        let score = PredictionScore::try_from_f32(value).unwrap();

        assert_eq!(score.to_bits(), f64::from(value).to_bits(),);
    }

    #[test]
    fn single_precision_score_rejects_nonfinite_values() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(PredictionScore::try_from_f32(value).is_err());
        }
    }

    #[test]
    fn single_precision_score_rejects_invalid_domain() {
        for value in [-0.1_f32, 1.1_f32, f32::MIN, f32::MAX] {
            assert!(PredictionScore::try_from_f32(value).is_err());
        }
    }

    #[test]
    fn single_precision_score_try_from_matches_constructor() {
        let value = 0.625_f32;

        assert_eq!(
            PredictionScore::try_from(value).unwrap(),
            PredictionScore::try_from_f32(value).unwrap(),
        );
    }

    // ============================================================
    // Score Mathematical Properties
    // ============================================================

    #[test]
    fn complementary_boundary_scores_are_exact() {
        assert_eq!(PredictionScore::MIN.complement(), PredictionScore::MAX,);

        assert_eq!(PredictionScore::MAX.complement(), PredictionScore::MIN,);
    }

    #[test]
    fn complementary_half_score_is_half() {
        let score = PredictionScore::try_new(0.5).unwrap();

        assert_eq!(score.complement(), score);
    }

    #[test]
    fn complementary_scores_remain_in_domain() {
        for step in 0..=10000 {
            let value = f64::from(step) / 10000.0;

            let complement =
                PredictionScore::try_new(value).unwrap().complement();

            assert!(validate_score(complement.value()).is_ok());
        }
    }

    #[test]
    fn score_difference_is_symmetric() {
        let first = PredictionScore::try_new(0.25).unwrap();

        let second = PredictionScore::try_new(0.75).unwrap();

        assert_eq!(
            first.absolute_difference(second),
            second.absolute_difference(first),
        );

        assert_eq!(first.absolute_difference(second), 0.5,);
    }

    #[test]
    fn identical_scores_have_zero_difference() {
        let score = PredictionScore::try_new(0.75).unwrap();

        assert_eq!(score.absolute_difference(score), 0.0,);
    }

    #[test]
    fn score_difference_accepts_exact_tolerance() {
        let first = PredictionScore::try_new(0.25).unwrap();

        let second = PredictionScore::try_new(0.375).unwrap();

        assert!(first.agrees_with(second, 0.125));
    }

    #[test]
    fn score_difference_rejects_exceeded_tolerance() {
        let first = PredictionScore::try_new(0.25).unwrap();

        let second = PredictionScore::try_new(0.375).unwrap();

        assert!(!first.agrees_with(second, 0.0625));
    }

    #[test]
    fn score_agreement_supports_zero_tolerance() {
        let score = PredictionScore::try_new(0.75).unwrap();

        assert!(score.agrees_with(score, 0.0));

        assert!(!score.agrees_with(PredictionScore::MIN, 0.0,));
    }

    #[test]
    fn score_agreement_rejects_invalid_tolerances() {
        let score = PredictionScore::try_new(0.5).unwrap();

        for tolerance in [-0.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(!score.agrees_with(score, tolerance));
        }
    }

    #[test]
    fn score_order_matches_numerical_order() {
        let low = PredictionScore::try_new(0.25).unwrap();

        let high = PredictionScore::try_new(0.75).unwrap();

        assert!(low < high);
        assert!(high > low);
    }

    // ============================================================
    // Decision Threshold Validation
    // ============================================================

    #[test]
    fn threshold_accepts_minimum() {
        assert_eq!(
            DecisionThreshold::try_new(0.0).unwrap(),
            DecisionThreshold::MIN,
        );
    }

    #[test]
    fn threshold_accepts_maximum() {
        assert_eq!(
            DecisionThreshold::try_new(1.0).unwrap(),
            DecisionThreshold::MAX,
        );
    }

    #[test]
    fn reference_threshold_is_half() {
        assert_eq!(DecisionThreshold::REFERENCE.value(), 0.5,);
    }

    #[test]
    fn threshold_accepts_sampled_canonical_domain() {
        for step in 0..=10000 {
            let value = f64::from(step) / 10000.0;

            let threshold = DecisionThreshold::try_new(value).unwrap();

            assert_eq!(threshold.to_bits(), value.to_bits(),);
        }
    }

    #[test]
    fn threshold_rejects_negative_values() {
        for value in [-0.1, -1.0, -f64::from_bits(1)] {
            assert!(matches!(
                DecisionThreshold::try_new(value),
                Err(InferenceError::InvalidThreshold)
            ));
        }
    }

    #[test]
    fn threshold_rejects_values_above_one() {
        for value in [1.1, 2.0, f64::MAX, f64::from_bits(1.0_f64.to_bits() + 1)]
        {
            assert!(DecisionThreshold::try_new(value).is_err());
        }
    }

    #[test]
    fn threshold_rejects_nonfinite_values() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                DecisionThreshold::try_new(value),
                Err(InferenceError::InvalidThreshold)
            ));
        }
    }

    #[test]
    fn threshold_preserves_negative_zero() {
        let threshold = DecisionThreshold::try_new(-0.0).unwrap();

        assert_eq!(threshold.to_bits(), (-0.0_f64).to_bits(),);

        assert!(threshold.is_minimum());
    }

    #[test]
    fn threshold_preserves_positive_subnormal() {
        let value = f64::from_bits(1);

        let threshold = DecisionThreshold::try_new(value).unwrap();

        assert_eq!(threshold.to_bits(), value.to_bits(),);
    }

    #[test]
    fn threshold_boundary_predicates_are_exact() {
        assert!(DecisionThreshold::MIN.is_minimum());
        assert!(DecisionThreshold::MAX.is_maximum());
        assert!(DecisionThreshold::REFERENCE.is_reference());

        assert!(!DecisionThreshold::MIN.is_maximum());
        assert!(!DecisionThreshold::MAX.is_minimum());
        assert!(!DecisionThreshold::MIN.is_reference());
    }

    #[test]
    fn threshold_storage_is_transparent() {
        assert_eq!(size_of::<DecisionThreshold>(), size_of::<f64>(),);

        assert_eq!(align_of::<DecisionThreshold>(), align_of::<f64>(),);
    }

    #[test]
    fn threshold_try_from_f64_preserves_value() {
        let threshold = DecisionThreshold::try_from(0.625_f64).unwrap();

        assert_eq!(f64::from(threshold), 0.625);
    }

    #[test]
    fn threshold_single_precision_conversion_is_exact() {
        let value = 0.123_456_7_f32;

        let threshold = DecisionThreshold::try_from_f32(value).unwrap();

        assert_eq!(threshold.to_bits(), f64::from(value).to_bits(),);
    }

    #[test]
    fn threshold_single_precision_conversion_rejects_nan() {
        assert!(DecisionThreshold::try_from_f32(f32::NAN).is_err());
    }

    #[test]
    fn threshold_single_precision_try_from_matches_constructor() {
        let value = 0.625_f32;

        assert_eq!(
            DecisionThreshold::try_from(value).unwrap(),
            DecisionThreshold::try_from_f32(value).unwrap(),
        );
    }

    // ============================================================
    // Canonical Classification Rule
    // ============================================================

    #[test]
    fn score_below_threshold_is_negative() {
        assert_eq!(classify_f64(0.25, 0.5).unwrap(), BinaryClass::Negative,);
    }

    #[test]
    fn score_above_threshold_is_positive() {
        assert_eq!(classify_f64(0.75, 0.5).unwrap(), BinaryClass::Positive,);
    }

    #[test]
    fn score_equal_to_threshold_is_positive() {
        assert_eq!(classify_f64(0.5, 0.5).unwrap(), BinaryClass::Positive,);
    }

    #[test]
    fn minimum_threshold_classifies_zero_as_positive() {
        assert_eq!(classify_f64(0.0, 0.0).unwrap(), BinaryClass::Positive,);
    }

    #[test]
    fn maximum_threshold_classifies_one_as_positive() {
        assert_eq!(classify_f64(1.0, 1.0).unwrap(), BinaryClass::Positive,);
    }

    #[test]
    fn maximum_threshold_rejects_every_sampled_lower_score() {
        for step in 0..1000 {
            let score = f64::from(step) / 1000.0;

            assert_eq!(
                classify_f64(score, 1.0).unwrap(),
                BinaryClass::Negative,
            );
        }
    }

    #[test]
    fn minimum_threshold_accepts_every_sampled_score() {
        for step in 0..=1000 {
            let score = f64::from(step) / 1000.0;

            assert_eq!(
                classify_f64(score, 0.0).unwrap(),
                BinaryClass::Positive,
            );
        }
    }

    #[test]
    fn immediate_score_below_threshold_is_negative() {
        let threshold = 0.5_f64;

        let score = f64::from_bits(threshold.to_bits() - 1);

        assert_eq!(
            classify_f64(score, threshold).unwrap(),
            BinaryClass::Negative,
        );
    }

    #[test]
    fn immediate_score_above_threshold_is_positive() {
        let threshold = 0.5_f64;

        let score = f64::from_bits(threshold.to_bits() + 1);

        assert_eq!(
            classify_f64(score, threshold).unwrap(),
            BinaryClass::Positive,
        );
    }

    #[test]
    fn signed_zeros_compare_as_equal() {
        assert_eq!(classify_f64(-0.0, 0.0).unwrap(), BinaryClass::Positive,);

        assert_eq!(classify_f64(0.0, -0.0).unwrap(), BinaryClass::Positive,);
    }

    #[test]
    fn every_sampled_equal_score_is_positive() {
        for step in 0..=10000 {
            let value = f64::from(step) / 10000.0;

            assert_eq!(
                classify_f64(value, value).unwrap(),
                BinaryClass::Positive,
            );
        }
    }

    #[test]
    fn classification_matches_independent_comparison() {
        for score_step in 0..=100 {
            for threshold_step in 0..=100 {
                let score = f64::from(score_step) / 100.0;

                let threshold = f64::from(threshold_step) / 100.0;

                let expected = if score >= threshold {
                    POSITIVE_CLASS_ID
                } else {
                    NEGATIVE_CLASS_ID
                };

                assert_eq!(
                    classify_f64(score, threshold).unwrap().id(),
                    expected,
                );
            }
        }
    }

    #[test]
    fn classification_is_monotonic_for_fixed_threshold() {
        let mut observed_positive = false;

        for step in 0..=1000 {
            let score = f64::from(step) / 1000.0;

            let class = classify_f64(score, 0.625).unwrap();

            if observed_positive {
                assert!(class.is_positive());
            }

            if class.is_positive() {
                observed_positive = true;
            }
        }

        assert!(observed_positive);
    }

    #[test]
    fn increasing_threshold_cannot_create_positive_class() {
        let mut observed_negative = false;

        for step in 0..=1000 {
            let threshold = f64::from(step) / 1000.0;

            let class = classify_f64(0.375, threshold).unwrap();

            if observed_negative {
                assert!(class.is_negative());
            }

            if class.is_negative() {
                observed_negative = true;
            }
        }

        assert!(observed_negative);
    }

    #[test]
    fn classification_rejects_invalid_score() {
        assert!(matches!(
            classify_f64(f64::NAN, 0.5),
            Err(InferenceError::InvalidScore)
        ));
    }

    #[test]
    fn classification_rejects_invalid_threshold() {
        assert!(matches!(
            classify_f64(0.5, f64::NAN),
            Err(InferenceError::InvalidThreshold)
        ));
    }

    #[test]
    fn score_validation_precedes_threshold_validation() {
        assert!(matches!(
            classify_f64(f64::NAN, f64::NAN),
            Err(InferenceError::InvalidScore)
        ));
    }

    #[test]
    fn single_precision_classification_preserves_threshold_precision() {
        let score = 0.5_f32;

        let threshold = f64::from_bits(0.5_f64.to_bits() + 1);

        assert_eq!(threshold as f32, score,);

        assert_eq!(
            classify_f32(score, threshold).unwrap(),
            BinaryClass::Negative,
        );
    }

    #[test]
    fn single_precision_classification_matches_widened_score() {
        for step in 0..=1000 {
            let score = step as f32 / 1000.0;

            assert_eq!(
                classify_f32(score, 0.625).unwrap(),
                classify_f64(f64::from(score), 0.625,).unwrap(),
            );
        }
    }

    #[test]
    fn threshold_and_score_methods_agree() {
        let score = PredictionScore::try_new(0.75).unwrap();

        let threshold = DecisionThreshold::REFERENCE;

        assert_eq!(score.classify(threshold), threshold.classify(score),);

        assert_eq!(classify(score, threshold), score.classify(threshold),);
    }

    #[test]
    fn threshold_classifies_raw_double_precision_score() {
        let threshold = DecisionThreshold::REFERENCE;

        assert_eq!(
            threshold.classify_f64(0.75).unwrap(),
            BinaryClass::Positive,
        );
    }

    #[test]
    fn threshold_classifies_raw_single_precision_score() {
        let threshold = DecisionThreshold::REFERENCE;

        assert_eq!(
            threshold.classify_f32(0.25).unwrap(),
            BinaryClass::Negative,
        );
    }

    #[test]
    fn threshold_raw_classification_rejects_nan() {
        let threshold = DecisionThreshold::REFERENCE;

        assert!(threshold.classify_f64(f64::NAN).is_err());
        assert!(threshold.classify_f32(f32::NAN).is_err());
    }

    // ============================================================
    // Decision Boundary Margins
    // ============================================================

    #[test]
    fn positive_margin_matches_analytical_difference() {
        let threshold = DecisionThreshold::REFERENCE;

        let score = PredictionScore::try_new(0.75).unwrap();

        assert_eq!(threshold.signed_margin(score), 0.25);
    }

    #[test]
    fn negative_margin_matches_analytical_difference() {
        let threshold = DecisionThreshold::REFERENCE;

        let score = PredictionScore::try_new(0.25).unwrap();

        assert_eq!(threshold.signed_margin(score), -0.25);
    }

    #[test]
    fn equal_score_and_threshold_have_zero_margin() {
        let threshold = DecisionThreshold::REFERENCE;

        let score = PredictionScore::try_new(0.5).unwrap();

        assert_eq!(threshold.signed_margin(score), 0.0);
        assert_eq!(threshold.absolute_margin(score), 0.0);
    }

    #[test]
    fn absolute_margin_is_nonnegative() {
        let threshold = DecisionThreshold::REFERENCE;

        for step in 0..=1000 {
            let score =
                PredictionScore::try_new(f64::from(step) / 1000.0).unwrap();

            assert!(threshold.absolute_margin(score) >= 0.0);
        }
    }

    #[test]
    fn margin_is_bounded_by_canonical_domain() {
        for score_step in 0..=100 {
            for threshold_step in 0..=100 {
                let score =
                    PredictionScore::try_new(f64::from(score_step) / 100.0)
                        .unwrap();

                let threshold = DecisionThreshold::try_new(
                    f64::from(threshold_step) / 100.0,
                )
                .unwrap();

                let margin = threshold.signed_margin(score);

                assert!((-1.0..=1.0).contains(&margin));
            }
        }
    }

    // ============================================================
    // Complete Prediction Construction
    // ============================================================

    #[test]
    fn prediction_preserves_validated_components() {
        let score = PredictionScore::try_new(0.75).unwrap();

        let threshold = DecisionThreshold::REFERENCE;

        let prediction = Prediction::new(ExperimentId::E01, score, threshold);

        assert_eq!(prediction.experiment(), ExperimentId::E01);
        assert_eq!(prediction.score(), score);
        assert_eq!(prediction.threshold(), threshold);
    }

    #[test]
    fn prediction_accepts_every_canonical_experiment() {
        for experiment in ExperimentId::ALL {
            let prediction =
                Prediction::try_new(experiment, 0.75, 0.5).unwrap();

            assert_eq!(prediction.experiment(), experiment,);

            assert!(prediction.is_positive());
        }
    }

    #[test]
    fn prediction_rejects_invalid_score() {
        assert!(matches!(
            Prediction::try_new(ExperimentId::E01, f64::NAN, 0.5,),
            Err(InferenceError::InvalidScore)
        ));
    }

    #[test]
    fn prediction_rejects_invalid_threshold() {
        assert!(matches!(
            Prediction::try_new(ExperimentId::E01, 0.5, f64::NAN,),
            Err(InferenceError::InvalidThreshold)
        ));
    }

    #[test]
    fn prediction_validates_score_before_threshold() {
        assert!(matches!(
            Prediction::try_new(ExperimentId::E01, f64::NAN, f64::NAN,),
            Err(InferenceError::InvalidScore)
        ));
    }

    #[test]
    fn prediction_widens_neural_score_exactly() {
        let score = 0.123_456_7_f32;

        let prediction =
            Prediction::try_from_f32(ExperimentId::E10, score, 0.5).unwrap();

        assert_eq!(
            prediction.score_value().to_bits(),
            f64::from(score).to_bits(),
        );
    }

    #[test]
    fn prediction_preserves_double_precision_threshold() {
        let threshold = f64::from_bits(0.5_f64.to_bits() + 1);

        let prediction =
            Prediction::try_from_f32(ExperimentId::E10, 0.5_f32, threshold)
                .unwrap();

        assert_eq!(prediction.threshold_value().to_bits(), threshold.to_bits(),);

        assert!(prediction.is_negative());
    }

    #[test]
    fn neural_prediction_rejects_invalid_score() {
        assert!(matches!(
            Prediction::try_from_f32(ExperimentId::E10, f32::NAN, 0.5,),
            Err(InferenceError::InvalidScore)
        ));
    }

    #[test]
    fn neural_prediction_rejects_invalid_threshold() {
        assert!(matches!(
            Prediction::try_from_f32(ExperimentId::E10, 0.5, f64::NAN,),
            Err(InferenceError::InvalidThreshold)
        ));
    }

    // ============================================================
    // Experimental Identity Integration
    // ============================================================

    #[test]
    fn prediction_derives_model_family_from_experiment() {
        for experiment in ExperimentId::ALL {
            let prediction = Prediction::try_new(experiment, 0.5, 0.5).unwrap();

            assert_eq!(prediction.model_family(), experiment.model_family(),);
        }
    }

    #[test]
    fn prediction_derives_representation_from_experiment() {
        for experiment in ExperimentId::ALL {
            let prediction = Prediction::try_new(experiment, 0.5, 0.5).unwrap();

            assert_eq!(
                prediction.representation(),
                experiment.representation(),
            );
        }
    }

    #[test]
    fn prediction_schema_preserves_experiment() {
        for experiment in ExperimentId::ALL {
            let prediction = Prediction::try_new(experiment, 0.5, 0.5).unwrap();

            assert_eq!(prediction.schema().experiment(), experiment,);
        }
    }

    #[test]
    fn prediction_metadata_is_independent_of_feature_availability() {
        for experiment in ExperimentId::ALL {
            let prediction = Prediction::try_new(experiment, 0.5, 0.5).unwrap();

            assert_eq!(
                prediction.is_experiment_enabled(),
                prediction.schema().is_enabled(),
            );
        }
    }

    #[test]
    fn prediction_parity_tolerances_match_reference_contract() {
        let expected =
            [1e-8, 1e-8, 1e-5, 1e-8, 1e-8, 1e-5, 1e-8, 1e-8, 1e-5, 1e-5];

        for (experiment, tolerance) in
            ExperimentId::ALL.into_iter().zip(expected)
        {
            let prediction = Prediction::try_new(experiment, 0.5, 0.5).unwrap();

            assert_eq!(prediction.parity_tolerance(), Some(tolerance),);
        }
    }

    // ============================================================
    // Prediction Classification
    // ============================================================

    #[test]
    fn prediction_positive_class_has_consistent_metadata() {
        let prediction =
            Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        assert_eq!(prediction.class(), BinaryClass::Positive);
        assert_eq!(prediction.class_id(), 1);
        assert_eq!(prediction.class_label(), "similar");
        assert!(prediction.is_positive());
        assert!(!prediction.is_negative());
    }

    #[test]
    fn prediction_negative_class_has_consistent_metadata() {
        let prediction =
            Prediction::try_new(ExperimentId::E01, 0.25, 0.5).unwrap();

        assert_eq!(prediction.class(), BinaryClass::Negative);
        assert_eq!(prediction.class_id(), 0);
        assert_eq!(prediction.class_label(), "dissimilar");
        assert!(prediction.is_negative());
        assert!(!prediction.is_positive());
    }

    #[test]
    fn prediction_class_is_derived_from_numerical_components() {
        for score_step in 0..=100 {
            for threshold_step in 0..=100 {
                let score = f64::from(score_step) / 100.0;
                let threshold = f64::from(threshold_step) / 100.0;

                let prediction =
                    Prediction::try_new(ExperimentId::E07, score, threshold)
                        .unwrap();

                assert_eq!(prediction.is_positive(), score >= threshold,);
            }
        }
    }

    #[test]
    fn prediction_boundary_is_inclusive() {
        let prediction =
            Prediction::try_new(ExperimentId::E01, 0.625, 0.625).unwrap();

        assert!(prediction.is_on_boundary());
        assert!(prediction.is_positive());
        assert_eq!(prediction.absolute_margin(), 0.0);
    }

    #[test]
    fn prediction_signed_margin_matches_threshold() {
        let prediction =
            Prediction::try_new(ExperimentId::E01, 0.25, 0.75).unwrap();

        assert_eq!(prediction.signed_margin(), -0.5);
        assert_eq!(prediction.absolute_margin(), 0.5);
        assert!(!prediction.is_on_boundary());
    }

    // ============================================================
    // Threshold Replacement
    // ============================================================

    #[test]
    fn replacing_threshold_preserves_score_and_experiment() {
        let original =
            Prediction::try_new(ExperimentId::E09, 0.625, 0.5).unwrap();

        let changed = original.with_threshold(DecisionThreshold::MAX);

        assert_eq!(changed.experiment(), original.experiment());
        assert_eq!(changed.score(), original.score());
        assert_eq!(changed.threshold(), DecisionThreshold::MAX);
    }

    #[test]
    fn replacing_threshold_recalculates_classification() {
        let original =
            Prediction::try_new(ExperimentId::E01, 0.625, 0.5).unwrap();

        let changed = original.try_with_threshold(0.75).unwrap();

        assert!(original.is_positive());
        assert!(changed.is_negative());
    }

    #[test]
    fn replacing_threshold_does_not_mutate_original() {
        let original =
            Prediction::try_new(ExperimentId::E01, 0.625, 0.5).unwrap();

        let _changed = original.try_with_threshold(0.75).unwrap();

        assert_eq!(original.threshold_value(), 0.5);
        assert!(original.is_positive());
    }

    #[test]
    fn replacing_threshold_rejects_invalid_value() {
        let original =
            Prediction::try_new(ExperimentId::E01, 0.5, 0.5).unwrap();

        assert!(matches!(
            original.try_with_threshold(f64::NAN),
            Err(InferenceError::InvalidThreshold)
        ));
    }

    #[test]
    fn prediction_components_round_trip() {
        for experiment in ExperimentId::ALL {
            let original =
                Prediction::try_new(experiment, 0.75, 0.625).unwrap();

            let (experiment, score, threshold) = original.into_parts();

            let recovered = Prediction::new(experiment, score, threshold);

            assert_eq!(recovered, original);
        }
    }

    // ============================================================
    // Numerical Parity Comparison
    // ============================================================

    #[test]
    fn identical_predictions_have_complete_parity() {
        for experiment in ExperimentId::ALL {
            let prediction =
                Prediction::try_new(experiment, 0.75, 0.5).unwrap();

            let parity = prediction.compare(prediction).unwrap();

            assert!(parity.score_agrees());
            assert!(parity.class_agrees());
            assert!(parity.is_complete());
            assert_eq!(parity.absolute_difference(), 0.0);
        }
    }

    #[test]
    fn parity_preserves_native_and_reference_predictions() {
        let native = Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let reference =
            Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let parity = native.compare(reference).unwrap();

        assert_eq!(parity.native(), native);
        assert_eq!(parity.reference(), reference);
        assert_eq!(parity.experiment(), ExperimentId::E01);
        assert_eq!(parity.threshold(), native.threshold());
    }

    #[test]
    fn parity_uses_double_precision_model_tolerance() {
        let prediction =
            Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let parity = prediction.compare(prediction).unwrap();

        assert_eq!(parity.tolerance(), 1e-8);
    }

    #[test]
    fn parity_uses_neural_model_tolerance() {
        let prediction =
            Prediction::try_new(ExperimentId::E10, 0.75, 0.5).unwrap();

        let parity = prediction.compare(prediction).unwrap();

        assert_eq!(parity.tolerance(), 1e-5);
    }

    #[test]
    fn parity_rejects_different_experimental_identities() {
        let first = Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let second = Prediction::try_new(ExperimentId::E04, 0.75, 0.5).unwrap();

        assert!(first.compare(second).is_none());
    }

    #[test]
    fn parity_rejects_different_thresholds() {
        let first = Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let second =
            Prediction::try_new(ExperimentId::E01, 0.75, 0.625).unwrap();

        assert!(first.compare(second).is_none());
    }

    #[test]
    fn parity_accepts_numerically_equal_signed_zero_thresholds() {
        let first = Prediction::try_new(ExperimentId::E01, 0.5, -0.0).unwrap();

        let second = Prediction::try_new(ExperimentId::E01, 0.5, 0.0).unwrap();

        assert!(first.compare(second).unwrap().is_complete());
    }

    #[test]
    fn parity_accepts_small_double_precision_difference() {
        let native =
            Prediction::try_new(ExperimentId::E01, 0.750000001, 0.5).unwrap();

        let reference =
            Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let parity = native.compare(reference).unwrap();

        assert!(parity.score_agrees());
        assert!(parity.class_agrees());
        assert!(parity.is_complete());
    }

    #[test]
    fn parity_accepts_small_neural_difference() {
        let native =
            Prediction::try_new(ExperimentId::E10, 0.750001, 0.5).unwrap();

        let reference =
            Prediction::try_new(ExperimentId::E10, 0.75, 0.5).unwrap();

        assert!(native.compare(reference).unwrap().is_complete());
    }

    #[test]
    fn parity_rejects_excessive_numerical_difference() {
        let native =
            Prediction::try_new(ExperimentId::E01, 0.7501, 0.5).unwrap();

        let reference =
            Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let parity = native.compare(reference).unwrap();

        assert!(!parity.score_agrees());
        assert!(parity.exceeds_tolerance());
        assert!(parity.class_agrees());
        assert!(!parity.is_complete());
    }

    #[test]
    fn numerical_parity_can_hold_without_classification_parity() {
        let native =
            Prediction::try_new(ExperimentId::E01, 0.500000001, 0.5).unwrap();

        let reference =
            Prediction::try_new(ExperimentId::E01, 0.499999999, 0.5).unwrap();

        let parity = native.compare(reference).unwrap();

        assert!(parity.score_agrees());
        assert!(!parity.class_agrees());
        assert!(!parity.is_complete());
        assert!(parity.has_boundary_disagreement());
    }

    #[test]
    fn classification_disagreement_can_exceed_tolerance() {
        let native = Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let reference =
            Prediction::try_new(ExperimentId::E01, 0.25, 0.5).unwrap();

        let parity = native.compare(reference).unwrap();

        assert!(!parity.score_agrees());
        assert!(!parity.class_agrees());
        assert!(!parity.has_boundary_disagreement());
        assert!(parity.exceeds_tolerance());
    }

    #[test]
    fn parity_detects_exact_threshold_crossing() {
        let native = Prediction::try_new(ExperimentId::E01, 0.5, 0.5).unwrap();

        let reference = Prediction::try_new(
            ExperimentId::E01,
            f64::from_bits(0.5_f64.to_bits() - 1),
            0.5,
        )
        .unwrap();

        let parity = native.compare(reference).unwrap();

        assert!(parity.score_agrees());
        assert!(parity.has_boundary_disagreement());
        assert!(parity.native_is_near_boundary());
        assert!(parity.reference_is_near_boundary());
    }

    #[test]
    fn parity_signed_difference_preserves_direction() {
        let first = Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let second = Prediction::try_new(ExperimentId::E01, 0.25, 0.5).unwrap();

        let forward = first.compare(second).unwrap();
        let reverse = second.compare(first).unwrap();

        assert_eq!(forward.signed_difference(), 0.5);
        assert_eq!(reverse.signed_difference(), -0.5);
    }

    #[test]
    fn parity_absolute_difference_is_symmetric() {
        let first = Prediction::try_new(ExperimentId::E10, 0.75, 0.5).unwrap();

        let second = Prediction::try_new(ExperimentId::E10, 0.25, 0.5).unwrap();

        assert_eq!(
            first.compare(second).unwrap().absolute_difference(),
            second.compare(first).unwrap().absolute_difference(),
        );
    }

    #[test]
    fn parity_margin_metadata_matches_predictions() {
        let native = Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let reference =
            Prediction::try_new(ExperimentId::E01, 0.625, 0.5).unwrap();

        let parity = native.compare(reference).unwrap();

        assert_eq!(parity.native_margin(), 0.25);
        assert_eq!(parity.reference_margin(), 0.125);
    }

    #[test]
    fn predictions_far_from_threshold_are_not_near_boundary() {
        let prediction =
            Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let parity = prediction.compare(prediction).unwrap();

        assert!(!parity.native_is_near_boundary());
        assert!(!parity.reference_is_near_boundary());
    }

    #[test]
    fn free_parity_operation_matches_prediction_method() {
        let native = Prediction::try_new(ExperimentId::E10, 0.75, 0.5).unwrap();

        let reference =
            Prediction::try_new(ExperimentId::E10, 0.750001, 0.5).unwrap();

        assert_eq!(
            compare_predictions(native, reference),
            native.compare(reference),
        );
    }

    // ============================================================
    // Activation Integration
    // ============================================================

    #[test]
    fn logistic_activation_produces_valid_prediction() {
        let score = crate::activation::sigmoid_f64(0.0).unwrap();

        let prediction =
            Prediction::try_new(ExperimentId::E01, score, 0.5).unwrap();

        assert_eq!(prediction.score_value(), 0.5);
        assert!(prediction.is_positive());
    }

    #[test]
    fn neural_activation_produces_valid_prediction() {
        let score = crate::activation::sigmoid_f32(0.0).unwrap();

        let prediction =
            Prediction::try_from_f32(ExperimentId::E10, score, 0.5).unwrap();

        assert_eq!(prediction.score_value(), 0.5);
        assert!(prediction.is_positive());
    }

    #[test]
    fn saturated_activations_remain_valid_predictions() {
        for logit in [-1000.0, 1000.0] {
            let score = crate::activation::sigmoid_f64(logit).unwrap();

            let prediction =
                Prediction::try_new(ExperimentId::E01, score, 0.5).unwrap();

            assert!(prediction.score().is_saturated());
        }
    }

    // ============================================================
    // Diagnostic Integration
    // ============================================================

    #[test]
    fn invalid_score_uses_canonical_diagnostic_code() {
        let error = PredictionScore::try_new(f64::NAN).unwrap_err();

        assert_eq!(error.code(), crate::error::INVALID_SCORE_CODE,);

        assert!(error.is_prediction_error());
    }

    #[test]
    fn invalid_threshold_uses_canonical_diagnostic_code() {
        let error = DecisionThreshold::try_new(f64::NAN).unwrap_err();

        assert_eq!(error.code(), crate::error::INVALID_THRESHOLD_CODE,);

        assert!(error.is_prediction_error());
    }

    #[test]
    fn invalid_class_uses_canonical_diagnostic_code() {
        let error = BinaryClass::try_from_id(2).unwrap_err();

        assert_eq!(error.code(), crate::error::INVALID_CLASS_CODE,);

        assert!(error.is_prediction_error());
    }

    #[test]
    fn prediction_display_contains_experimental_identity() {
        let prediction =
            Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let display = prediction.to_string();

        assert!(display.contains(&ExperimentId::E01.to_string(),));

        assert!(display.contains("score=0.75"));
        assert!(display.contains("threshold=0.5"));
        assert!(display.contains("class=positive"));
    }

    #[test]
    fn parity_display_contains_agreement_metadata() {
        let prediction =
            Prediction::try_new(ExperimentId::E01, 0.75, 0.5).unwrap();

        let display = prediction.compare(prediction).unwrap().to_string();

        assert!(display.contains("score_agrees=true"));
        assert!(display.contains("class_agrees=true"));
    }

    // ============================================================
    // Ownership and Deterministic Execution
    // ============================================================

    #[test]
    fn prediction_types_support_thread_safe_copy_semantics() {
        fn assert_type<T: Copy + Send + Sync>() {}

        assert_type::<BinaryClass>();
        assert_type::<PredictionScore>();
        assert_type::<DecisionThreshold>();
        assert_type::<Prediction>();
        assert_type::<PredictionParity>();
    }

    #[test]
    fn repeated_prediction_construction_is_deterministic() {
        let expected =
            Prediction::try_new(ExperimentId::E07, 0.75, 0.625).unwrap();

        for _ in 0..1000 {
            let actual =
                Prediction::try_new(ExperimentId::E07, 0.75, 0.625).unwrap();

            assert_eq!(actual, expected);
            assert_eq!(actual.class(), expected.class());
        }
    }

    #[test]
    fn independent_threads_produce_identical_predictions() {
        fn fixture() -> Prediction {
            Prediction::try_new(ExperimentId::E10, 0.875, 0.625).unwrap()
        }

        let expected = fixture();

        let handles: Vec<_> =
            (0..8).map(|_| std::thread::spawn(fixture)).collect();

        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected,);
        }
    }
}
