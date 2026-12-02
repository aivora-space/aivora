//! Human-readable and structured CLI output.
//!
//! This module presents verified native model metadata and
//! predictive results without changing their numerical values.
//!
//! # Presentation
//!
//! Human-readable output may use terminal color sequences and
//! rounded display percentages.
//!
//! Structured JSON output preserves native floating-point
//! values and never contains presentation escape sequences.
//!
//! # Interpretation
//!
//! A native similarity score is not automatically a calibrated
//! probability of plagiarism or academic misconduct.
//!
//! The application preserves the original native binary
//! decision, independently of display rounding.
//!
//! # Verification
//!
//! Successful comparison and inspection reports are constructed
//! using metadata from an initialized, verified native engine.
//!
//! Candidate-list output describes compiled capabilities only.
//! It does not establish that any model artifact is installed.

use std::io::{self, Write};

use serde::Serialize;

use aivora_engine::{Engine, EngineOutput, ExperimentId, format_sha256};

use crate::args::OutputFormat;
use crate::config::DeploymentOrigin;
use crate::error::{CliError, CliResult};

use crate::{OUTPUT_SCHEMA_VERSION, enabled_experiments, experiment_name};

// ================================================================
// Terminal Presentation Constants
// ================================================================

/// Aivora's primary terminal accent.
const PINK: &str = "\x1b[38;2;254;10;98m";

/// Aivora's positive-result terminal accent.
const GREEN: &str = "\x1b[38;2;200;255;0m";

/// Secondary terminal text.
const MUTED: &str = "\x1b[38;2;161;161;170m";

/// Resets terminal formatting.
const RESET: &str = "\x1b[0m";

/// Number of characters in the human-readable similarity bar.
const BAR_WIDTH: usize = 24;

// ================================================================
// Terminal Palette
// ================================================================

#[derive(Clone, Copy)]
struct Palette {
    pink: &'static str,
    green: &'static str,
    muted: &'static str,
    reset: &'static str,
}

impl Palette {
    fn new(enabled: bool) -> Self {
        if enabled {
            Self {
                pink: PINK,
                green: GREEN,
                muted: MUTED,
                reset: RESET,
            }
        } else {
            Self {
                pink: "",
                green: "",
                muted: "",
                reset: "",
            }
        }
    }
}

// ================================================================
// Experimental Capability Metadata
// ================================================================

/// Descriptive metadata for one canonical experimental candidate.
///
/// This metadata describes the experiment's mathematical
/// architecture, not the contents of an installed artifact.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ModelInfo {
    experiment_id: &'static str,
    representation: &'static str,
    model_family: &'static str,
    feature_count: Option<usize>,
    requires_vocabulary: bool,
}

impl ModelInfo {
    /// Constructs descriptive metadata for a canonical experiment.
    #[must_use]
    pub const fn for_experiment(experiment: ExperimentId) -> Self {
        let (representation, model_family, feature_count) = match experiment {
            ExperimentId::E01 => ("lexical", "logistic_regression", Some(11)),

            ExperimentId::E02 => ("lexical", "gradient_boosting", Some(11)),

            ExperimentId::E03 => ("lexical", "mlp", Some(11)),

            ExperimentId::E04 => {
                ("structural", "logistic_regression", Some(11))
            }

            ExperimentId::E05 => ("structural", "gradient_boosting", Some(11)),

            ExperimentId::E06 => ("structural", "mlp", Some(11)),

            ExperimentId::E07 => ("hybrid", "logistic_regression", Some(22)),

            ExperimentId::E08 => ("hybrid", "gradient_boosting", Some(22)),

            ExperimentId::E09 => ("hybrid", "mlp", Some(22)),

            ExperimentId::E10 => ("sequence", "siamese_cnn", None),
        };

        Self {
            experiment_id: experiment_name(experiment),
            representation,
            model_family,
            feature_count,
            requires_vocabulary: matches!(experiment, ExperimentId::E10,),
        }
    }

    /// Returns the canonical experiment identifier.
    #[must_use]
    pub const fn experiment_id(self) -> &'static str {
        self.experiment_id
    }

    /// Returns the canonical representation name.
    #[must_use]
    pub const fn representation(self) -> &'static str {
        self.representation
    }

    /// Returns the canonical model-family name.
    #[must_use]
    pub const fn model_family(self) -> &'static str {
        self.model_family
    }

    /// Returns the numerical feature count when applicable.
    ///
    /// Sequence-based models do not use a fixed numerical
    /// feature vector and return `None`.
    #[must_use]
    pub const fn feature_count(self) -> Option<usize> {
        self.feature_count
    }

    /// Returns whether the candidate requires a vocabulary.
    #[must_use]
    pub const fn requires_vocabulary(self) -> bool {
        self.requires_vocabulary
    }
}

// ================================================================
// Native Prediction Presentation
// ================================================================

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
struct Prediction {
    logit: f64,
    score: f64,
    threshold: f64,
    class_id: u8,
    classification: &'static str,
}

impl Prediction {
    /// Preserves and validates native predictive values.
    ///
    /// The supplied native classification is never replaced by
    /// a classification calculated from display values.
    fn new(
        logit: f64,
        score: f64,
        threshold: f64,
        class_id: u8,
    ) -> CliResult<Self> {
        if !logit.is_finite() {
            return Err(CliError::InvalidOutput("native logit is not finite"));
        }

        if !(0.0..=1.0).contains(&score) {
            return Err(CliError::InvalidOutput(
                "native score is outside its permitted range",
            ));
        }

        if !(0.0..=1.0).contains(&threshold) {
            return Err(CliError::InvalidOutput(
                "native threshold is outside its permitted range",
            ));
        }

        if class_id > 1 || class_id != u8::from(score >= threshold) {
            return Err(CliError::InvalidOutput(
                "native classification is inconsistent",
            ));
        }

        let classification = if class_id == 1 {
            "similar"
        } else {
            "not_similar"
        };

        Ok(Self {
            logit,
            score,
            threshold,
            class_id,
            classification,
        })
    }

    fn from_native(output: &EngineOutput) -> CliResult<Self> {
        Self::new(
            output.logit(),
            output.score_value(),
            output.threshold_value(),
            output.class_id(),
        )
    }
}

// ================================================================
// Structured Output Reports
// ================================================================

#[derive(Debug, Serialize)]
struct ComparisonReport {
    schema_version: u64,
    experiment_id: &'static str,
    prediction: Prediction,
    artifact_verified: bool,
    model_sha256: String,
}

impl ComparisonReport {
    fn from_native(engine: &Engine, output: &EngineOutput) -> CliResult<Self> {
        if output.experiment() != engine.experiment() {
            return Err(CliError::InvalidOutput(
                "prediction experiment differs from loaded model",
            ));
        }

        if output.threshold_value().to_bits()
            != engine.threshold_value().to_bits()
        {
            return Err(CliError::InvalidOutput(
                "prediction threshold differs from loaded model",
            ));
        }

        Ok(Self {
            schema_version: OUTPUT_SCHEMA_VERSION,
            experiment_id: experiment_name(engine.experiment()),
            prediction: Prediction::from_native(output)?,
            artifact_verified: true,
            model_sha256: format_sha256(engine.artifact_digest()),
        })
    }
}

#[derive(Debug, Serialize)]
struct InspectionReport {
    schema_version: u64,

    #[serde(flatten)]
    model: ModelInfo,

    deployment_origin: &'static str,
    model_sha256: String,
    artifact_verified: bool,
    vocabulary_verified: bool,
    threshold: f64,
}

impl InspectionReport {
    fn from_engine(
        engine: &Engine,
        origin: DeploymentOrigin,
    ) -> CliResult<Self> {
        let model = ModelInfo::for_experiment(engine.experiment());

        let threshold = engine.threshold_value();

        if !(0.0..=1.0).contains(&threshold) {
            return Err(CliError::InvalidOutput(
                "loaded model has an invalid threshold",
            ));
        }

        if model.requires_vocabulary() != engine.has_vocabulary() {
            return Err(CliError::InvalidOutput(
                "loaded vocabulary differs from model requirements",
            ));
        }

        Ok(Self {
            schema_version: OUTPUT_SCHEMA_VERSION,
            model,
            deployment_origin: origin.as_str(),
            model_sha256: format_sha256(engine.artifact_digest()),
            artifact_verified: true,
            vocabulary_verified: engine.has_vocabulary(),
            threshold,
        })
    }
}

#[derive(Debug, Serialize)]
struct ModelsReport {
    schema_version: u64,
    models: Vec<ModelInfo>,
}

impl ModelsReport {
    fn compiled() -> Self {
        Self {
            schema_version: OUTPUT_SCHEMA_VERSION,
            models: enabled_experiments()
                .map(ModelInfo::for_experiment)
                .collect(),
        }
    }
}

// ================================================================
// Public Comparison Output
// ================================================================

/// Writes one successful native comparison report.
///
/// The caller must supply the engine instance that produced
/// the prediction. The engine and output identities are
/// checked before presentation.
///
/// Human-readable output may use colors. JSON output never
/// uses terminal color sequences.
///
/// Output is flushed before the operation returns.
///
/// # Errors
///
/// Returns an application error when native prediction
/// metadata is invalid, serialization fails, or output
/// cannot be written or flushed.
pub fn write_comparison<W>(
    writer: &mut W,
    engine: &Engine,
    output: &EngineOutput,
    format: OutputFormat,
    color: bool,
) -> CliResult<()>
where
    W: Write,
{
    let report = ComparisonReport::from_native(engine, output)?;

    match format {
        OutputFormat::Human => {
            let rendered = render_comparison(&report, Palette::new(color));

            publish(writer, rendered.as_bytes())
        }

        OutputFormat::Json => write_json(writer, &report),
    }
}

// ================================================================
// Public Verified Model Inspection
// ================================================================

/// Writes metadata for an initialized, verified native model.
///
/// This operation does not perform a source-pair prediction.
///
/// Model paths and learned parameters are deliberately omitted
/// from the presentation.
///
/// Output is flushed before the operation returns.
///
/// # Errors
///
/// Returns an application error when model metadata is
/// inconsistent, serialization fails, or output cannot
/// be written or flushed.
pub fn write_inspection<W>(
    writer: &mut W,
    engine: &Engine,
    origin: DeploymentOrigin,
    format: OutputFormat,
    color: bool,
) -> CliResult<()>
where
    W: Write,
{
    let report = InspectionReport::from_engine(engine, origin)?;

    match format {
        OutputFormat::Human => {
            let rendered = render_inspection(&report, Palette::new(color));

            publish(writer, rendered.as_bytes())
        }

        OutputFormat::Json => write_json(writer, &report),
    }
}

// ================================================================
// Public Candidate Enumeration
// ================================================================

/// Lists the explicitly compiled experimental candidates.
///
/// Candidate enumeration does not access deployment files,
/// initialize an engine, or select a production model.
///
/// Output is flushed before the operation returns.
///
/// # Errors
///
/// Returns an application error when serialization or output
/// operations fail.
pub fn write_models<W>(
    writer: &mut W,
    format: OutputFormat,
    color: bool,
) -> CliResult<()>
where
    W: Write,
{
    let report = ModelsReport::compiled();

    match format {
        OutputFormat::Human => {
            let rendered = render_models(&report, Palette::new(color));

            publish(writer, rendered.as_bytes())
        }

        OutputFormat::Json => write_json(writer, &report),
    }
}

// ================================================================
// Human-Readable Comparison Rendering
// ================================================================

fn render_comparison(report: &ComparisonReport, palette: Palette) -> String {
    let prediction = report.prediction;

    let filled = (prediction.score * BAR_WIDTH as f64).round() as usize;

    let bar =
        format!("{}{}", "#".repeat(filled), "-".repeat(BAR_WIDTH - filled),);

    let decision_color = if prediction.class_id == 1 {
        palette.green
    } else {
        palette.muted
    };

    let classification = if prediction.class_id == 1 {
        "similar"
    } else {
        "not similar"
    };

    format!(
        concat!(
            "{pink}AIVORA{reset}\n",
            "{muted}Sovereign code intelligence{reset}\n",
            "\n",
            "Similarity score\n",
            "{green}{percentage:.2}%{reset}\n",
            "{green}[{bar}]{reset}\n",
            "\n",
            "Classification     {decision_color}",
            "{classification}{reset}\n",
            "Native score       {score}\n",
            "Decision threshold {threshold}\n",
            "Experiment         {experiment}\n",
            "Artifact           verified\n",
            "Model SHA-256      {digest}\n",
            "\n",
            "{muted}Local native execution.\n",
            "Similarity is not proof of plagiarism.{reset}\n",
        ),
        pink = palette.pink,
        green = palette.green,
        muted = palette.muted,
        reset = palette.reset,
        percentage = prediction.score * 100.0,
        bar = bar,
        decision_color = decision_color,
        classification = classification,
        score = prediction.score,
        threshold = prediction.threshold,
        experiment = report.experiment_id,
        digest = report.model_sha256,
    )
}

// ================================================================
// Human-Readable Model Inspection
// ================================================================

fn render_inspection(report: &InspectionReport, palette: Palette) -> String {
    let model = report.model;

    let features = match model.feature_count() {
        Some(count) => count.to_string(),
        None => String::from("sequence input"),
    };

    let vocabulary = if report.vocabulary_verified {
        "verified"
    } else {
        "not required"
    };

    format!(
        concat!(
            "{pink}AIVORA / MODEL INSPECTION{reset}\n",
            "\n",
            "Experiment         {experiment}\n",
            "Representation     {representation}\n",
            "Model family       {family}\n",
            "Input              {features}\n",
            "Deployment         {origin}\n",
            "Decision threshold {threshold}\n",
            "Artifact           {green}verified{reset}\n",
            "Vocabulary         {vocabulary}\n",
            "Model SHA-256      {digest}\n",
            "\n",
            "{muted}No prediction performed.{reset}\n",
        ),
        pink = palette.pink,
        green = palette.green,
        muted = palette.muted,
        reset = palette.reset,
        experiment = model.experiment_id(),
        representation = model.representation(),
        family = model.model_family(),
        features = features,
        origin = report.deployment_origin,
        threshold = report.threshold,
        vocabulary = vocabulary,
        digest = report.model_sha256,
    )
}

// ================================================================
// Human-Readable Candidate Enumeration
// ================================================================

fn render_models(report: &ModelsReport, palette: Palette) -> String {
    let mut rendered = format!(
        "{}AIVORA / COMPILED MODELS{}\n\n",
        palette.pink, palette.reset,
    );

    rendered.push_str(&format!(
        "{:<6} {:<13} {:<21} {}\n",
        "ID", "REPRESENTATION", "MODEL", "INPUT",
    ));

    for model in &report.models {
        let input = match model.feature_count() {
            Some(count) => format!("{count} features"),
            None => String::from("token sequences"),
        };

        rendered.push_str(&format!(
            "{}{:<6}{} {:<13} {:<21} {}\n",
            palette.pink,
            model.experiment_id(),
            palette.reset,
            model.representation(),
            model.model_family(),
            input,
        ));
    }

    rendered.push_str(&format!(
        concat!(
            "\n{}{} compiled candidate(s).\n",
            "Availability does not imply an installed artifact.",
            "{}\n",
        ),
        palette.muted,
        report.models.len(),
        palette.reset,
    ));

    rendered
}

// ================================================================
// Machine-Readable Output
// ================================================================

fn write_json<W, T>(writer: &mut W, report: &T) -> CliResult<()>
where
    W: Write,
    T: Serialize + ?Sized,
{
    // Finish serialization before publishing any bytes.
    let mut bytes = serde_json::to_vec(report).map_err(CliError::JsonEncode)?;

    bytes.try_reserve_exact(1)?;

    bytes.push(b'\n');

    publish(writer, &bytes)
}

// ================================================================
// Complete Output Publication
// ================================================================

fn publish<W>(writer: &mut W, bytes: &[u8]) -> CliResult<()>
where
    W: Write,
{
    writer.write_all(bytes).map_err(CliError::OutputIo)?;

    loop {
        match writer.flush() {
            Ok(()) => return Ok(()),

            Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                continue;
            }

            Err(error) => {
                return Err(CliError::OutputIo(error));
            }
        }
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::ErrorKind;

    use serde_json::{Value, json};

    // ============================================================
    // Independent Presentation Fixtures
    // ============================================================

    fn comparison_fixture(
        score: f64,
        threshold: f64,
        class: u8,
    ) -> ComparisonReport {
        ComparisonReport {
            schema_version: OUTPUT_SCHEMA_VERSION,
            experiment_id: "E01",
            prediction: Prediction::new(0.0, score, threshold, class).unwrap(),
            artifact_verified: true,
            model_sha256: "ab".repeat(32),
        }
    }

    fn inspection_fixture() -> InspectionReport {
        InspectionReport {
            schema_version: OUTPUT_SCHEMA_VERSION,
            model: ModelInfo::for_experiment(ExperimentId::E01),
            deployment_origin: "explicit",
            model_sha256: "ab".repeat(32),
            artifact_verified: true,
            vocabulary_verified: false,
            threshold: 0.5,
        }
    }

    // ============================================================
    // Canonical Candidate Metadata
    // ============================================================

    #[test]
    fn metadata_preserves_all_experiment_identities() {
        for experiment in ExperimentId::ALL {
            let info = ModelInfo::for_experiment(experiment);

            assert_eq!(info.experiment_id(), experiment_name(experiment),);
        }
    }

    #[test]
    fn lexical_models_have_eleven_features() {
        for experiment in
            [ExperimentId::E01, ExperimentId::E02, ExperimentId::E03]
        {
            let info = ModelInfo::for_experiment(experiment);

            assert_eq!(info.feature_count(), Some(11));
            assert_eq!(info.representation(), "lexical");
        }
    }

    #[test]
    fn structural_models_have_eleven_features() {
        for experiment in
            [ExperimentId::E04, ExperimentId::E05, ExperimentId::E06]
        {
            let info = ModelInfo::for_experiment(experiment);

            assert_eq!(info.feature_count(), Some(11));
            assert_eq!(info.representation(), "structural");
        }
    }

    #[test]
    fn hybrid_models_have_twenty_two_features() {
        for experiment in
            [ExperimentId::E07, ExperimentId::E08, ExperimentId::E09]
        {
            let info = ModelInfo::for_experiment(experiment);

            assert_eq!(info.feature_count(), Some(22));
            assert_eq!(info.representation(), "hybrid");
        }
    }

    #[test]
    fn cnn_uses_sequence_input_and_vocabulary() {
        let info = ModelInfo::for_experiment(ExperimentId::E10);

        assert_eq!(info.feature_count(), None);
        assert_eq!(info.model_family(), "siamese_cnn");
        assert_eq!(info.representation(), "sequence");
        assert!(info.requires_vocabulary());
    }

    #[test]
    fn only_cnn_requires_vocabulary() {
        for experiment in ExperimentId::ALL {
            assert_eq!(
                ModelInfo::for_experiment(experiment).requires_vocabulary(),
                experiment == ExperimentId::E10,
            );
        }
    }

    // ============================================================
    // Native Numerical Invariants
    // ============================================================

    #[test]
    fn prediction_preserves_original_floating_point_values() {
        let logit = -0.12345678912345678;
        let score = 0.46913578091234567;
        let threshold = 0.4586002379655838;

        let prediction = Prediction::new(logit, score, threshold, 1).unwrap();

        assert_eq!(prediction.logit.to_bits(), logit.to_bits(),);

        assert_eq!(prediction.score.to_bits(), score.to_bits(),);

        assert_eq!(prediction.threshold.to_bits(), threshold.to_bits(),);
    }

    #[test]
    fn decision_threshold_is_inclusive() {
        let prediction = Prediction::new(0.0, 0.5, 0.5, 1).unwrap();

        assert_eq!(prediction.classification, "similar");

        assert!(Prediction::new(0.0, 0.5, 0.5, 0,).is_err());
    }

    #[test]
    fn negative_classification_is_a_successful_prediction() {
        let prediction = Prediction::new(-1.0, 0.25, 0.5, 0).unwrap();

        assert_eq!(prediction.classification, "not_similar",);
    }

    #[test]
    fn nonfinite_logits_are_rejected() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(Prediction::new(value, 0.5, 0.5, 1,).is_err());
        }
    }

    #[test]
    fn invalid_scores_are_rejected() {
        for value in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(Prediction::new(0.0, value, 0.5, 1,).is_err());
        }
    }

    #[test]
    fn invalid_thresholds_are_rejected() {
        for value in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(Prediction::new(0.0, 0.5, value, 1,).is_err());
        }
    }

    #[test]
    fn nonbinary_classes_are_rejected() {
        assert!(Prediction::new(0.0, 0.5, 0.5, 2,).is_err());
    }

    // ============================================================
    // Human-Readable Rendering
    // ============================================================

    #[test]
    fn human_output_preserves_native_decision() {
        let report = comparison_fixture(0.499999999, 0.5, 0);

        let text = render_comparison(&report, Palette::new(false));

        // Display rounding does not alter the native class.
        assert!(text.contains("50.00%"));
        assert!(text.contains("not similar"));
        assert!(text.contains("0.499999999"));
    }

    #[test]
    fn human_output_disclaims_plagiarism_determination() {
        let text = render_comparison(
            &comparison_fixture(0.9, 0.5, 1),
            Palette::new(false),
        );

        assert!(text.contains("Similarity is not proof of plagiarism"),);
    }

    #[test]
    fn plain_output_contains_no_terminal_escape_sequences() {
        let text = render_comparison(
            &comparison_fixture(0.8, 0.5, 1),
            Palette::new(false),
        );

        assert!(!text.contains('\x1b'));
    }

    #[test]
    fn colored_output_uses_aivora_palette() {
        let text = render_comparison(
            &comparison_fixture(0.8, 0.5, 1),
            Palette::new(true),
        );

        assert!(text.contains(PINK));
        assert!(text.contains(GREEN));
        assert!(text.contains(RESET));
    }

    #[test]
    fn zero_score_produces_empty_similarity_bar() {
        let text = render_comparison(
            &comparison_fixture(0.0, 0.5, 0),
            Palette::new(false),
        );

        assert!(text.contains(&format!("[{}]", "-".repeat(BAR_WIDTH),)));
    }

    #[test]
    fn maximum_score_produces_full_similarity_bar() {
        let text = render_comparison(
            &comparison_fixture(1.0, 0.5, 1),
            Palette::new(false),
        );

        assert!(text.contains(&format!("[{}]", "#".repeat(BAR_WIDTH),)));
    }

    #[test]
    fn inspection_distinguishes_unrequired_vocabulary() {
        let text =
            render_inspection(&inspection_fixture(), Palette::new(false));

        assert!(text.contains("not required"));
        assert!(text.contains("No prediction performed"));
    }

    // ============================================================
    // Structured JSON Output
    // ============================================================

    #[test]
    fn comparison_json_matches_public_schema() {
        let report = comparison_fixture(0.8, 0.5, 1);

        let mut output = Vec::new();

        write_json(&mut output, &report).unwrap();

        let value: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(
            value,
            json!({
                "schema_version": 1,
                "experiment_id": "E01",
                "prediction": {
                    "logit": 0.0,
                    "score": 0.8,
                    "threshold": 0.5,
                    "class_id": 1,
                    "classification": "similar"
                },
                "artifact_verified": true,
                "model_sha256": "ab".repeat(32)
            }),
        );
    }

    #[test]
    fn json_preserves_score_and_threshold_precision() {
        let score = 0.4999999991234567;
        let threshold = 0.5;

        let report = comparison_fixture(score, threshold, 0);

        let mut output = Vec::new();

        write_json(&mut output, &report).unwrap();

        let value: Value = serde_json::from_slice(&output).unwrap();

        // JSON numeric parsers may have different conversion
        // implementations. Compare with a one-ULP-scale bound.
        let decoded = value["prediction"]["score"].as_f64().unwrap();

        assert!((decoded - score).abs() <= f64::EPSILON);

        assert_eq!(value["prediction"]["threshold"], json!(threshold),);

        assert_eq!(value["prediction"]["class_id"], json!(0),);
    }

    #[test]
    fn inspection_json_contains_verified_metadata() {
        let mut output = Vec::new();

        write_json(&mut output, &inspection_fixture()).unwrap();

        let value: Value = serde_json::from_slice(&output).unwrap();

        assert_eq!(value["experiment_id"], "E01");
        assert_eq!(value["representation"], "lexical");
        assert_eq!(value["feature_count"], 11);
        assert_eq!(value["artifact_verified"], true);
        assert_eq!(value["requires_vocabulary"], false);
    }

    #[test]
    fn json_records_end_with_one_newline() {
        let mut output = Vec::new();

        write_json(&mut output, &comparison_fixture(0.8, 0.5, 1)).unwrap();

        assert!(output.ends_with(b"\n"));

        assert_eq!(output.iter().filter(|&&byte| byte == b'\n').count(), 1,);
    }

    #[test]
    fn model_list_matches_explicit_candidate_availability() {
        let mut output = Vec::new();

        write_models(&mut output, OutputFormat::Json, false).unwrap();

        let value: Value = serde_json::from_slice(&output).unwrap();

        let models = value["models"].as_array().unwrap();

        let expected: Vec<_> =
            enabled_experiments().map(experiment_name).collect();

        let actual: Vec<_> = models
            .iter()
            .map(|model| model["experiment_id"].as_str().unwrap())
            .collect();

        assert_eq!(actual, expected);
    }

    #[test]
    fn json_model_list_ignores_color_requests() {
        let mut output = Vec::new();

        write_models(&mut output, OutputFormat::Json, true).unwrap();

        assert!(!output.contains(&0x1b));

        assert!(serde_json::from_slice::<Value>(&output).is_ok(),);
    }

    #[test]
    fn candidate_list_does_not_claim_artifact_verification() {
        let mut output = Vec::new();

        write_models(&mut output, OutputFormat::Json, false).unwrap();

        let value: Value = serde_json::from_slice(&output).unwrap();

        for model in value["models"].as_array().unwrap() {
            assert!(model.get("artifact_verified").is_none());
        }
    }

    // ============================================================
    // Output Failure and Partial Write Handling
    // ============================================================

    struct BrokenWriter;

    impl Write for BrokenWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::from(ErrorKind::BrokenPipe))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn output_failure_is_propagated() {
        assert!(matches!(
            write_models(
                &mut BrokenWriter,
                OutputFormat::Json,
                false,
            ),
            Err(CliError::OutputIo(error))
                if error.kind() == ErrorKind::BrokenPipe
        ));
    }

    #[derive(Default)]
    struct PartialWriter {
        bytes: Vec<u8>,
        flushed: bool,
    }

    impl Write for PartialWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            let count = buffer.len().min(3);

            self.bytes.extend_from_slice(&buffer[..count]);

            Ok(count)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.flushed = true;

            Ok(())
        }
    }

    #[test]
    fn partial_writes_preserve_complete_output() {
        let mut output = PartialWriter::default();

        write_models(&mut output, OutputFormat::Json, false).unwrap();

        assert!(output.flushed);

        assert!(serde_json::from_slice::<Value>(&output.bytes,).is_ok(),);
    }

    struct FlushFailureWriter;

    impl Write for FlushFailureWriter {
        fn write(&mut self, buffer: &[u8]) -> io::Result<usize> {
            Ok(buffer.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::Error::from(ErrorKind::BrokenPipe))
        }
    }

    #[test]
    fn flush_failure_is_not_reported_as_success() {
        assert!(matches!(
            write_models(&mut FlushFailureWriter, OutputFormat::Human, false,),
            Err(CliError::OutputIo(_)),
        ));
    }
}
