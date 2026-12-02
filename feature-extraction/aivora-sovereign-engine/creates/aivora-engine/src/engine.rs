//! Unified native source-to-prediction execution engine.
//!
//! This module coordinates verified model initialization,
//! canonical representation extraction, and native inference.
//!
//! The engine does not implement independent lexical, structural,
//! sequence-encoding, or machine-learning algorithms.
//!
//! All mathematical execution is delegated to the canonical
//! representation and inference libraries.
//!
//! # Initialization
//!
//! An engine is initialized from a validated configuration and
//! an independently trusted native model artifact.
//!
//! Initialization verifies artifact integrity, experimental
//! identity, representation availability, and vocabulary
//! compatibility.
//!
//! Initialized model parameters and vocabulary remain owned by
//! the engine and are reused across independent predictions.
//!
//! # Prediction
//!
//! Every prediction follows one canonical execution pipeline:
//!
//! 1. Validate the borrowed source pair.
//! 2. Construct the required canonical representation.
//! 3. Execute the native mathematical model.
//! 4. Preserve the validated native prediction.
//!
//! # Instrumentation
//!
//! Ordinary and measured predictions share one private generic
//! execution function.
//!
//! Ordinary predictions perform no instrumentation clock reads.
//! Measured predictions preserve stage and total durations,
//! including durations associated with operational failures.
//!
//! # Security
//!
//! Source fragments are treated strictly as data and are never
//! executed.
//!
//! This module does not perform network requests, fit vocabularies,
//! train models, optimize thresholds, or retain source fragments.
//!
//! The caller remains responsible for providing trusted artifact
//! locations and independently established integrity metadata.

use std::fmt;

#[cfg(feature = "cnn")]
use std::fs::File;

#[cfg(feature = "cnn")]
use std::io::{self, Read};

use aivora_inference::{
    ArtifactDigest, DecisionThreshold, ExperimentId, ExperimentSchema,
    InferenceModel, ModelFamily, RepresentationKind, load_verified_model,
};

use aivora_representation::representation::{
    RepresentationContext, represent_experiment,
};

#[cfg(feature = "cnn")]
use aivora_representation::vocabulary::Vocabulary;

use crate::config::EngineConfig;
use crate::error::{EngineError, EngineResult};
use crate::input::SourcePair;
use crate::instrumentation::{
    ExecutionStage, MeasuredPrediction, NoopObserver, StageObserver,
    TimingObserver,
};
use crate::output::EngineOutput;

// ================================================================
// Internal Resource Constants
// ================================================================

/// Maximum stack-buffer size used for vocabulary artifact reads.
///
/// The complete vocabulary document remains subject to the
/// configured serialized artifact size limit.
#[cfg(feature = "cnn")]
const VOCABULARY_READ_BUFFER_BYTES: usize = 8 * 1024;

// ================================================================
// Native Engine
// ================================================================

/// Initialized native source-code similarity engine.
///
/// The engine owns one verified mathematical model and its
/// corresponding immutable initialization configuration.
///
/// Sequence-based models additionally own a validated vocabulary.
///
/// Predictions borrow the initialized engine and do not modify
/// learned parameters or classification thresholds.
///
/// # Artifact Provenance
///
/// Engine construction requires a trusted artifact digest.
///
/// The engine does not expose a public constructor that accepts
/// an arbitrary unverified model.
///
/// # Conditional Compilation
///
/// Model and representation availability depend on the selected
/// Cargo feature configuration.
///
/// A model artifact must match the explicitly configured
/// experimental identity.
///
/// # Resource Ownership
///
/// The engine retains model and vocabulary storage but does not
/// retain submitted source fragments or per-request intermediate
/// representations.
///
/// The engine performs no implicit representation caching.
pub struct Engine {
    config: EngineConfig,
    model: InferenceModel,

    #[cfg(feature = "cnn")]
    vocabulary: Option<Vocabulary>,
}

// ================================================================
// Initialization
// ================================================================

impl Engine {
    /// Initializes an engine from a verified native model artifact.
    ///
    /// Initialization performs configuration validation before
    /// opening the model artifact.
    ///
    /// The artifact is loaded through the canonical inference
    /// library using the independently trusted SHA-256 digest
    /// and configured resource limits.
    ///
    /// Model identity is validated before any vocabulary loading
    /// operation is performed.
    ///
    /// Sequence-based models require a vocabulary matching the
    /// identity recorded in the verified model artifact.
    ///
    /// # Errors
    ///
    /// Returns a typed engine error when:
    ///
    /// - The configuration is invalid.
    /// - The model artifact cannot be loaded or verified.
    /// - The loaded experiment differs from the expected experiment.
    /// - The required representation route is unavailable.
    /// - The vocabulary is missing, invalid, or incompatible.
    /// - A configured artifact resource limit is exceeded.
    ///
    /// # Initialization Cost
    ///
    /// Artifact loading, integrity verification, and vocabulary
    /// deserialization are initialization operations.
    ///
    /// They are excluded from steady-state prediction timing.
    pub fn load(config: EngineConfig) -> EngineResult<Self> {
        config.validate()?;

        let model = load_verified_model(
            config.artifact_path(),
            config.artifact_digest(),
            config.artifact_limits(),
        )
        .map_err(EngineError::Artifact)?;

        validate_model_identity(config.experiment(), &model)?;

        model
            .validate_representation_route()
            .map_err(EngineError::Artifact)?;

        #[cfg(feature = "cnn")]
        let vocabulary = initialize_vocabulary(&config, &model)?;

        let engine = Self {
            config,
            model,

            #[cfg(feature = "cnn")]
            vocabulary,
        };

        engine
            .representation_context()
            .validate_for_experiment(engine.experiment())?;

        Ok(engine)
    }
}

// ================================================================
// Immutable Engine Metadata
// ================================================================

impl Engine {
    /// Borrows the validated initialization configuration.
    #[must_use]
    pub const fn config(&self) -> &EngineConfig {
        &self.config
    }

    /// Returns the canonical experimental identity.
    #[must_use]
    pub fn experiment(&self) -> ExperimentId {
        self.model.experiment()
    }

    /// Returns the canonical experiment schema.
    #[must_use]
    pub fn schema(&self) -> ExperimentSchema {
        self.model.schema()
    }

    /// Returns the underlying mathematical model family.
    #[must_use]
    pub fn model_family(&self) -> ModelFamily {
        self.model.model_family()
    }

    /// Returns the representation required by the initialized model.
    #[must_use]
    pub fn representation(&self) -> RepresentationKind {
        self.model.representation()
    }

    /// Returns the independently trusted model artifact digest.
    #[must_use]
    pub const fn artifact_digest(&self) -> &ArtifactDigest {
        self.config.artifact_digest()
    }

    /// Returns the classification threshold stored in the
    /// verified native model artifact.
    #[must_use]
    pub fn threshold(&self) -> DecisionThreshold {
        self.model.threshold()
    }

    /// Returns the numerical classification threshold.
    #[must_use]
    pub fn threshold_value(&self) -> f64 {
        self.model.threshold_value()
    }

    /// Returns the number of learned numerical model parameters.
    ///
    /// This quantity does not represent serialized artifact size,
    /// executable distribution size, or process memory consumption.
    #[must_use]
    pub fn parameter_count(&self) -> usize {
        self.model.parameter_count()
    }

    /// Returns whether the initialized model requires a vocabulary.
    #[must_use]
    pub fn requires_vocabulary(&self) -> bool {
        self.model.requires_vocabulary()
    }

    /// Returns whether a vocabulary is loaded into this engine.
    ///
    /// Builds without CNN support always return false.
    #[must_use]
    pub fn has_vocabulary(&self) -> bool {
        #[cfg(feature = "cnn")]
        {
            self.vocabulary.is_some()
        }

        #[cfg(not(feature = "cnn"))]
        {
            false
        }
    }

    /// Borrows the verified vocabulary when present.
    ///
    /// This operation is available only in builds containing
    /// CNN support.
    #[cfg(feature = "cnn")]
    #[must_use]
    pub fn vocabulary(&self) -> Option<&Vocabulary> {
        self.vocabulary.as_ref()
    }

    /// Constructs the representation context required by the
    /// initialized model.
    ///
    /// Vocabulary storage is borrowed rather than cloned.
    fn representation_context(&self) -> RepresentationContext<'_> {
        #[cfg(feature = "cnn")]
        if let Some(vocabulary) = self.vocabulary.as_ref() {
            return RepresentationContext::with_vocabulary(vocabulary);
        }

        RepresentationContext::new()
    }
}

// ================================================================
// Ordinary Native Prediction
// ================================================================

impl Engine {
    /// Executes a complete native prediction.
    ///
    /// The supplied source pair is validated inside the prediction
    /// pipeline.
    ///
    /// Only the representation required by the initialized model
    /// is constructed.
    ///
    /// No instrumentation clock reads are performed.
    ///
    /// # Errors
    ///
    /// Returns a typed operational error when source validation,
    /// representation extraction, or native inference fails.
    pub fn predict(&self, pair: SourcePair<'_>) -> EngineResult<EngineOutput> {
        let mut observer = NoopObserver;

        self.execute(pair, &mut observer)
    }

    /// Executes a prediction from two borrowed UTF-8 source strings.
    ///
    /// Source-size validation and representation-specific
    /// validation remain mandatory.
    ///
    /// # Errors
    ///
    /// Returns a typed operational error when any predictive
    /// execution stage fails.
    pub fn predict_text(
        &self,
        first: &str,
        second: &str,
    ) -> EngineResult<EngineOutput> {
        self.predict(SourcePair::from_text(first, second))
    }

    /// Executes a prediction from two borrowed source byte buffers.
    ///
    /// UTF-8 validation is performed inside the execution pipeline.
    ///
    /// # Errors
    ///
    /// Returns a typed operational error when any predictive
    /// execution stage fails.
    pub fn predict_bytes(
        &self,
        first: &[u8],
        second: &[u8],
    ) -> EngineResult<EngineOutput> {
        self.predict(SourcePair::new(first, second))
    }
}

// ================================================================
// Instrumented Native Prediction
// ================================================================

impl Engine {
    /// Executes a complete instrumented native prediction.
    ///
    /// The mathematical execution path is identical to the ordinary
    /// prediction operation.
    ///
    /// The returned value preserves the predictive result and
    /// native timing report, including measurements associated
    /// with failed prediction attempts.
    ///
    /// Initialization, source transport, output serialization,
    /// and terminal output are outside the measured interval.
    pub fn predict_measured(&self, pair: SourcePair<'_>) -> MeasuredPrediction {
        let mut observer = TimingObserver::start();

        let result = self.execute(pair, &mut observer);

        let timings = observer.finish();

        MeasuredPrediction::new(result, timings)
    }

    /// Executes an instrumented prediction from UTF-8 source text.
    pub fn predict_text_measured(
        &self,
        first: &str,
        second: &str,
    ) -> MeasuredPrediction {
        self.predict_measured(SourcePair::from_text(first, second))
    }

    /// Executes an instrumented prediction from source byte buffers.
    pub fn predict_bytes_measured(
        &self,
        first: &[u8],
        second: &[u8],
    ) -> MeasuredPrediction {
        self.predict_measured(SourcePair::new(first, second))
    }
}

// ================================================================
// Shared Canonical Execution Pipeline
// ================================================================

impl Engine {
    /// Executes the shared native prediction pipeline.
    ///
    /// The observer type determines whether timing information
    /// is collected.
    ///
    /// Mathematical representation and inference logic are
    /// independent of the selected observation policy.
    ///
    /// Every successfully entered stage executes exactly once.
    ///
    /// A failed stage terminates predictive execution immediately.
    #[inline]
    fn execute<O: StageObserver>(
        &self,
        pair: SourcePair<'_>,
        observer: &mut O,
    ) -> EngineResult<EngineOutput> {
        // --------------------------------------------------------
        // Stage 1: canonical source validation
        // --------------------------------------------------------

        let validated =
            observer.observe(ExecutionStage::Validation, || pair.validate())?;

        // --------------------------------------------------------
        // Stage 2: canonical representation extraction
        // --------------------------------------------------------

        let representation =
            observer.observe(ExecutionStage::Representation, || {
                let context = self.representation_context();

                represent_experiment(
                    self.experiment(),
                    validated.first(),
                    validated.second(),
                    &context,
                )
                .map_err(EngineError::Representation)
            })?;

        // --------------------------------------------------------
        // Stage 3: native inference and prediction construction
        // --------------------------------------------------------

        observer.observe(ExecutionStage::Inference, || {
            let native = self.model.forward_input(&representation)?;

            Ok(EngineOutput::from_model_output(native))
        })
    }
}

// ================================================================
// Model Identity Verification
// ================================================================

/// Validates the loaded native model against the configured
/// experimental identity.
///
/// Equal feature dimensions do not establish semantic identity.
fn validate_model_identity(
    expected: ExperimentId,
    model: &InferenceModel,
) -> EngineResult<()> {
    let actual = model.experiment();

    if actual != expected {
        return Err(EngineError::ExperimentMismatch { expected, actual });
    }

    Ok(())
}

// ================================================================
// Vocabulary Initialization
// ================================================================

/// Loads and verifies the vocabulary required by a native model.
///
/// Vocabulary identity is checked against the verified model
/// artifact rather than inferred from its filesystem location.
#[cfg(feature = "cnn")]
fn initialize_vocabulary(
    config: &EngineConfig,
    model: &InferenceModel,
) -> EngineResult<Option<Vocabulary>> {
    match (model.requires_vocabulary(), config.vocabulary_path()) {
        (false, None) => Ok(None),

        (false, Some(_)) => Err(EngineError::UnexpectedVocabulary),

        (true, None) => Err(EngineError::MissingVocabulary),

        (true, Some(path)) => {
            let expected = model
                .vocabulary_digest()
                .ok_or(EngineError::VocabularyMismatch)?;

            let file = File::open(path).map_err(EngineError::VocabularyIo)?;

            let bytes =
                read_bounded_vocabulary(file, config.max_vocabulary_bytes())?;

            let vocabulary = Vocabulary::from_json_bytes(&bytes)?;

            if vocabulary.digest() != expected {
                return Err(EngineError::VocabularyMismatch);
            }

            Ok(Some(vocabulary))
        }
    }
}

// ================================================================
// Bounded Vocabulary Reading
// ================================================================

/// Reads a complete serialized vocabulary with a strict size limit.
///
/// The reader is allowed to produce at most one additional byte
/// beyond the remaining limit in order to detect oversized input.
///
/// The byte buffer never stores content exceeding the configured
/// maximum.
///
/// Collection reservations are performed through fallible
/// allocation operations.
///
/// Interrupted read operations are retried.
///
/// # Errors
///
/// Returns a typed I/O, allocation, or vocabulary-size error.
#[cfg(feature = "cnn")]
fn read_bounded_vocabulary<R: Read>(
    mut reader: R,
    maximum_bytes: usize,
) -> EngineResult<Vec<u8>> {
    let mut bytes = Vec::new();

    let mut buffer = [0_u8; VOCABULARY_READ_BUFFER_BYTES];

    loop {
        let remaining = maximum_bytes - bytes.len();

        // Request at most one byte beyond the remaining limit.
        //
        // Bounding before addition prevents integer overflow,
        // including when the supplied maximum is usize::MAX.
        let requested = remaining.min(buffer.len() - 1) + 1;

        let count = match reader.read(&mut buffer[..requested]) {
            Ok(count) => count,

            Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                continue;
            }

            Err(error) => {
                return Err(EngineError::VocabularyIo(error));
            }
        };

        if count == 0 {
            return Ok(bytes);
        }

        if count > requested {
            let error = io::Error::new(
                io::ErrorKind::InvalidData,
                "reader returned an invalid byte count",
            );

            return Err(EngineError::VocabularyIo(error));
        }

        if count > remaining {
            return Err(EngineError::VocabularyTooLarge { maximum_bytes });
        }

        bytes.try_reserve_exact(count)?;

        bytes.extend_from_slice(&buffer[..count]);
    }
}

// ================================================================
// Diagnostic Formatting
// ================================================================

impl fmt::Debug for Engine {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Engine")
            .field("experiment", &self.experiment())
            .field("model_family", &self.model_family())
            .field("representation", &self.representation())
            .field("parameter_count", &self.parameter_count())
            .field("has_vocabulary", &self.has_vocabulary())
            .finish_non_exhaustive()
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ============================================================
    // Engine Ownership
    // ============================================================

    #[test]
    fn engine_supports_thread_safe_ownership() {
        fn assert_traits<T: Send + Sync>() {}

        assert_traits::<Engine>();
    }

    // ============================================================
    // Verified Model Integration Fixtures
    // ============================================================

    #[cfg(any(feature = "e01", feature = "e04"))]
    mod logistic_fixtures {
        use super::*;

        use std::fs;
        use std::path::PathBuf;
        use std::sync::atomic::{AtomicU64, Ordering};

        use aivora_inference::{
            ArtifactLimits, LogisticRegression, serialize_model,
        };

        use crate::config::ArtifactIdentity;

        #[cfg(feature = "e01")]
        use crate::error::SourceSide;

        static FIXTURE_COUNTER: AtomicU64 = AtomicU64::new(0);

        struct FixtureDirectory {
            path: PathBuf,
        }

        impl FixtureDirectory {
            fn new() -> Self {
                loop {
                    let sequence =
                        FIXTURE_COUNTER.fetch_add(1, Ordering::Relaxed);

                    let path = std::env::temp_dir().join(format!(
                        "aivora-engine-{}-{sequence}",
                        std::process::id(),
                    ));

                    match fs::create_dir(&path) {
                        Ok(()) => return Self { path },

                        Err(error)
                            if error.kind()
                                == std::io::ErrorKind::AlreadyExists =>
                        {
                            continue;
                        }

                        Err(error) => {
                            panic!("cannot create fixture directory: {error}");
                        }
                    }
                }
            }
        }

        impl Drop for FixtureDirectory {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.path);
            }
        }

        fn fixture(
            experiment: ExperimentId,
        ) -> (FixtureDirectory, EngineConfig) {
            let directory = FixtureDirectory::new();

            let model = LogisticRegression::<11>::try_new(
                experiment, [1.0; 11], -5.0, 0.5,
            )
            .unwrap();

            let model = InferenceModel::from(model);

            let artifact =
                serialize_model(&model, ArtifactLimits::RESEARCH).unwrap();

            let path = directory.path.join("model.bin");

            artifact.save_new(&path).unwrap();

            let identity =
                ArtifactIdentity::new(path, artifact.file_digest()).unwrap();

            let config = EngineConfig::new(experiment, identity, None).unwrap();

            (directory, config)
        }

        #[cfg(feature = "e01")]
        fn lexical_engine() -> (FixtureDirectory, Engine) {
            let (directory, config) = fixture(ExperimentId::E01);

            let engine = Engine::load(config).unwrap();

            (directory, engine)
        }

        #[cfg(feature = "e01")]
        #[test]
        fn verified_engine_preserves_experiment_metadata() {
            let (_directory, engine) = lexical_engine();

            assert_eq!(engine.experiment(), ExperimentId::E01,);

            assert_eq!(engine.representation(), RepresentationKind::Lexical,);

            assert_eq!(engine.parameter_count(), 12);
            assert_eq!(engine.threshold_value(), 0.5);

            assert!(!engine.requires_vocabulary());
            assert!(!engine.has_vocabulary());
        }

        #[cfg(feature = "e01")]
        #[test]
        fn artifact_digest_is_preserved_after_initialization() {
            let (_directory, config) = fixture(ExperimentId::E01);

            let expected = *config.artifact_digest();

            let engine = Engine::load(config).unwrap();

            assert_eq!(engine.artifact_digest(), &expected);
        }

        #[cfg(feature = "e01")]
        #[test]
        fn incorrect_trusted_digest_is_rejected() {
            let (_directory, config) = fixture(ExperimentId::E01);

            let mut wrong_digest = *config.artifact_digest();

            wrong_digest[0] ^= 1;

            let identity =
                ArtifactIdentity::new(config.artifact_path(), wrong_digest)
                    .unwrap();

            let invalid =
                EngineConfig::new(ExperimentId::E01, identity, None).unwrap();

            assert!(matches!(
                Engine::load(invalid),
                Err(EngineError::Artifact(_)),
            ));
        }

        #[cfg(feature = "e01")]
        #[test]
        fn corrupted_artifact_is_rejected() {
            let (_directory, config) = fixture(ExperimentId::E01);

            let path = config.artifact_path();

            let mut bytes = fs::read(path).unwrap();

            bytes[0] ^= 1;

            fs::write(path, bytes).unwrap();

            assert!(matches!(
                Engine::load(config),
                Err(EngineError::Artifact(_)),
            ));
        }

        #[cfg(all(feature = "e01", feature = "e04"))]
        #[test]
        fn equal_feature_dimensions_do_not_allow_model_substitution() {
            let (_directory, config) = fixture(ExperimentId::E01);

            let substituted = EngineConfig::new(
                ExperimentId::E04,
                config.artifact().clone(),
                None,
            )
            .unwrap();

            assert!(matches!(
                Engine::load(substituted),
                Err(EngineError::ExperimentMismatch {
                    expected: ExperimentId::E04,
                    actual: ExperimentId::E01,
                }),
            ));
        }

        #[cfg(feature = "e01")]
        #[test]
        fn missing_model_file_is_an_artifact_error() {
            let (_directory, config) = fixture(ExperimentId::E01);

            fs::remove_file(config.artifact_path()).unwrap();

            assert!(matches!(
                Engine::load(config),
                Err(EngineError::Artifact(_)),
            ));
        }

        #[cfg(feature = "e01")]
        #[test]
        fn complete_source_prediction_succeeds() {
            let (_directory, engine) = lexical_engine();

            let output = engine
                .predict_text(
                    "def square(x): return x * x",
                    "def square(n): return n * n",
                )
                .unwrap();

            assert_eq!(output.experiment(), ExperimentId::E01,);

            assert!(output.logit().is_finite());

            assert!((0.0..=1.0).contains(&output.score_value()));
        }

        #[cfg(feature = "e01")]
        #[test]
        fn engine_matches_direct_canonical_execution() {
            let (_directory, engine) = lexical_engine();

            let first = "def square(x): return x * x";
            let second = "def square(n): return n * n";

            let direct_model = load_verified_model(
                engine.config().artifact_path(),
                engine.artifact_digest(),
                engine.config().artifact_limits(),
            )
            .unwrap();

            let input = represent_experiment(
                ExperimentId::E01,
                first,
                second,
                &RepresentationContext::new(),
            )
            .unwrap();

            let direct = direct_model.forward_input(&input).unwrap();

            let output = engine.predict_text(first, second).unwrap();

            assert_eq!(output.into_model_output(), direct);
        }

        #[cfg(feature = "e01")]
        #[test]
        fn text_and_byte_interfaces_preserve_prediction() {
            let (_directory, engine) = lexical_engine();

            let first = "x = 1";
            let second = "y = 2";

            let text = engine.predict_text(first, second).unwrap();

            let bytes = engine
                .predict_bytes(first.as_bytes(), second.as_bytes())
                .unwrap();

            assert_eq!(text, bytes);
        }

        #[cfg(feature = "e01")]
        #[test]
        fn repeated_execution_preserves_native_bits() {
            let (_directory, engine) = lexical_engine();

            let expected = engine.predict_text("x = 1", "y = 2").unwrap();

            for _ in 0..32 {
                let actual = engine.predict_text("x = 1", "y = 2").unwrap();

                assert_eq!(actual, expected);

                assert_eq!(
                    actual.logit().to_bits(),
                    expected.logit().to_bits(),
                );

                assert_eq!(
                    actual.score_value().to_bits(),
                    expected.score_value().to_bits(),
                );
            }
        }

        #[cfg(feature = "e01")]
        #[test]
        fn lexical_source_reversal_preserves_prediction() {
            let (_directory, engine) = lexical_engine();

            let pair = SourcePair::from_text(
                "def square(x): return x * x",
                "def double(n): return n + n",
            );

            let first = engine.predict(pair).unwrap();

            let reversed = engine.predict(pair.reversed()).unwrap();

            assert!(
                (first.score_value() - reversed.score_value()).abs() <= 1e-8
            );

            assert_eq!(first.class_id(), reversed.class_id());
        }

        #[cfg(feature = "e01")]
        #[test]
        fn initialized_engine_does_not_reload_model_file() {
            let (directory, engine) = lexical_engine();

            fs::remove_file(directory.path.join("model.bin")).unwrap();

            assert!(engine.predict_text("x = 1", "y = 2").is_ok());
        }

        #[cfg(feature = "e01")]
        #[test]
        fn ordinary_and_measured_execution_agree() {
            let (_directory, engine) = lexical_engine();

            let pair = SourcePair::from_text("x = 1", "y = 2");

            let ordinary = engine.predict(pair).unwrap();

            let measured = engine.predict_measured(pair);

            assert!(measured.is_success());

            assert_eq!(measured.output(), Some(&ordinary),);

            assert!(measured.timings().all_stages_reached());

            assert_eq!(measured.failed_stage(), None);
        }

        #[cfg(feature = "e01")]
        #[test]
        fn invalid_utf8_is_not_converted_to_negative_prediction() {
            let (_directory, engine) = lexical_engine();

            let result = engine.predict_bytes(&[0xff], b"x = 1");

            assert!(matches!(
                result,
                Err(EngineError::SourceValidation {
                    side: SourceSide::First,
                    ..
                }),
            ));
        }

        #[cfg(feature = "e01")]
        #[test]
        fn measured_validation_failure_preserves_timings() {
            let (_directory, engine) = lexical_engine();

            let measured = engine.predict_bytes_measured(b"x = 1", &[0xff]);

            assert!(measured.is_failure());

            assert!(matches!(
                measured.error(),
                Some(EngineError::SourceValidation {
                    side: SourceSide::Second,
                    ..
                }),
            ));

            assert_eq!(
                measured.failed_stage(),
                Some(ExecutionStage::Validation),
            );

            assert_eq!(measured.timings().reached_stage_count(), 1,);

            assert!(
                !measured.timings().reached(ExecutionStage::Representation,)
            );

            assert!(!measured.timings().reached(ExecutionStage::Inference,));
        }

        #[cfg(feature = "e01")]
        #[test]
        fn failed_request_does_not_contaminate_next_prediction() {
            let (_directory, engine) = lexical_engine();

            let expected = engine.predict_text("x = 1", "y = 2").unwrap();

            assert!(engine.predict_bytes(&[0xff], b"x").is_err());

            let actual = engine.predict_text("x = 1", "y = 2").unwrap();

            assert_eq!(actual, expected);
        }

        #[cfg(feature = "e01")]
        #[test]
        fn independent_threads_can_share_initialized_engine() {
            let (_directory, engine) = lexical_engine();

            let expected = engine.predict_text("x = 1", "y = 2").unwrap();

            std::thread::scope(|scope| {
                let handles: Vec<_> = (0..4)
                    .map(|_| {
                        scope.spawn(|| {
                            engine.predict_text("x = 1", "y = 2").unwrap()
                        })
                    })
                    .collect();

                for handle in handles {
                    assert_eq!(handle.join().unwrap(), expected,);
                }
            });
        }

        #[cfg(feature = "e01")]
        #[test]
        fn debug_diagnostics_exclude_artifact_paths() {
            let (_directory, engine) = lexical_engine();

            let diagnostic = format!("{engine:?}");

            assert!(!diagnostic.contains("model.bin"));
            assert!(!diagnostic.contains("aivora-engine-"));
        }

        #[cfg(feature = "e04")]
        #[test]
        fn structural_failure_preserves_stage_measurements() {
            let (_directory, config) = fixture(ExperimentId::E04);

            let engine = Engine::load(config).unwrap();

            let measured = engine.predict_text_measured("def broken(", "x = 1");

            assert!(measured.is_failure());

            assert!(matches!(
                measured.error(),
                Some(EngineError::Representation(_)),
            ));

            assert_eq!(
                measured.failed_stage(),
                Some(ExecutionStage::Representation),
            );

            assert!(measured.timings().reached(ExecutionStage::Validation,));

            assert!(
                measured.timings().reached(ExecutionStage::Representation,)
            );

            assert!(!measured.timings().reached(ExecutionStage::Inference,));
        }
    }

    // ============================================================
    // Bounded Vocabulary Reading
    // ============================================================

    #[cfg(feature = "cnn")]
    mod vocabulary_reader {
        use super::*;

        use std::io::Cursor;

        #[test]
        fn empty_vocabulary_buffer_is_read() {
            let reader = Cursor::new(Vec::<u8>::new());

            let bytes = read_bounded_vocabulary(reader, 1024).unwrap();

            assert!(bytes.is_empty());
        }

        #[test]
        fn vocabulary_reader_preserves_original_bytes() {
            let original = b"{\"schema_version\":1}";

            let reader = Cursor::new(original);

            let bytes = read_bounded_vocabulary(reader, 1024).unwrap();

            assert_eq!(bytes, original);
        }

        #[test]
        fn exact_vocabulary_limit_is_accepted() {
            let original = vec![42_u8; 4096];

            let reader = Cursor::new(&original);

            let actual = read_bounded_vocabulary(reader, 4096).unwrap();

            assert_eq!(actual, original);
        }

        #[test]
        fn vocabulary_above_limit_is_rejected() {
            let original = vec![42_u8; 4097];

            let reader = Cursor::new(original);

            assert!(matches!(
                read_bounded_vocabulary(reader, 4096),
                Err(EngineError::VocabularyTooLarge {
                    maximum_bytes: 4096,
                }),
            ));
        }

        #[test]
        fn multi_buffer_vocabulary_is_preserved() {
            let original = vec![42_u8; VOCABULARY_READ_BUFFER_BYTES * 3];

            let reader = Cursor::new(&original);

            let actual =
                read_bounded_vocabulary(reader, original.len()).unwrap();

            assert_eq!(actual, original);
        }

        #[test]
        fn maximum_integer_limit_does_not_overflow() {
            let reader = Cursor::new(b"vocabulary");

            let actual = read_bounded_vocabulary(reader, usize::MAX).unwrap();

            assert_eq!(actual, b"vocabulary");
        }

        #[test]
        fn nonempty_input_with_zero_limit_is_rejected() {
            let reader = Cursor::new(b"x");

            assert!(matches!(
                read_bounded_vocabulary(reader, 0),
                Err(EngineError::VocabularyTooLarge { maximum_bytes: 0 }),
            ));
        }

        struct InterruptedReader {
            interrupted: bool,
            inner: Cursor<Vec<u8>>,
        }

        impl Read for InterruptedReader {
            fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
                if !self.interrupted {
                    self.interrupted = true;

                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }

                self.inner.read(buffer)
            }
        }

        #[test]
        fn interrupted_vocabulary_reads_are_retried() {
            let reader = InterruptedReader {
                interrupted: false,
                inner: Cursor::new(b"vocabulary".to_vec()),
            };

            let actual = read_bounded_vocabulary(reader, 1024).unwrap();

            assert_eq!(actual, b"vocabulary");
        }

        struct FailingReader;

        impl Read for FailingReader {
            fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
                Err(io::Error::from(io::ErrorKind::PermissionDenied))
            }
        }

        #[test]
        fn vocabulary_io_failure_preserves_error_kind() {
            let result = read_bounded_vocabulary(FailingReader, 1024);

            match result {
                Err(EngineError::VocabularyIo(error)) => {
                    assert_eq!(error.kind(), io::ErrorKind::PermissionDenied,);
                }

                other => panic!("unexpected vocabulary read result: {other:?}"),
            }
        }

        struct InvalidCountReader;

        impl Read for InvalidCountReader {
            fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
                Ok(buffer.len() + 1)
            }
        }

        #[test]
        fn invalid_reader_count_is_rejected_without_panicking() {
            let result = read_bounded_vocabulary(InvalidCountReader, 1024);

            match result {
                Err(EngineError::VocabularyIo(error)) => {
                    assert_eq!(error.kind(), io::ErrorKind::InvalidData,);
                }

                other => panic!("unexpected vocabulary read result: {other:?}"),
            }
        }
    }
}
