//! Shared deterministic fixtures for external engine tests.
//!
//! Fixtures are generated independently of trained deployment
//! artifacts and experimental datasets.
//!
//! Each model is serialized through the canonical artifact
//! implementation and initialized through the public engine API.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use aivora_engine::{
    ArtifactIdentity, ArtifactLimits, Engine, EngineConfig, ExperimentId,
};

use aivora_inference::{InferenceModel, serialize_model};

use aivora_representation::representation::{
    RepresentationContext, represent_experiment,
};

#[cfg(feature = "e10")]
use aivora_engine::format_sha256;

#[cfg(feature = "e10")]
use aivora_representation::vocabulary::Vocabulary;

// ================================================================
// Representative Source Fixtures
// ================================================================

pub const SOURCE_A: &str = "def square(x):\n    return x * x\n";

pub const SOURCE_B: &str = "def square(n):\n    return n * n\n";

// ================================================================
// Temporary Artifact Storage
// ================================================================

static NEXT_DIRECTORY: AtomicU64 = AtomicU64::new(0);

struct TemporaryDirectory {
    path: PathBuf,
}

impl TemporaryDirectory {
    fn new() -> Self {
        loop {
            let sequence = NEXT_DIRECTORY.fetch_add(1, Ordering::Relaxed);

            let path = std::env::temp_dir().join(format!(
                "aivora-external-{}-{sequence}",
                std::process::id(),
            ));

            match fs::create_dir(&path) {
                Ok(()) => return Self { path },

                Err(error)
                    if error.kind() == std::io::ErrorKind::AlreadyExists =>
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

impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

// ================================================================
// Enabled Experimental Configurations
// ================================================================

pub fn experiments() -> impl Iterator<Item = ExperimentId> {
    aivora_inference::enabled_experiments()
}

// ================================================================
// Verified Engine Fixture
// ================================================================

pub struct Fixture {
    pub engine: Engine,
    model: InferenceModel,

    // Keep the artifact directory alive until the fixture is dropped.
    _directory: TemporaryDirectory,

    #[cfg(feature = "e10")]
    vocabulary: Option<Vocabulary>,
}

impl Fixture {
    pub fn new(experiment: ExperimentId) -> Self {
        let directory = TemporaryDirectory::new();

        #[cfg(feature = "e10")]
        let vocabulary = if experiment == ExperimentId::E10 {
            Some(Vocabulary::empty())
        } else {
            None
        };

        let model = build_model(
            experiment,
            #[cfg(feature = "e10")]
            vocabulary.as_ref(),
        );

        let artifact =
            serialize_model(&model, ArtifactLimits::RESEARCH).unwrap();

        let artifact_path = directory.path.join("model.bin");

        artifact.save_new(&artifact_path).unwrap();

        let identity =
            ArtifactIdentity::new(artifact_path, artifact.file_digest())
                .unwrap();

        #[cfg(feature = "e10")]
        let vocabulary_path = vocabulary.as_ref().map(|value| {
            let path = directory.path.join("vocabulary.json");

            // The canonical empty vocabulary contains only
            // reserved PAD and UNK identities.
            let digest = format_sha256(value.digest());

            let document = format!(
                concat!(
                    "{{",
                    "\"schema_version\":1,",
                    "\"lexical_spec\":\"",
                    "aivora-lexical-2026-11-29\",",
                    "\"vocabulary_size\":128,",
                    "\"pad_id\":0,",
                    "\"unk_id\":1,",
                    "\"entries\":[],",
                    "\"sha256\":\"{}\"",
                    "}}"
                ),
                digest,
            );

            // Verify the fixture's wire representation before
            // attempting to initialize the engine.
            let restored =
                Vocabulary::from_json_bytes(document.as_bytes()).unwrap();

            assert_eq!(restored.digest(), value.digest());

            fs::write(&path, document).unwrap();

            path
        });

        #[cfg(not(feature = "e10"))]
        let vocabulary_path: Option<PathBuf> = None;

        let config =
            EngineConfig::new(experiment, identity, vocabulary_path).unwrap();

        let engine = Engine::load(config).unwrap();

        Self {
            engine,
            model,
            _directory: directory,

            #[cfg(feature = "e10")]
            vocabulary,
        }
    }

    /// Executes the lower-level canonical pipeline independently
    /// of the public engine orchestration.
    pub fn reference(
        &self,
        first: &str,
        second: &str,
    ) -> aivora_inference::ModelOutput {
        let context = RepresentationContext::new();

        #[cfg(feature = "e10")]
        let context = match self.vocabulary.as_ref() {
            Some(vocabulary) => {
                RepresentationContext::with_vocabulary(vocabulary)
            }

            None => context,
        };

        let input = represent_experiment(
            self.model.experiment(),
            first,
            second,
            &context,
        )
        .unwrap();

        self.model.forward_input(&input).unwrap()
    }
}

// ================================================================
// Canonical Model Fixtures
// ================================================================

fn build_model(
    experiment: ExperimentId,

    #[cfg(feature = "cnn")] vocabulary: Option<&Vocabulary>,
) -> InferenceModel {
    match experiment {
        #[cfg(all(feature = "lexical", feature = "logistic"))]
        ExperimentId::E01 => logistic::<11>(experiment),

        #[cfg(all(feature = "lexical", feature = "boosting"))]
        ExperimentId::E02 => boosting::<11>(experiment),

        #[cfg(all(feature = "lexical", feature = "mlp"))]
        ExperimentId::E03 => mlp::<11>(experiment),

        #[cfg(all(feature = "structural", feature = "logistic"))]
        ExperimentId::E04 => logistic::<11>(experiment),

        #[cfg(all(feature = "structural", feature = "boosting"))]
        ExperimentId::E05 => boosting::<11>(experiment),

        #[cfg(all(feature = "structural", feature = "mlp"))]
        ExperimentId::E06 => mlp::<11>(experiment),

        #[cfg(all(feature = "hybrid", feature = "logistic"))]
        ExperimentId::E07 => logistic::<22>(experiment),

        #[cfg(all(feature = "hybrid", feature = "boosting"))]
        ExperimentId::E08 => boosting::<22>(experiment),

        #[cfg(all(feature = "hybrid", feature = "mlp"))]
        ExperimentId::E09 => mlp::<22>(experiment),

        #[cfg(all(feature = "sequence", feature = "cnn"))]
        ExperimentId::E10 => {
            cnn(vocabulary.expect("CNN fixture requires vocabulary"))
        }

        #[cfg(not(all(
            feature = "lexical",
            feature = "structural",
            feature = "hybrid",
            feature = "sequence",
            feature = "logistic",
            feature = "boosting",
            feature = "mlp",
            feature = "cnn",
        )))]
        _ => panic!("fixture unavailable for {experiment:?}"),
    }
}

// ================================================================
// Logistic Regression Fixture
// ================================================================

#[cfg(any(feature = "e01", feature = "e04", feature = "e07",))]
fn logistic<const N: usize>(experiment: ExperimentId) -> InferenceModel
where
    InferenceModel: From<aivora_inference::LogisticRegression<N>>,
{
    use aivora_inference::LogisticRegression;

    let weights = std::array::from_fn(|index| 0.125 + index as f64 * 0.03125);

    let model =
        LogisticRegression::<N>::try_new(experiment, weights, -0.75, 0.5)
            .unwrap();

    model.into()
}

// ================================================================
// Gradient Boosting Fixture
// ================================================================

#[cfg(any(feature = "e02", feature = "e05", feature = "e08",))]
fn boosting<const N: usize>(experiment: ExperimentId) -> InferenceModel
where
    InferenceModel: From<aivora_inference::GradientBoosting<N>>,
{
    use aivora_inference::{BoostingLimits, GradientBoosting, TreeNode};

    let trees = vec![
        vec![
            TreeNode::Split {
                feature: 0,
                threshold: 0.5,
                left: 1,
                right: 2,
            },
            TreeNode::Leaf { value: -0.5 },
            TreeNode::Leaf { value: 0.75 },
        ],
        vec![
            TreeNode::Split {
                feature: N - 1,
                threshold: 0.75,
                left: 1,
                right: 2,
            },
            TreeNode::Leaf { value: -0.25 },
            TreeNode::Leaf { value: 0.5 },
        ],
    ];

    let model = GradientBoosting::<N>::try_new(
        experiment,
        trees,
        0.125,
        0.1,
        0.5,
        BoostingLimits::RESEARCH,
    )
    .unwrap();

    model.into()
}

// ================================================================
// Multilayer Perceptron Fixture
// ================================================================

#[cfg(any(feature = "e03", feature = "e06", feature = "e09",))]
fn mlp<const N: usize>(experiment: ExperimentId) -> InferenceModel
where
    InferenceModel: From<aivora_inference::MultilayerPerceptron<N>>,
{
    use aivora_inference::{MlpParameterArrays, MultilayerPerceptron};

    let mut arrays = MlpParameterArrays::<N>::zeros();

    for index in 0..N {
        arrays.first_weights[0][index] = 0.125 + index as f32 * 0.015625;
    }

    arrays.first_biases[0] = 0.125;

    arrays.second_weights[0][0] = 0.75;
    arrays.second_biases[0] = 0.25;

    arrays.output_weights[0][0] = 0.5;
    arrays.output_biases[0] = -0.375;

    let model =
        MultilayerPerceptron::<N>::try_new(experiment, arrays, 0.5).unwrap();

    model.into()
}

// ================================================================
// Siamese CNN Fixture
// ================================================================

#[cfg(feature = "e10")]
fn cnn(vocabulary: &Vocabulary) -> InferenceModel {
    use aivora_inference::{CnnParameterArrays, SiameseCnn};

    let mut arrays = CnnParameterArrays::zeros();

    // Preserve the required zero-valued PAD embedding.
    //
    // Provide a nonzero embedding for UNK tokens.
    arrays.embedding[1][0] = 0.5;

    arrays.convolution_weights[0][0] = [0.25, 0.5, 0.25];

    arrays.convolution_biases[0] = 0.125;

    arrays.head_weights[0] = 0.75;
    arrays.head_bias = -0.25;

    let model = SiameseCnn::try_new(arrays, *vocabulary.digest(), 0.5).unwrap();

    model.into()
}
