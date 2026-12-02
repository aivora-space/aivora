//! External source-to-prediction integration tests.
//!
//! Every enabled experiment is exercised through verified artifact
//! initialization and complete native predictive execution.
//!
//! Synthetic fixtures establish engineering correctness without
//! accessing scientific validation or test datasets.

#![cfg(any(
    feature = "e01",
    feature = "e02",
    feature = "e03",
    feature = "e04",
    feature = "e05",
    feature = "e06",
    feature = "e07",
    feature = "e08",
    feature = "e09",
    feature = "e10",
))]

mod common;

use std::fs;

use aivora_engine::{
    ArtifactIdentity, Engine, EngineConfig, EngineError, ExperimentId,
    MAX_SOURCE_BYTES, SourcePair, SourceSide,
};

use common::{Fixture, SOURCE_A, SOURCE_B, experiments};

// ================================================================
// Complete Execution
// ================================================================

#[test]
fn every_enabled_experiment_executes_from_source() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let output = fixture.engine.predict_text(SOURCE_A, SOURCE_B).unwrap();

        assert_eq!(output.experiment(), experiment);

        assert_eq!(output.representation(), experiment.representation(),);

        assert_eq!(output.threshold_value(), fixture.engine.threshold_value(),);

        assert!(output.logit().is_finite(), "{experiment:?}",);

        assert!(
            (0.0..=1.0).contains(&output.score_value()),
            "{experiment:?}",
        );

        assert!(output.class_id() <= 1);

        assert_eq!(
            output.class_id(),
            u8::from(output.score_value() >= output.threshold_value()),
            "{experiment:?}",
        );
    }
}

#[test]
fn every_experiment_matches_direct_canonical_execution() {
    let sources = [
        (SOURCE_A, SOURCE_B),
        ("x = 1\n", "y = 2\n"),
        (
            "for x in range(10):\n    print(x)\n",
            "def constant():\n    return 42\n",
        ),
        (
            "def total(values):\n    return sum(values)\n",
            "def identity(x):\n    return x\n",
        ),
    ];

    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        for (first, second) in sources {
            let native = fixture.reference(first, second);

            let output = fixture.engine.predict_text(first, second).unwrap();

            assert_eq!(output.into_model_output(), native, "{experiment:?}",);

            assert_eq!(
                output.logit().to_bits(),
                native.logit().to_bits(),
                "{experiment:?}: logit mismatch",
            );

            assert_eq!(
                output.score_value().to_bits(),
                native.score_value().to_bits(),
                "{experiment:?}: score mismatch",
            );
        }
    }
}

#[test]
fn every_experiment_supports_text_and_byte_inputs() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let text = fixture.engine.predict_text(SOURCE_A, SOURCE_B).unwrap();

        let bytes = fixture
            .engine
            .predict_bytes(SOURCE_A.as_bytes(), SOURCE_B.as_bytes())
            .unwrap();

        let borrowed = fixture
            .engine
            .predict(SourcePair::from_text(SOURCE_A, SOURCE_B))
            .unwrap();

        assert_eq!(text, bytes, "{experiment:?}");
        assert_eq!(text, borrowed, "{experiment:?}");
    }
}

#[test]
fn repeated_execution_is_deterministic() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let expected = fixture.engine.predict_text(SOURCE_A, SOURCE_B).unwrap();

        for _ in 0..16 {
            let actual =
                fixture.engine.predict_text(SOURCE_A, SOURCE_B).unwrap();

            assert_eq!(actual, expected, "{experiment:?}");

            assert_eq!(actual.logit().to_bits(), expected.logit().to_bits(),);

            assert_eq!(
                actual.score_value().to_bits(),
                expected.score_value().to_bits(),
            );
        }
    }
}

// ================================================================
// Verified Artifact Initialization
// ================================================================

#[test]
fn every_experiment_rejects_an_incorrect_artifact_digest() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let original = fixture.engine.config();

        let mut digest = *original.artifact_digest();
        digest[0] ^= 1;

        let identity =
            ArtifactIdentity::new(original.artifact_path(), digest).unwrap();

        let config = EngineConfig::new(
            experiment,
            identity,
            original.vocabulary_path().map(std::path::Path::to_path_buf),
        )
        .unwrap();

        assert!(
            matches!(Engine::load(config), Err(EngineError::Artifact(_)),),
            "{experiment:?}",
        );
    }
}

#[test]
fn every_experiment_rejects_corrupted_artifact_contents() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let config = fixture.engine.config().clone();

        let path = config.artifact_path();

        let mut bytes = fs::read(path).unwrap();

        bytes[0] ^= 1;

        fs::write(path, bytes).unwrap();

        assert!(
            matches!(Engine::load(config), Err(EngineError::Artifact(_)),),
            "{experiment:?}",
        );
    }
}

#[test]
fn initialized_engine_reuses_loaded_artifact_storage() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let expected = fixture.engine.predict_text(SOURCE_A, SOURCE_B).unwrap();

        let config = fixture.engine.config();

        fs::remove_file(config.artifact_path()).unwrap();

        if let Some(path) = config.vocabulary_path() {
            fs::remove_file(path).unwrap();
        }

        let actual = fixture.engine.predict_text(SOURCE_A, SOURCE_B).unwrap();

        assert_eq!(actual, expected, "{experiment:?}");
    }
}

// ================================================================
// Source Validation and Failure Isolation
// ================================================================

#[test]
fn every_experiment_rejects_invalid_utf8() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        for side in [SourceSide::First, SourceSide::Second] {
            let result = match side {
                SourceSide::First => {
                    fixture.engine.predict_bytes(&[0xFF], SOURCE_B.as_bytes())
                }

                SourceSide::Second => {
                    fixture.engine.predict_bytes(SOURCE_A.as_bytes(), &[0xFF])
                }
            };

            let error = result.unwrap_err();

            assert_eq!(error.source_side(), Some(side), "{experiment:?}",);
        }
    }
}

#[test]
fn every_experiment_rejects_oversized_source() {
    let oversized = vec![b'x'; MAX_SOURCE_BYTES + 1];

    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let error = fixture
            .engine
            .predict_bytes(&oversized, SOURCE_B.as_bytes())
            .unwrap_err();

        assert!(matches!(
            error,
            EngineError::SourceValidation {
                side: SourceSide::First,
                ..
            },
        ));
    }
}

#[test]
fn failed_prediction_does_not_modify_engine_state() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let expected = fixture.engine.predict_text(SOURCE_A, SOURCE_B).unwrap();

        assert!(fixture.engine.predict_bytes(&[0xFF], b"x").is_err(),);

        let actual = fixture.engine.predict_text(SOURCE_A, SOURCE_B).unwrap();

        assert_eq!(actual, expected, "{experiment:?}");
    }
}

// ================================================================
// Concurrent Ownership
// ================================================================

#[test]
fn every_experiment_supports_shared_engine_ownership() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let expected = fixture.engine.predict_text(SOURCE_A, SOURCE_B).unwrap();

        std::thread::scope(|scope| {
            let handles: Vec<_> = (0..4)
                .map(|_| {
                    scope.spawn(|| {
                        fixture.engine.predict_text(SOURCE_A, SOURCE_B).unwrap()
                    })
                })
                .collect();

            for handle in handles {
                assert_eq!(handle.join().unwrap(), expected, "{experiment:?}",);
            }
        });
    }
}

// ================================================================
// CNN Vocabulary Compatibility
// ================================================================

#[test]
fn vocabulary_ownership_matches_experimental_requirements() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let required = experiment == ExperimentId::E10;

        assert_eq!(fixture.engine.requires_vocabulary(), required,);

        assert_eq!(fixture.engine.has_vocabulary(), required,);
    }
}

#[cfg(feature = "e10")]
#[test]
fn cnn_rejects_a_missing_vocabulary_file() {
    let fixture = Fixture::new(ExperimentId::E10);

    let config = fixture.engine.config().clone();

    fs::remove_file(config.vocabulary_path().unwrap()).unwrap();

    assert!(matches!(
        Engine::load(config),
        Err(EngineError::VocabularyIo(_)),
    ));
}

#[cfg(feature = "e10")]
#[test]
fn cnn_rejects_malformed_vocabulary_contents() {
    let fixture = Fixture::new(ExperimentId::E10);

    let config = fixture.engine.config().clone();

    fs::write(
        config.vocabulary_path().unwrap(),
        b"invalid vocabulary document",
    )
    .unwrap();

    assert!(matches!(
        Engine::load(config),
        Err(EngineError::Vocabulary(_)),
    ));
}

#[cfg(feature = "e10")]
#[test]
fn cnn_rejects_oversized_vocabulary_document() {
    let fixture = Fixture::new(ExperimentId::E10);

    let config = fixture.engine.config().clone();

    let oversized = vec![b'x'; config.max_vocabulary_bytes() + 1];

    fs::write(config.vocabulary_path().unwrap(), oversized).unwrap();

    assert!(matches!(
        Engine::load(config),
        Err(EngineError::VocabularyTooLarge { .. }),
    ));
}
