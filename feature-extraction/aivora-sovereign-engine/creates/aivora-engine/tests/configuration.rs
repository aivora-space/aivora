//! External acceptance tests for public engine configuration.

use std::path::PathBuf;

use aivora_engine::{
    ArtifactIdentity, EngineConfig, EngineError, EngineErrorCategory,
    ExperimentId, MAX_SOURCE_BYTES, SourcePair, SourceSide, format_sha256,
    parse_sha256,
};

// ================================================================
// Artifact Identity
// ================================================================

#[test]
fn trusted_digest_round_trip_preserves_every_byte() {
    let digest = std::array::from_fn(|index| index as u8);

    let encoded = format_sha256(&digest);

    assert_eq!(encoded.len(), 64);
    assert_eq!(parse_sha256(&encoded).unwrap(), digest);
}

#[test]
fn malformed_digests_are_rejected() {
    let invalid = [
        String::new(),
        "ab".repeat(31),
        "ab".repeat(33),
        "zz".repeat(32),
        format!("0x{}", "ab".repeat(32)),
        format!(" {}", "ab".repeat(32)),
    ];

    for value in invalid {
        assert!(
            parse_sha256(&value).is_err(),
            "accepted invalid digest of length {}",
            value.len(),
        );
    }
}

#[test]
fn artifact_identity_does_not_require_existing_file() {
    let path = PathBuf::from("not-yet-distributed.bin");

    let identity = ArtifactIdentity::new(path, [0xAB; 32]);

    assert!(identity.is_ok());
}

#[test]
fn empty_artifact_path_is_rejected() {
    let identity = ArtifactIdentity::new(PathBuf::new(), [0xAB; 32]);

    assert!(identity.is_err());
}

// ================================================================
// Experimental Availability
// ================================================================

#[test]
fn configuration_acceptance_matches_compiled_experiments() {
    let lexical = cfg!(feature = "lexical");
    let structural = cfg!(feature = "structural");
    let hybrid = cfg!(feature = "hybrid");
    let sequence = cfg!(feature = "sequence");

    let logistic = cfg!(feature = "logistic");
    let boosting = cfg!(feature = "boosting");
    let mlp = cfg!(feature = "mlp");
    let cnn = cfg!(feature = "cnn");

    let cases = [
        (ExperimentId::E01, lexical && logistic),
        (ExperimentId::E02, lexical && boosting),
        (ExperimentId::E03, lexical && mlp),
        (ExperimentId::E04, structural && logistic),
        (ExperimentId::E05, structural && boosting),
        (ExperimentId::E06, structural && mlp),
        (ExperimentId::E07, hybrid && logistic),
        (ExperimentId::E08, hybrid && boosting),
        (ExperimentId::E09, hybrid && mlp),
        (ExperimentId::E10, sequence && cnn),
    ];

    for (experiment, enabled) in cases {
        let identity =
            ArtifactIdentity::new(PathBuf::from("fixture.bin"), [0xAB; 32])
                .unwrap();

        let vocabulary = if experiment == ExperimentId::E10 {
            Some(PathBuf::from("vocabulary.json"))
        } else {
            None
        };

        let config = EngineConfig::new(experiment, identity, vocabulary);

        assert_eq!(
            config.is_ok(),
            enabled,
            "configuration availability mismatch: {experiment:?}",
        );

        if let Ok(config) = config {
            assert_eq!(config.experiment(), experiment);
            assert_eq!(config.artifact_digest(), &[0xAB; 32]);
            assert!(config.validate().is_ok());
        }
    }
}

#[cfg(feature = "e01")]
#[test]
fn numerical_model_rejects_unnecessary_vocabulary() {
    let identity =
        ArtifactIdentity::new(PathBuf::from("fixture.bin"), [0xAB; 32])
            .unwrap();

    let result = EngineConfig::new(
        ExperimentId::E01,
        identity,
        Some(PathBuf::from("vocabulary.json")),
    );

    assert!(result.is_err());
}

#[cfg(feature = "e10")]
#[test]
fn cnn_requires_vocabulary_configuration() {
    let identity =
        ArtifactIdentity::new(PathBuf::from("fixture.bin"), [0xAB; 32])
            .unwrap();

    let result = EngineConfig::new(ExperimentId::E10, identity, None);

    assert!(result.is_err());
}

// ================================================================
// Public Input Boundary
// ================================================================

#[test]
fn source_pair_preserves_original_memory() {
    let first = String::from("x = 1");
    let second = String::from("y = 2");

    let pair = SourcePair::from_text(&first, &second);
    let validated = pair.validate().unwrap();

    assert_eq!(validated.first().as_ptr(), first.as_ptr());

    assert_eq!(validated.second().as_ptr(), second.as_ptr(),);
}

#[test]
fn invalid_utf8_preserves_error_category_and_source_side() {
    let pair = SourcePair::new(b"x = 1", &[0xFF]);

    let error = pair.validate().unwrap_err();

    assert_eq!(error.category(), EngineErrorCategory::Input);

    assert_eq!(error.source_side(), Some(SourceSide::Second));

    assert!(matches!(error, EngineError::SourceValidation { .. },));
}

#[test]
fn canonical_size_boundary_is_inclusive() {
    let source = vec![b'x'; MAX_SOURCE_BYTES];

    assert!(SourcePair::new(&source, &source).validate().is_ok(),);
}

#[test]
fn oversized_input_is_rejected_without_truncation() {
    let source = vec![b'x'; MAX_SOURCE_BYTES + 1];

    let error = SourcePair::new(&source, b"x").validate().unwrap_err();

    assert_eq!(error.source_side(), Some(SourceSide::First));
}

#[test]
fn public_input_debug_output_redacts_source_contents() {
    let pair = SourcePair::from_text(
        "private_code_fragment_a",
        "private_code_fragment_b",
    );

    assert!(!format!("{pair:?}").contains("private_code_fragment"),);

    let validated = pair.validate().unwrap();

    assert!(!format!("{validated:?}").contains("private_code_fragment"),);
}
