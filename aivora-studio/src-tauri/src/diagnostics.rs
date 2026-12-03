//! On-demand canonical representation reconstruction.
//!
//! Reuses the exact input snapshot and verified vocabulary. This is
//! not a capture of the inference buffer or a feature-attribution
//! algorithm. Diagnostic cost is outside prediction instrumentation.

use std::time::Instant;

use aivora_engine::{Engine, SourcePair, format_sha256};
use aivora_representation::{
    CNN_FIRST_SEAM_WINDOW, CNN_KERNEL_WIDTH, CNN_LAST_SEAM_WINDOW, CNN_WINDOW_COUNT,
    EncodedSequence, PAD_TOKEN_ID, RepresentationContext, SEQUENCE_LENGTH, UNK_TOKEN_ID,
    represent_experiment,
};

use crate::dto::{
    DiagnosticReport, FeatureValue, Representation, SCHEMA_VERSION, Sequence, ns_for_ipc,
};
use crate::error::{StudioError, StudioResult};

pub(crate) fn inspect(
    engine: &Engine,
    analysis_id: &str,
    first: &str,
    second: &str,
) -> StudioResult<DiagnosticReport> {
    let start = Instant::now();
    let validated = SourcePair::from_text(first, second)
        .validate()
        .map_err(StudioError::engine)?;
    let context = match engine.vocabulary() {
        Some(vocabulary) => RepresentationContext::with_vocabulary(vocabulary),
        None => RepresentationContext::new(),
    };
    let input = represent_experiment(
        engine.experiment(),
        validated.first(),
        validated.second(),
        &context,
    )
    .map_err(|error| StudioError {
        code: "STUDIO_DIAGNOSTIC_FAILURE",
        message: "The native representation could not be reconstructed.",
        upstream_code: Some(error.code()),
    })?;
    let payload_bytes = input.payload_bytes();
    let representation = if let Some(pair) = input.as_sequence_pair() {
        Representation::SequencePair {
            vocabulary_digest: format_sha256(pair.vocabulary_digest()),
            sequence_length: SEQUENCE_LENGTH,
            kernel_width: CNN_KERNEL_WIDTH,
            first: sequence(pair.first())?,
            second: sequence(pair.second())?,
            payload_bytes,
        }
    } else if input.is_handcrafted() {
        Representation::Handcrafted {
            representation: input.name(),
            features: input
                .feature_entries()
                .map(|(feature, value)| FeatureValue {
                    id: feature.id(),
                    name: feature.name(),
                    description: feature.description(),
                    operation: feature.operation().name(),
                    orientation: feature.operation().orientation().name(),
                    value,
                })
                .collect(),
            payload_bytes,
        }
    } else {
        return Err(StudioError::internal());
    };
    Ok(DiagnosticReport {
        schema_version: SCHEMA_VERSION,
        analysis_id: analysis_id.to_owned(),
        reconstruction: "canonical_reconstruction",
        diagnostic_ns: ns_for_ipc(start.elapsed().as_nanos())?,
        representation,
    })
}

/// Read retained token IDs and the actual valid-window iterator.
/// Padding is right-filled by the canonical encoding contract.
/// A full sequence with invalid seam windows denotes truncation.
fn sequence(input: &EncodedSequence) -> StudioResult<Sequence> {
    let retained = input.retained_ids();
    if retained.len() > SEQUENCE_LENGTH || retained.contains(&PAD_TOKEN_ID) {
        return Err(StudioError::internal());
    }
    let mut token_ids = retained.to_vec();
    token_ids.resize(SEQUENCE_LENGTH, PAD_TOKEN_ID);
    let mut mask = vec![false; CNN_WINDOW_COUNT];
    for (index, _) in input.valid_windows() {
        let entry = mask.get_mut(index).ok_or_else(StudioError::internal)?;
        *entry = true;
    }
    let valid_windows = mask.iter().filter(|&&valid| valid).count();
    if valid_windows != input.valid_window_count() {
        return Err(StudioError::internal());
    }
    let truncated = retained.len() == SEQUENCE_LENGTH
        && !mask[CNN_FIRST_SEAM_WINDOW]
        && !mask[CNN_LAST_SEAM_WINDOW];
    Ok(Sequence {
        token_ids,
        retained_tokens: retained.len(),
        padding_tokens: SEQUENCE_LENGTH - retained.len(),
        unknown_tokens: retained.iter().filter(|&&id| id == UNK_TOKEN_ID).count(),
        valid_window_mask: mask,
        valid_windows,
        truncated,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deployment::Deployment;
    use std::path::Path;

    #[test]
    fn real_e10_representation_is_repeatable() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("resources/models");
        let engine = Deployment::load_from_directory(&dir).unwrap().engine;
        let first = inspect(&engine, "1", "x = 1", "y = 2").unwrap();
        let second = inspect(&engine, "1", "x = 1", "y = 2").unwrap();
        assert_eq!(
            serde_json::to_value(&first.representation).unwrap(),
            serde_json::to_value(&second.representation).unwrap()
        );
        let Representation::SequencePair { first, second, .. } = first.representation else {
            panic!("Expected sequence input")
        };
        assert_eq!(first.token_ids.len(), SEQUENCE_LENGTH);
        assert_eq!(second.valid_window_mask.len(), CNN_WINDOW_COUNT);
        assert_eq!(
            first.retained_tokens + first.padding_tokens,
            SEQUENCE_LENGTH
        );
    }

    #[test]
    fn long_source_preserves_truncation_seam() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("resources/models");
        let engine = Deployment::load_from_directory(&dir).unwrap().engine;
        let source = "x = 1\n".repeat(700);
        let result = inspect(&engine, "2", &source, "y = 2").unwrap();
        let Representation::SequencePair { first, .. } = result.representation else {
            panic!("Expected sequence input")
        };
        assert!(first.truncated);
        assert!(!first.valid_window_mask[CNN_FIRST_SEAM_WINDOW]);
        assert!(!first.valid_window_mask[CNN_LAST_SEAM_WINDOW]);
        assert_eq!(first.retained_tokens, SEQUENCE_LENGTH);
    }
}
