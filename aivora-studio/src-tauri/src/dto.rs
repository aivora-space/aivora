//! Versioned, presentation-independent native IPC data transfer types.
//!
//! Only the engine decides the class. JavaScript formats the result.
//! Native timing values are integer nanoseconds, checked before IPC.

use aivora_engine::{EngineOutput, ExecutionStage, MAX_SOURCE_BYTES, TimingReport, format_sha256};
use serde::Serialize;

use crate::deployment::{DEVELOPMENT, Deployment, MODEL_BYTES, VOCABULARY_BYTES};
use crate::error::{StudioError, StudioResult};

pub(crate) const SCHEMA_VERSION: u32 = 1;
const MAX_SAFE_JS_INTEGER: u64 = (1_u64 << 53) - 1;

#[derive(Clone, Serialize)]
pub(crate) struct EngineInfo {
    pub(crate) schema_version: u32,
    pub(crate) experiment_id: &'static str,
    pub(crate) model_family: &'static str,
    pub(crate) representation: &'static str,
    pub(crate) parameter_count: usize,
    pub(crate) threshold: f64,
    pub(crate) artifact_sha256: String,
    pub(crate) vocabulary_digest: Option<String>,
    pub(crate) artifact_bytes: u64,
    pub(crate) vocabulary_bytes: u64,
    pub(crate) max_source_bytes: usize,
    pub(crate) development: bool,
    pub(crate) artifact_verified: bool,
}

impl EngineInfo {
    pub(crate) fn from_deployment(deployment: &Deployment) -> Self {
        let engine = &deployment.engine;
        Self {
            schema_version: SCHEMA_VERSION,
            experiment_id: engine.experiment().id(),
            model_family: engine.model_family().name(),
            representation: engine.representation().name(),
            parameter_count: engine.parameter_count(),
            threshold: engine.threshold_value(),
            artifact_sha256: format_sha256(engine.artifact_digest()),
            vocabulary_digest: engine.vocabulary().map(|v| format_sha256(v.digest())),
            artifact_bytes: MODEL_BYTES,
            vocabulary_bytes: VOCABULARY_BYTES,
            max_source_bytes: MAX_SOURCE_BYTES,
            development: DEVELOPMENT,
            artifact_verified: true,
        }
    }
}

#[derive(Clone, Serialize)]
pub(crate) struct Prediction {
    pub(crate) score: f64,
    pub(crate) logit: f64,
    pub(crate) threshold: f64,
    pub(crate) class_id: u8,
    pub(crate) signed_margin: f64,
    pub(crate) parity_tolerance: Option<f64>,
}

impl From<EngineOutput> for Prediction {
    fn from(output: EngineOutput) -> Self {
        let (logit, score, threshold, class_id) = output.numerical_components();
        Self {
            score,
            logit,
            threshold,
            class_id,
            signed_margin: output.signed_margin(),
            parity_tolerance: output.parity_tolerance(),
        }
    }
}

#[derive(Clone, Serialize)]
pub(crate) struct Timings {
    pub(crate) validate: u64,
    pub(crate) represent: u64,
    pub(crate) infer: u64,
    pub(crate) total: u64,
}

pub(crate) fn ns_for_ipc(value: u128) -> StudioResult<u64> {
    let value = u64::try_from(value).map_err(|_| StudioError::internal())?;
    if value > MAX_SAFE_JS_INTEGER {
        return Err(StudioError::internal());
    }
    Ok(value)
}

impl TryFrom<&TimingReport> for Timings {
    type Error = StudioError;

    fn try_from(report: &TimingReport) -> StudioResult<Self> {
        let stage = |s| ns_for_ipc(report.elapsed_ns(s).ok_or_else(StudioError::internal)?);
        let timings = Self {
            validate: stage(ExecutionStage::Validation)?,
            represent: stage(ExecutionStage::Representation)?,
            infer: stage(ExecutionStage::Inference)?,
            total: ns_for_ipc(report.total_ns())?,
        };
        if timings.validate + timings.represent + timings.infer > timings.total {
            return Err(StudioError::internal());
        }
        Ok(timings)
    }
}

#[derive(Clone, Serialize)]
pub(crate) struct Analysis {
    pub(crate) schema_version: u32,
    pub(crate) analysis_id: String,
    pub(crate) deployment: EngineInfo,
    pub(crate) prediction: Prediction,
    pub(crate) timings_ns: Timings,
    pub(crate) source_a_bytes: usize,
    pub(crate) source_b_bytes: usize,
}

#[derive(Clone, Serialize)]
pub(crate) struct FeatureValue {
    pub(crate) id: &'static str,
    pub(crate) name: &'static str,
    pub(crate) description: &'static str,
    pub(crate) operation: &'static str,
    pub(crate) orientation: &'static str,
    pub(crate) value: f64,
}

#[derive(Clone, Serialize)]
pub(crate) struct Sequence {
    pub(crate) token_ids: Vec<u8>,
    pub(crate) retained_tokens: usize,
    pub(crate) padding_tokens: usize,
    pub(crate) unknown_tokens: usize,
    pub(crate) valid_window_mask: Vec<bool>,
    pub(crate) valid_windows: usize,
    pub(crate) truncated: bool,
}

#[derive(Clone, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum Representation {
    Handcrafted {
        representation: &'static str,
        features: Vec<FeatureValue>,
        payload_bytes: usize,
    },
    SequencePair {
        vocabulary_digest: String,
        sequence_length: usize,
        kernel_width: usize,
        first: Sequence,
        second: Sequence,
        payload_bytes: usize,
    },
}

#[derive(Clone, Serialize)]
pub(crate) struct DiagnosticReport {
    pub(crate) schema_version: u32,
    pub(crate) analysis_id: String,
    pub(crate) reconstruction: &'static str,
    pub(crate) diagnostic_ns: u64,
    pub(crate) representation: Representation,
}

#[derive(Serialize)]
pub(crate) struct ExportReport {
    pub(crate) schema_version: u32,
    pub(crate) analysis: Analysis,
    pub(crate) diagnostics: Option<DiagnosticReport>,
}

#[derive(Serialize)]
pub(crate) struct ImportedSource {
    pub(crate) name: String,
    pub(crate) text: String,
    pub(crate) bytes: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn timing_integer_precision_is_enforced() {
        assert_eq!(ns_for_ipc(0).unwrap(), 0);
        assert!(ns_for_ipc(u128::from(MAX_SAFE_JS_INTEGER)).is_ok());
        assert!(ns_for_ipc(u128::from(MAX_SAFE_JS_INTEGER) + 1).is_err());
        assert!(ns_for_ipc(u128::MAX).is_err());
    }
}
