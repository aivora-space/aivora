//! Pinned, provisional E10 deployment. No runtime model selection.
//!
//! The digest is obtained from the independently provided canonical
//! handover inventory, never from an untrusted file at startup.

use std::path::Path;

use aivora_engine::{Engine, EngineConfig, ExperimentId};
use tauri::AppHandle;
#[cfg(not(debug_assertions))]
use tauri::{Manager, path::BaseDirectory};

use crate::error::{StudioError, StudioResult};

pub(crate) const EXPERIMENT: ExperimentId = ExperimentId::E10;
pub(crate) const MODEL_SHA256: &str =
    "18f03062ec7fcd6237c1d23f23f6a42666e4a4f1cb1587a8cf22915df5350549";
pub(crate) const MODEL_BYTES: u64 = 14_756;
pub(crate) const VOCABULARY_BYTES: u64 = 4_107;
pub(crate) const DEVELOPMENT: bool = true;

/// A verified deployment. The engine owns the immutable model/vocabulary.
pub(crate) struct Deployment {
    pub(crate) engine: Engine,
}

impl Deployment {
    /// Debug builds use source-tree resources; installed builds use
    /// Tauri's platform-specific resource directory, never the cwd.
    pub(crate) fn load(_app: &AppHandle) -> StudioResult<Self> {
        #[cfg(debug_assertions)]
        let directory = Path::new(env!("CARGO_MANIFEST_DIR")).join("resources/models");

        #[cfg(not(debug_assertions))]
        let directory = _app
            .path()
            .resolve("resources/models", BaseDirectory::Resource)
            .map_err(|_| {
                StudioError::new("STUDIO_RESOURCE_PATH", "Model resources are unavailable.")
            })?;

        Self::load_from_directory(&directory)
    }

    /// Check package lengths, then delegate model hash and semantic
    /// vocabulary verification to the canonical engine.
    pub(crate) fn load_from_directory(directory: &Path) -> StudioResult<Self> {
        let model = directory.join("E10.bin");
        let vocabulary = directory.join("vocabulary.json");
        for (path, expected) in [(&model, MODEL_BYTES), (&vocabulary, VOCABULARY_BYTES)] {
            let metadata = std::fs::metadata(path).map_err(|_| {
                StudioError::new("STUDIO_RESOURCE_MISSING", "A model resource is missing.")
            })?;
            if !metadata.is_file() || metadata.len() != expected {
                return Err(StudioError::new(
                    "STUDIO_RESOURCE_SIZE",
                    "A model resource has an unexpected size.",
                ));
            }
        }
        let config = EngineConfig::from_hex(EXPERIMENT, model, MODEL_SHA256, Some(vocabulary))
            .map_err(|_| {
                StudioError::new(
                    "STUDIO_DEPLOYMENT_CONFIG",
                    "The model deployment configuration is invalid.",
                )
            })?;
        let engine = Engine::load(config).map_err(StudioError::initialization)?;
        if engine.experiment() != EXPERIMENT || !engine.has_vocabulary() {
            return Err(StudioError::internal());
        }
        Ok(Self { engine })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_development_artifact_loads() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("resources/models");
        let deployment = Deployment::load_from_directory(&root).unwrap();
        assert_eq!(deployment.engine.experiment(), ExperimentId::E10);
        assert_eq!(deployment.engine.parameter_count(), 3649);
        assert!(deployment.engine.has_vocabulary());
    }
}
