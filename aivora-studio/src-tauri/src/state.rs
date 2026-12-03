//! Single-engine, single-snapshot desktop state.
//!
//! The engine is loaded once. Source text is held only in memory for
//! the latest successful comparison and dropped on reset/replacement.
//! A nonblocking lock rejects overlapping analysis/diagnostic requests.

use std::sync::{Mutex, MutexGuard, TryLockError};

use aivora_engine::MAX_SOURCE_BYTES;

use crate::deployment::Deployment;
use crate::diagnostics;
use crate::dto::{Analysis, DiagnosticReport, EngineInfo, ExportReport, SCHEMA_VERSION, Timings};
use crate::error::{StudioError, StudioResult};

struct Snapshot {
    first: String,
    second: String,
    analysis: Analysis,
    diagnostics: Option<DiagnosticReport>,
}

#[derive(Default)]
struct Session {
    counter: u64,
    latest: Option<Snapshot>,
}

pub(crate) struct StudioState {
    deployment: StudioResult<Deployment>,
    session: Mutex<Session>,
}

impl StudioState {
    pub(crate) fn new(deployment: StudioResult<Deployment>) -> Self {
        Self {
            deployment,
            session: Mutex::new(Session::default()),
        }
    }

    fn deployment(&self) -> StudioResult<&Deployment> {
        self.deployment.as_ref().map_err(Clone::clone)
    }

    fn lock(&self) -> StudioResult<MutexGuard<'_, Session>> {
        self.session.try_lock().map_err(|error| match error {
            TryLockError::WouldBlock => StudioError::busy(),
            TryLockError::Poisoned(_) => StudioError::internal(),
        })
    }

    pub(crate) fn info(&self) -> StudioResult<EngineInfo> {
        Ok(EngineInfo::from_deployment(self.deployment()?))
    }

    pub(crate) fn analyze(&self, first: String, second: String) -> StudioResult<Analysis> {
        let mut session = self.lock()?;
        // A failed new analysis must never leave an older result active.
        session.latest = None;
        validate_source(&first, "A")?;
        validate_source(&second, "B")?;
        let deployment = self.deployment()?;
        let (result, timings) = deployment
            .engine
            .predict_text_measured(&first, &second)
            .into_parts();
        let output = result.map_err(StudioError::engine)?;
        let timings_ns = Timings::try_from(&timings)?;
        session.counter = session
            .counter
            .checked_add(1)
            .ok_or_else(StudioError::internal)?;
        let analysis = Analysis {
            schema_version: SCHEMA_VERSION,
            analysis_id: session.counter.to_string(),
            deployment: EngineInfo::from_deployment(deployment),
            prediction: output.into(),
            timings_ns,
            source_a_bytes: first.len(),
            source_b_bytes: second.len(),
        };
        session.latest = Some(Snapshot {
            first,
            second,
            analysis: analysis.clone(),
            diagnostics: None,
        });
        Ok(analysis)
    }

    fn snapshot<'a>(session: &'a mut Session, id: &str) -> StudioResult<&'a mut Snapshot> {
        session
            .latest
            .as_mut()
            .filter(|snapshot| snapshot.analysis.analysis_id == id)
            .ok_or_else(StudioError::stale)
    }

    pub(crate) fn inspect(&self, id: &str) -> StudioResult<DiagnosticReport> {
        let mut session = self.lock()?;
        let snapshot = Self::snapshot(&mut session, id)?;
        self.ensure_diagnostics(snapshot)?;
        snapshot
            .diagnostics
            .clone()
            .ok_or_else(StudioError::internal)
    }

    fn ensure_diagnostics(&self, snapshot: &mut Snapshot) -> StudioResult<()> {
        if snapshot.diagnostics.is_none() {
            snapshot.diagnostics = Some(diagnostics::inspect(
                &self.deployment()?.engine,
                &snapshot.analysis.analysis_id,
                &snapshot.first,
                &snapshot.second,
            )?);
        }
        Ok(())
    }

    pub(crate) fn report(
        &self,
        id: &str,
        include_representation: bool,
    ) -> StudioResult<ExportReport> {
        let mut session = self.lock()?;
        let snapshot = Self::snapshot(&mut session, id)?;
        if include_representation {
            self.ensure_diagnostics(snapshot)?;
        }
        Ok(ExportReport {
            schema_version: SCHEMA_VERSION,
            analysis: snapshot.analysis.clone(),
            diagnostics: if include_representation {
                snapshot.diagnostics.clone()
            } else {
                None
            },
        })
    }

    /// Clear only the requested snapshot. A late UI request cannot
    /// accidentally erase a newer result.
    pub(crate) fn clear(&self, id: &str) -> StudioResult<()> {
        let mut session = self.lock()?;
        if session
            .latest
            .as_ref()
            .is_some_and(|s| s.analysis.analysis_id == id)
        {
            session.latest = None;
        }
        Ok(())
    }
}

fn validate_source(source: &str, side: &str) -> StudioResult<()> {
    let first = side == "A";
    if source.len() > MAX_SOURCE_BYTES {
        return Err(StudioError::new(
            "STUDIO_SOURCE_TOO_LARGE",
            if first {
                "Source A exceeds 64 KiB of UTF-8 data."
            } else {
                "Source B exceeds 64 KiB of UTF-8 data."
            },
        ));
    }
    if source.trim().is_empty() {
        return Err(StudioError::new(
            "STUDIO_EMPTY_SOURCE",
            if first {
                "Enter source A before running analysis."
            } else {
                "Enter source B before running analysis."
            },
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn state() -> StudioState {
        StudioState::new(Deployment::load_from_directory(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("resources/models"),
        ))
    }

    #[test]
    fn source_size_is_measured_in_utf8_bytes() {
        assert!(validate_source(&"é".repeat(MAX_SOURCE_BYTES / 2), "A").is_ok());
        assert!(validate_source(&"é".repeat(MAX_SOURCE_BYTES / 2 + 1), "B").is_err());
        assert!(validate_source("  \n", "A").is_err());
    }

    #[test]
    fn prediction_matches_canonical_engine() {
        let state = state();
        let result = state.analyze("x = 1".into(), "y = 2".into()).unwrap();
        let direct = state
            .deployment()
            .unwrap()
            .engine
            .predict_text("x = 1", "y = 2")
            .unwrap();
        assert_eq!(
            result.prediction.score.to_bits(),
            direct.score_value().to_bits()
        );
        assert_eq!(result.prediction.class_id, direct.class_id());
        assert_eq!(result.prediction.logit.to_bits(), direct.logit().to_bits());
    }

    #[test]
    fn cached_report_is_snapshot_bound_and_can_be_cleared() {
        let state = state();
        let first = state.analyze("x = 1".into(), "y = 2".into()).unwrap();
        let one = state.inspect(&first.analysis_id).unwrap();
        let two = state.inspect(&first.analysis_id).unwrap();
        assert_eq!(one.diagnostic_ns, two.diagnostic_ns);
        let second = state.analyze("a = 3".into(), "b = 4".into()).unwrap();
        assert!(state.inspect(&first.analysis_id).is_err());
        state.clear(&first.analysis_id).unwrap();
        assert!(state.inspect(&second.analysis_id).is_ok());
        state.clear(&second.analysis_id).unwrap();
        assert!(state.inspect(&second.analysis_id).is_err());
    }

    #[test]
    fn failed_analysis_invalidates_previous_snapshot() {
        let state = state();
        let first = state.analyze("x = 1".into(), "y = 2".into()).unwrap();
        assert!(state.analyze("".into(), "y = 2".into()).is_err());
        assert!(state.inspect(&first.analysis_id).is_err());
    }

    #[test]
    fn overlapping_requests_are_rejected() {
        let state = state();
        let _guard = state.lock().unwrap();
        let err = state.analyze("x = 1".into(), "y = 2".into()).err().unwrap();
        assert_eq!(err.code, "STUDIO_BUSY");
    }

    #[test]
    fn export_excludes_source_text_and_optional_diagnostics() {
        let state = state();
        let result = state
            .analyze("private_example = 123".into(), "y = 2".into())
            .unwrap();
        let json =
            serde_json::to_string(&state.report(&result.analysis_id, false).unwrap()).unwrap();
        assert!(!json.contains("private_example"));
        assert!(json.contains("\"diagnostics\":null"));
    }
}
