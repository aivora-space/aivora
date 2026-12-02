//! Verified native execution worker.
//!
//! This module connects the scientific NDJSON protocol to the
//! canonical Aivora Engine execution interface.
//!
//! A worker owns exactly one initialized engine. Verified model
//! parameters and optional vocabulary storage are reused across
//! independent requests.
//!
//! # Execution Policy
//!
//! Requests are executed sequentially by the transport layer.
//!
//! The worker does not train models, modify classification
//! thresholds, schedule repetitions, aggregate measurements,
//! or select experimental candidates.
//!
//! Training-only warmup and primary validation requests share
//! the same native mathematical execution pipeline.
//!
//! # Timing Boundaries
//!
//! Successful predictions preserve the native timing report
//! produced by the engine.
//!
//! Protocol validation, JSON decoding, response construction,
//! serialization, and standard-stream operations are excluded
//! from successful native prediction timing.
//!
//! Requests rejected before entering the engine receive a
//! separately measured policy-rejection duration.
//!
//! # Failure Semantics
//!
//! Recoverable request failures preserve their correlation
//! identity and return explicit error responses.
//!
//! Unexpected engine failures and inconsistent native timing
//! reports terminate the worker through a fatal application
//! error.
//!
//! No failed execution is converted into a negative prediction.

use std::time::Instant;

use aivora_engine::{ArtifactDigest, Engine, EngineConfig, ExperimentId};

use crate::args::experiment_enabled;
use crate::error::{BenchmarkError, BenchmarkResult, RequestError};
use crate::protocol::{Ready, Request, Response, Timings};

// ================================================================
// Native Worker
// ================================================================

/// Persistent verified native prediction worker.
///
/// The worker owns one initialized Aivora Engine and exposes
/// the scientific request execution boundary.
///
/// Model parameters, vocabulary identity, and classification
/// thresholds remain immutable throughout its lifetime.
///
/// The worker does not retain submitted source fragments or
/// accumulate predictive results between requests.
#[derive(Debug)]
pub struct Worker {
    engine: Engine,
}

// ================================================================
// Verified Initialization
// ================================================================

impl Worker {
    /// Initializes a worker from a validated engine configuration.
    ///
    /// The configured experiment must be explicitly enabled by
    /// the benchmark's candidate feature configuration.
    ///
    /// Artifact integrity and vocabulary compatibility are
    /// verified by the canonical engine implementation.
    ///
    /// Initialization occurs before any readiness record can
    /// be constructed.
    ///
    /// # Errors
    ///
    /// Returns a fatal application error when the requested
    /// experiment is unavailable or the native engine cannot
    /// be initialized.
    pub fn load(config: EngineConfig) -> BenchmarkResult<Self> {
        // Enforce application-level candidate isolation even
        // when initialization bypasses command-line parsing.
        if !experiment_enabled(config.experiment()) {
            return Err(BenchmarkError::Usage(
                "experiment is not enabled in this benchmark build",
            ));
        }

        let engine =
            Engine::load(config).map_err(BenchmarkError::Initialization)?;

        Ok(Self { engine })
    }
}

// ================================================================
// Verified Worker Metadata
// ================================================================

impl Worker {
    /// Returns the initialized experiment identity.
    #[must_use]
    pub fn experiment(&self) -> ExperimentId {
        self.engine.experiment()
    }

    /// Borrows the independently trusted and verified artifact
    /// digest associated with the initialized worker.
    #[must_use]
    pub fn artifact_digest(&self) -> &ArtifactDigest {
        self.engine.artifact_digest()
    }

    /// Returns the verified native classification threshold.
    ///
    /// The threshold originates from the loaded model artifact
    /// and cannot be modified through the worker interface.
    #[must_use]
    pub fn threshold_value(&self) -> f64 {
        self.engine.threshold_value()
    }

    /// Returns whether a verified vocabulary is loaded.
    #[must_use]
    pub fn has_vocabulary(&self) -> bool {
        self.engine.has_vocabulary()
    }

    /// Constructs the canonical worker readiness record.
    ///
    /// Readiness metadata can only be obtained after successful
    /// native worker initialization.
    ///
    /// The transport layer determines whether and when the
    /// readiness record is emitted.
    #[must_use]
    pub fn ready(&self) -> Ready {
        Ready::new(self.experiment(), self.artifact_digest())
    }
}

// ================================================================
// Scientific Request Execution
// ================================================================

impl Worker {
    /// Executes one correlated scientific request.
    ///
    /// The request must already have passed NDJSON decoding
    /// and correlation-identity validation.
    ///
    /// Scientific request policy is checked before entering
    /// the native prediction pipeline.
    ///
    /// Successful native predictions preserve their original
    /// numerical values and independently measured durations.
    ///
    /// Recoverable failures produce correlated error responses.
    ///
    /// The response borrows its correlation identities from the
    /// request and does not retain the original source buffers.
    ///
    /// # Errors
    ///
    /// Returns a fatal application error when native execution
    /// produces an unexpected failure, an inconsistent timing
    /// report, or an invalid response.
    pub fn execute<'a>(
        &self,
        request: &'a Request,
    ) -> BenchmarkResult<Response<'a>> {
        // --------------------------------------------------------
        // Scientific request policy
        // --------------------------------------------------------

        let policy_started = Instant::now();

        if let Err(error) = request.validate_policy() {
            let elapsed = policy_started.elapsed().as_nanos();

            return Ok(Response::failure(
                request,
                self.experiment(),
                error,
                Timings::total_only(elapsed),
            ));
        }

        // --------------------------------------------------------
        // Canonical native prediction
        // --------------------------------------------------------

        let measured = self.engine.predict_measured(request.source_pair());

        let (result, report) = measured.into_parts();

        // --------------------------------------------------------
        // Preserve and validate native timing measurements
        // --------------------------------------------------------

        let timings = Timings::from_report(&report)?;

        // --------------------------------------------------------
        // Correlated scientific response
        // --------------------------------------------------------

        match result {
            Ok(output) => Response::success(
                request,
                self.experiment(),
                self.threshold_value(),
                output,
                timings,
            ),

            Err(error) => {
                let Some(request_error) = RequestError::from_engine(&error)
                else {
                    return Err(BenchmarkError::Execution(error));
                };

                Ok(Response::failure(
                    request,
                    self.experiment(),
                    request_error,
                    timings,
                ))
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

    #[test]
    fn worker_supports_thread_safe_ownership() {
        fn assert_traits<T: Send + Sync>() {}

        assert_traits::<Worker>();
    }

    #[cfg(feature = "e01")]
    #[test]
    fn directory_cannot_initialize_as_model_artifact() {
        // A directory is not a serialized model artifact.
        // This fixture requires no trained models and performs
        // no filesystem modifications.
        let config = EngineConfig::from_hex(
            ExperimentId::E01,
            std::env::temp_dir(),
            &"ab".repeat(32),
            None,
        )
        .unwrap();

        assert!(matches!(
            Worker::load(config),
            Err(BenchmarkError::Initialization(_)),
        ));
    }

    #[cfg(all(feature = "e07", not(feature = "e01")))]
    #[test]
    fn direct_initialization_preserves_candidate_isolation() {
        // An E07 engine build can contain E01 capabilities
        // through additive representation features.
        //
        // The benchmark must nevertheless reject E01 unless
        // its own E01 candidate feature is enabled.
        let config = EngineConfig::from_hex(
            ExperimentId::E01,
            std::path::PathBuf::from("fixture.bin"),
            &"ab".repeat(32),
            None,
        )
        .unwrap();

        assert!(matches!(
            Worker::load(config),
            Err(BenchmarkError::Usage(_)),
        ));
    }
}
