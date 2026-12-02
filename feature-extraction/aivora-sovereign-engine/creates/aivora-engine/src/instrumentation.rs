//! Optional native execution instrumentation.
//!
//! This module provides monotonic timing measurements for the
//! complete source-to-prediction execution pipeline.
//!
//! Ordinary and measured predictions share the same mathematical
//! execution path through a private static-dispatch observer.
//!
//! # Timing Boundaries
//!
//! The measured interval begins immediately before source
//! validation and ends after prediction construction.
//!
//! It includes:
//!
//! - Canonical source validation.
//! - Representation construction.
//! - Native inference.
//! - Prediction construction.
//! - Native orchestration and instrumentation overhead.
//!
//! It excludes:
//!
//! - Process startup.
//! - Model initialization.
//! - Vocabulary initialization.
//! - Dataset loading.
//! - Transport decoding.
//! - Result serialization.
//! - Terminal output.
//!
//! # Failed Execution
//!
//! A failed operation preserves the durations of all stages that
//! were reached, including the stage that returned the failure.
//!
//! Unreached stages are represented by `None`, not zero.
//!
//! # Scientific Interpretation
//!
//! Total execution duration is measured independently. It is not
//! reconstructed from the individual stage measurements.
//!
//! Instrumentation overhead must be considered when interpreting
//! measured execution durations.

use std::time::{Duration, Instant};

use crate::error::{EngineError, EngineResult};
use crate::output::EngineOutput;

// ================================================================
// Canonical Timing Metadata
// ================================================================

/// Number of individually measured execution stages.
///
/// The independently measured total duration is stored separately.
pub const EXECUTION_STAGE_COUNT: usize = 3;

/// Stable identifier for the complete execution interval.
pub const TOTAL_STAGE_NAME: &str = "total";

// ================================================================
// Execution Stage
// ================================================================

/// Identifies a stage of the native prediction pipeline.
///
/// The complete execution interval is not an individual stage.
/// It is measured independently through [`TimingReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ExecutionStage {
    /// Canonical source-size and UTF-8 validation.
    Validation,

    /// Canonical experiment-specific representation extraction.
    Representation,

    /// Native inference and prediction construction.
    Inference,
}

impl ExecutionStage {
    /// All execution stages in their canonical execution order.
    pub const ALL: [Self; EXECUTION_STAGE_COUNT] =
        [Self::Validation, Self::Representation, Self::Inference];

    /// Returns the zero-based canonical stage index.
    #[must_use]
    pub const fn index(self) -> usize {
        match self {
            Self::Validation => 0,
            Self::Representation => 1,
            Self::Inference => 2,
        }
    }

    /// Returns the stable scientific stage identifier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Validation => "validation",
            Self::Representation => "representation",
            Self::Inference => "inference",
        }
    }
}

impl std::fmt::Display for ExecutionStage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.as_str())
    }
}

// ================================================================
// Timing Report
// ================================================================

/// Immutable timing report for one native prediction attempt.
///
/// Individual durations are present only for stages that were
/// reached during execution.
///
/// A completed stage may have returned either a successful value
/// or a typed error.
///
/// The total duration is always present.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TimingReport {
    stages: [Option<Duration>; EXECUTION_STAGE_COUNT],
    total: Duration,
}

impl TimingReport {
    /// Returns the observed duration of a specific execution stage.
    ///
    /// Returns `None` when execution did not reach the stage.
    #[must_use]
    pub const fn elapsed(&self, stage: ExecutionStage) -> Option<Duration> {
        self.stages[stage.index()]
    }

    /// Returns the observed stage duration in integer nanoseconds.
    ///
    /// The conversion preserves the complete duration without
    /// floating-point rounding.
    #[must_use]
    pub fn elapsed_ns(&self, stage: ExecutionStage) -> Option<u128> {
        self.elapsed(stage).map(|duration| duration.as_nanos())
    }

    /// Returns the independently measured total duration.
    #[must_use]
    pub const fn total(&self) -> Duration {
        self.total
    }

    /// Returns the total duration in integer nanoseconds.
    #[must_use]
    pub const fn total_ns(&self) -> u128 {
        self.total.as_nanos()
    }

    /// Returns whether execution reached the specified stage.
    #[must_use]
    pub const fn reached(&self, stage: ExecutionStage) -> bool {
        self.elapsed(stage).is_some()
    }

    /// Returns the number of stages reached during execution.
    #[must_use]
    pub fn reached_stage_count(&self) -> usize {
        self.stages.iter().filter(|value| value.is_some()).count()
    }

    /// Returns whether every individual stage was reached.
    ///
    /// This method does not establish successful prediction.
    /// The final stage may itself have returned an error.
    #[must_use]
    pub fn all_stages_reached(&self) -> bool {
        self.stages.iter().all(Option::is_some)
    }

    /// Returns the last stage reached during execution.
    ///
    /// This information is particularly useful for failed
    /// prediction attempts.
    #[must_use]
    pub fn last_stage(&self) -> Option<ExecutionStage> {
        ExecutionStage::ALL
            .into_iter()
            .rev()
            .find(|&stage| self.reached(stage))
    }

    /// Iterates over individually measured stages.
    ///
    /// Canonical stage order is preserved. Unreached stages
    /// remain represented by `None`.
    pub fn stages(
        &self,
    ) -> impl DoubleEndedIterator<Item = (ExecutionStage, Option<Duration>)>
    + ExactSizeIterator
    + '_ {
        ExecutionStage::ALL
            .into_iter()
            .map(|stage| (stage, self.elapsed(stage)))
    }

    /// Returns the timing records in canonical transport order.
    ///
    /// The resulting array contains validation, representation,
    /// inference, and total measurements.
    ///
    /// Unreached stages contain `None`.
    ///
    /// The total record always contains a duration.
    #[must_use]
    pub fn records_ns(&self) -> [(&'static str, Option<u128>); 4] {
        [
            (
                ExecutionStage::Validation.as_str(),
                self.elapsed_ns(ExecutionStage::Validation),
            ),
            (
                ExecutionStage::Representation.as_str(),
                self.elapsed_ns(ExecutionStage::Representation),
            ),
            (
                ExecutionStage::Inference.as_str(),
                self.elapsed_ns(ExecutionStage::Inference),
            ),
            (TOTAL_STAGE_NAME, Some(self.total_ns())),
        ]
    }
}

// ================================================================
// Measured Prediction
// ================================================================

/// Result of an instrumented native prediction attempt.
///
/// Both successful predictions and operational failures preserve
/// their associated timing information.
///
/// This type intentionally does not implement `Copy` or `Clone`
/// because an operational error may own an upstream error source.
#[derive(Debug)]
#[must_use]
pub struct MeasuredPrediction {
    result: EngineResult<EngineOutput>,
    timings: TimingReport,
}

impl MeasuredPrediction {
    /// Constructs a measured prediction from internal execution.
    ///
    /// Construction is restricted to the engine crate.
    pub(crate) const fn new(
        result: EngineResult<EngineOutput>,
        timings: TimingReport,
    ) -> Self {
        Self { result, timings }
    }

    /// Borrows the complete predictive result.
    pub const fn result(&self) -> &EngineResult<EngineOutput> {
        &self.result
    }
    /// Borrows the successful prediction when available.
    #[must_use]
    pub fn output(&self) -> Option<&EngineOutput> {
        self.result.as_ref().ok()
    }

    /// Borrows the operational failure when available.
    #[must_use]
    pub fn error(&self) -> Option<&EngineError> {
        self.result.as_ref().err()
    }

    /// Returns the timing report associated with the attempt.
    #[must_use]
    pub const fn timings(&self) -> &TimingReport {
        &self.timings
    }

    /// Returns whether predictive execution succeeded.
    #[must_use]
    pub const fn is_success(&self) -> bool {
        self.result.is_ok()
    }

    /// Returns whether predictive execution failed.
    #[must_use]
    pub const fn is_failure(&self) -> bool {
        self.result.is_err()
    }

    /// Returns the failed stage when it can be identified.
    ///
    /// Successful execution returns `None`.
    ///
    /// Failed execution returns the last stage reached by the
    /// canonical pipeline.
    #[must_use]
    pub fn failed_stage(&self) -> Option<ExecutionStage> {
        if self.is_failure() {
            self.timings.last_stage()
        } else {
            None
        }
    }

    /// Consumes the measured prediction and returns its components.
    pub fn into_parts(self) -> (EngineResult<EngineOutput>, TimingReport) {
        (self.result, self.timings)
    }

    /// Consumes the measured prediction and returns its result.
    ///
    /// Timing information is discarded by this operation.
    pub fn into_result(self) -> EngineResult<EngineOutput> {
        self.result
    }
}

// ================================================================
// Internal Execution Observation
// ================================================================

/// Private static-dispatch interface for stage observation.
///
/// The observer executes an operation exactly once and preserves
/// its returned value without numerical transformation.
pub(crate) trait StageObserver {
    /// Executes and optionally observes a pipeline stage.
    fn observe<T>(
        &mut self,
        stage: ExecutionStage,
        operation: impl FnOnce() -> T,
    ) -> T;
}

// ================================================================
// Ordinary Execution Observer
// ================================================================

/// Zero-sized observer for ordinary native prediction.
///
/// This observer performs no clock reads and retains no timing
/// information.
#[derive(Debug, Default)]
pub(crate) struct NoopObserver;

impl StageObserver for NoopObserver {
    #[inline]
    fn observe<T>(
        &mut self,
        _stage: ExecutionStage,
        operation: impl FnOnce() -> T,
    ) -> T {
        operation()
    }
}

// ================================================================
// Monotonic Timing Observer
// ================================================================

/// Internal observer that records native execution durations.
///
/// Timing storage is fixed-size and contains no heap-allocated
/// collections.
pub(crate) struct TimingObserver {
    started: Instant,
    stages: [Option<Duration>; EXECUTION_STAGE_COUNT],
}

impl TimingObserver {
    /// Starts a new complete execution measurement.
    pub(crate) fn start() -> Self {
        Self {
            started: Instant::now(),
            stages: [None; EXECUTION_STAGE_COUNT],
        }
    }

    /// Completes the independent total execution measurement.
    ///
    /// The total is observed directly rather than reconstructed
    /// from the individual stage durations.
    pub(crate) fn finish(self) -> TimingReport {
        let total = self.started.elapsed();

        TimingReport {
            stages: self.stages,
            total,
        }
    }
}

impl StageObserver for TimingObserver {
    #[inline]
    fn observe<T>(
        &mut self,
        stage: ExecutionStage,
        operation: impl FnOnce() -> T,
    ) -> T {
        let started = Instant::now();

        let result = operation();

        let elapsed = started.elapsed();

        self.stages[stage.index()] = Some(elapsed);

        result
    }
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use std::cell::Cell;
    use std::mem::size_of;

    // ============================================================
    // Canonical Stage Metadata
    // ============================================================

    #[test]
    fn stage_count_is_canonical() {
        assert_eq!(EXECUTION_STAGE_COUNT, 3);
        assert_eq!(ExecutionStage::ALL.len(), 3);
    }

    #[test]
    fn stage_indices_preserve_execution_order() {
        for (index, stage) in ExecutionStage::ALL.into_iter().enumerate() {
            assert_eq!(stage.index(), index);
        }
    }

    #[test]
    fn stage_names_are_canonical() {
        assert_eq!(
            ExecutionStage::ALL.map(ExecutionStage::as_str),
            ["validation", "representation", "inference"],
        );

        assert_eq!(TOTAL_STAGE_NAME, "total");
    }

    #[test]
    fn stage_display_preserves_stable_identity() {
        for stage in ExecutionStage::ALL {
            assert_eq!(stage.to_string(), stage.as_str());
        }
    }

    // ============================================================
    // Ordinary Execution
    // ============================================================

    #[test]
    fn ordinary_observer_has_zero_sized_storage() {
        assert_eq!(size_of::<NoopObserver>(), 0);
    }

    #[test]
    fn ordinary_observer_preserves_returned_value() {
        let mut observer = NoopObserver;

        let value = observer.observe(ExecutionStage::Validation, || 42_u32);

        assert_eq!(value, 42);
    }

    #[test]
    fn ordinary_observer_executes_operation_exactly_once() {
        let mut observer = NoopObserver;
        let calls = Cell::new(0);

        observer.observe(ExecutionStage::Representation, || {
            calls.set(calls.get() + 1)
        });

        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn ordinary_observer_preserves_failure() {
        let mut observer = NoopObserver;

        let result: Result<(), &'static str> = observer
            .observe(ExecutionStage::Inference, || Err("fixture failure"));

        assert_eq!(result, Err("fixture failure"));
    }

    #[test]
    fn ordinary_observer_preserves_owned_storage() {
        let mut observer = NoopObserver;
        let original = vec![1_u8, 2, 3];
        let pointer = original.as_ptr();

        let returned =
            observer.observe(ExecutionStage::Representation, || original);

        assert_eq!(returned.as_ptr(), pointer);
    }

    // ============================================================
    // Measured Execution
    // ============================================================

    #[test]
    fn untouched_stages_are_absent() {
        let report = TimingObserver::start().finish();

        for stage in ExecutionStage::ALL {
            assert_eq!(report.elapsed(stage), None);
            assert_eq!(report.elapsed_ns(stage), None);
            assert!(!report.reached(stage));
        }

        assert_eq!(report.reached_stage_count(), 0);
        assert_eq!(report.last_stage(), None);
        assert!(!report.all_stages_reached());
    }

    #[test]
    fn timing_observer_preserves_returned_value() {
        let mut observer = TimingObserver::start();

        let value = observer.observe(ExecutionStage::Validation, || 42_u32);

        let report = observer.finish();

        assert_eq!(value, 42);
        assert!(report.reached(ExecutionStage::Validation));
    }

    #[test]
    fn measured_operation_executes_exactly_once() {
        let mut observer = TimingObserver::start();
        let calls = Cell::new(0);

        observer.observe(ExecutionStage::Representation, || {
            calls.set(calls.get() + 1)
        });

        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn every_reached_stage_has_a_duration() {
        let mut observer = TimingObserver::start();

        for stage in ExecutionStage::ALL {
            observer.observe(stage, || ());
        }

        let report = observer.finish();

        assert!(report.all_stages_reached());
        assert_eq!(report.reached_stage_count(), 3);

        assert_eq!(report.last_stage(), Some(ExecutionStage::Inference),);
    }

    #[test]
    fn measured_failure_preserves_stage_duration() {
        let mut observer = TimingObserver::start();

        let result: Result<(), &'static str> = observer
            .observe(ExecutionStage::Validation, || Err("invalid input"));

        let report = observer.finish();

        assert_eq!(result, Err("invalid input"));

        assert!(report.reached(ExecutionStage::Validation));
        assert!(!report.reached(ExecutionStage::Representation));
        assert!(!report.reached(ExecutionStage::Inference));
    }

    #[test]
    fn failed_representation_preserves_prior_measurement() {
        let mut observer = TimingObserver::start();

        observer.observe(ExecutionStage::Validation, || ());

        let result: Result<(), &'static str> = observer
            .observe(ExecutionStage::Representation, || {
                Err("invalid representation")
            });

        let report = observer.finish();

        assert!(result.is_err());
        assert_eq!(report.reached_stage_count(), 2);

        assert_eq!(report.last_stage(), Some(ExecutionStage::Representation),);

        assert_eq!(report.elapsed(ExecutionStage::Inference), None,);
    }

    #[test]
    fn zero_duration_is_distinct_from_unreached_stage() {
        let report = TimingReport {
            stages: [Some(Duration::ZERO), None, None],
            total: Duration::ZERO,
        };

        assert_eq!(report.elapsed_ns(ExecutionStage::Validation), Some(0),);

        assert_eq!(report.elapsed_ns(ExecutionStage::Representation), None,);
    }

    // ============================================================
    // Timing Report
    // ============================================================

    #[test]
    fn nanosecond_conversion_preserves_integer_precision() {
        let report = TimingReport {
            stages: [
                Some(Duration::new(1, 234)),
                Some(Duration::from_nanos(50)),
                None,
            ],
            total: Duration::new(2, 456),
        };

        assert_eq!(
            report.elapsed_ns(ExecutionStage::Validation),
            Some(1_000_000_234),
        );

        assert_eq!(report.elapsed_ns(ExecutionStage::Representation), Some(50),);

        assert_eq!(report.total_ns(), 2_000_000_456);
    }

    #[test]
    fn total_is_not_reconstructed_from_stage_durations() {
        let report = TimingReport {
            stages: [
                Some(Duration::from_nanos(10)),
                Some(Duration::from_nanos(20)),
                Some(Duration::from_nanos(30)),
            ],
            total: Duration::from_nanos(100),
        };

        assert_eq!(report.total_ns(), 100);
    }

    #[test]
    fn stage_iteration_preserves_canonical_order() {
        let report = TimingObserver::start().finish();

        let stages: Vec<_> = report.stages().map(|(stage, _)| stage).collect();

        assert_eq!(stages, ExecutionStage::ALL);
    }

    #[test]
    fn stage_iteration_supports_reverse_traversal() {
        let report = TimingObserver::start().finish();

        let stages: Vec<_> =
            report.stages().rev().map(|(stage, _)| stage).collect();

        assert_eq!(
            stages,
            [
                ExecutionStage::Inference,
                ExecutionStage::Representation,
                ExecutionStage::Validation,
            ],
        );
    }

    #[test]
    fn transport_records_preserve_canonical_order() {
        let report = TimingReport {
            stages: [
                Some(Duration::from_nanos(10)),
                Some(Duration::from_nanos(20)),
                Some(Duration::from_nanos(30)),
            ],
            total: Duration::from_nanos(100),
        };

        assert_eq!(
            report.records_ns(),
            [
                ("validation", Some(10)),
                ("representation", Some(20)),
                ("inference", Some(30)),
                ("total", Some(100)),
            ],
        );
    }

    #[test]
    fn transport_records_preserve_unreached_stages() {
        let report = TimingReport {
            stages: [Some(Duration::from_nanos(10)), None, None],
            total: Duration::from_nanos(25),
        };

        assert_eq!(
            report.records_ns(),
            [
                ("validation", Some(10)),
                ("representation", None),
                ("inference", None),
                ("total", Some(25)),
            ],
        );
    }

    // ============================================================
    // Measured Prediction
    // ============================================================

    #[test]
    fn failed_prediction_preserves_error_and_timings() {
        let report = TimingReport {
            stages: [Some(Duration::from_nanos(10)), None, None],
            total: Duration::from_nanos(20),
        };

        let measured = MeasuredPrediction::new(
            Err(EngineError::MissingVocabulary),
            report,
        );

        assert!(measured.is_failure());
        assert!(!measured.is_success());
        assert!(measured.output().is_none());

        assert_eq!(measured.failed_stage(), Some(ExecutionStage::Validation),);

        assert_eq!(
            measured.error().unwrap().code(),
            "ENGINE_MISSING_VOCABULARY",
        );

        assert_eq!(measured.timings(), &report);
    }

    #[test]
    fn measured_prediction_components_preserve_result() {
        let report = TimingObserver::start().finish();

        let measured = MeasuredPrediction::new(
            Err(EngineError::VocabularyMismatch),
            report,
        );

        let (result, timings) = measured.into_parts();

        assert!(matches!(result, Err(EngineError::VocabularyMismatch),));

        assert_eq!(timings, report);
    }

    #[test]
    fn timing_types_support_thread_safe_transfer() {
        fn assert_traits<T: Send + Sync>() {}

        assert_traits::<ExecutionStage>();
        assert_traits::<TimingReport>();
        assert_traits::<MeasuredPrediction>();
    }

    #[test]
    fn timing_report_supports_copy_semantics() {
        fn assert_copy<T: Copy>() {}

        assert_copy::<TimingReport>();
    }
}
