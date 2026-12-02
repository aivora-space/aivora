//! External acceptance tests for native execution instrumentation.
//!
//! The tests verify observation semantics, numerical preservation,
//! stage ordering, and failure accounting.
//!
//! No machine-specific performance thresholds are asserted.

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

use aivora_engine::{
    EXECUTION_STAGE_COUNT, EngineError, ExecutionStage, ExperimentId,
    SourcePair, SourceSide, TOTAL_STAGE_NAME,
};

use common::{Fixture, SOURCE_A, SOURCE_B, experiments};

// ================================================================
// Numerical Preservation
// ================================================================

#[test]
fn instrumentation_preserves_complete_native_prediction() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let pair = SourcePair::from_text(SOURCE_A, SOURCE_B);

        let direct = fixture.reference(SOURCE_A, SOURCE_B);

        let ordinary = fixture.engine.predict(pair).unwrap();

        let measured = fixture.engine.predict_measured(pair);

        let observed = measured.output().unwrap();

        assert!(measured.is_success());

        assert_eq!(observed, &ordinary, "{experiment:?}");

        assert_eq!(observed.as_model_output(), &direct, "{experiment:?}",);

        assert_eq!(observed.logit().to_bits(), ordinary.logit().to_bits(),);

        assert_eq!(
            observed.score_value().to_bits(),
            ordinary.score_value().to_bits(),
        );

        assert_eq!(observed.class_id(), ordinary.class_id());
    }
}

// ================================================================
// Successful Stage Accounting
// ================================================================

#[test]
fn successful_prediction_reaches_every_execution_stage() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let measured = fixture.engine.predict_text_measured(SOURCE_A, SOURCE_B);

        assert!(measured.is_success(), "{experiment:?}");

        let timings = measured.timings();

        assert!(timings.all_stages_reached());

        assert_eq!(timings.reached_stage_count(), EXECUTION_STAGE_COUNT,);

        for stage in ExecutionStage::ALL {
            assert!(timings.elapsed(stage).is_some());
            assert!(timings.elapsed_ns(stage).is_some());
        }

        assert_eq!(timings.last_stage(), Some(ExecutionStage::Inference),);

        assert_eq!(measured.failed_stage(), None);
    }
}

#[test]
fn timing_records_preserve_stable_transport_order() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let measured = fixture.engine.predict_text_measured(SOURCE_A, SOURCE_B);

        assert!(measured.is_success());

        let report = measured.timings();
        let records = report.records_ns();

        assert_eq!(
            records.map(|(stage, _)| stage),
            [
                "validation",
                "representation",
                "inference",
                TOTAL_STAGE_NAME,
            ],
        );

        assert_eq!(records[3].1, Some(report.total_ns()),);

        for stage in ExecutionStage::ALL {
            assert_eq!(records[stage.index()].1, report.elapsed_ns(stage),);
        }
    }
}

#[test]
fn successful_timing_report_can_be_consumed_losslessly() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let measured = fixture.engine.predict_text_measured(SOURCE_A, SOURCE_B);

        let expected = *measured.output().unwrap();
        let expected_timings = *measured.timings();

        let (result, timings) = measured.into_parts();

        assert_eq!(result.unwrap(), expected);
        assert_eq!(timings, expected_timings);
    }
}

// ================================================================
// Failed Execution Accounting
// ================================================================

#[test]
fn invalid_utf8_preserves_only_reached_stage_timings() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let measured = fixture
            .engine
            .predict_bytes_measured(SOURCE_A.as_bytes(), &[0xFF]);

        assert!(measured.is_failure());
        assert!(measured.output().is_none());

        assert!(matches!(
            measured.error(),
            Some(EngineError::SourceValidation {
                side: SourceSide::Second,
                ..
            }),
        ));

        assert_eq!(measured.failed_stage(), Some(ExecutionStage::Validation),);

        let timings = measured.timings();

        assert_eq!(timings.reached_stage_count(), 1);

        assert!(timings.elapsed(ExecutionStage::Validation).is_some(),);

        assert_eq!(timings.elapsed(ExecutionStage::Representation), None,);

        assert_eq!(timings.elapsed(ExecutionStage::Inference), None,);

        assert_eq!(timings.records_ns()[3].1, Some(timings.total_ns()),);
    }
}

#[test]
fn failed_measurement_does_not_contaminate_next_request() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let failure = fixture.engine.predict_bytes_measured(&[0xFF], b"x");

        assert!(failure.is_failure());

        let success = fixture.engine.predict_text_measured(SOURCE_A, SOURCE_B);

        assert!(success.is_success());

        assert!(success.timings().all_stages_reached());

        assert_eq!(success.failed_stage(), None);
    }
}

#[test]
fn structural_and_hybrid_failures_stop_before_inference() {
    for experiment in experiments() {
        if !matches!(
            experiment,
            ExperimentId::E04
                | ExperimentId::E05
                | ExperimentId::E06
                | ExperimentId::E07
                | ExperimentId::E08
                | ExperimentId::E09
        ) {
            continue;
        }

        let fixture = Fixture::new(experiment);

        let measured = fixture
            .engine
            .predict_text_measured("def incomplete(", SOURCE_B);

        assert!(measured.is_failure(), "{experiment:?}");

        assert!(matches!(
            measured.error(),
            Some(EngineError::Representation(_)),
        ));

        assert_eq!(
            measured.failed_stage(),
            Some(ExecutionStage::Representation),
        );

        let timings = measured.timings();

        assert!(timings.reached(ExecutionStage::Validation));

        assert!(timings.reached(ExecutionStage::Representation),);

        assert!(!timings.reached(ExecutionStage::Inference));

        assert_eq!(timings.reached_stage_count(), 2);
    }
}
