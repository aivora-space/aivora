//! External symmetry tests for source-pair predictive execution.
//!
//! Source order must not change the predicted class.
//!
//! Numerical outputs must agree within the canonical model-family
//! parity tolerance.
//!
//! Failed source validation preserves the corresponding source
//! identity when the pair is reversed.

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

use aivora_engine::{EngineOutput, ExperimentId, SourcePair, SourceSide};

use common::{Fixture, SOURCE_A, SOURCE_B, experiments};

// ================================================================
// Symmetry Assertion
// ================================================================

fn assert_symmetric(
    experiment: ExperimentId,
    first: EngineOutput,
    second: EngineOutput,
) {
    let tolerance = first
        .parity_tolerance()
        .expect("enabled model must define a parity tolerance");

    assert_eq!(first.experiment(), experiment);
    assert_eq!(second.experiment(), experiment);

    assert_eq!(first.representation(), second.representation(),);

    assert_eq!(
        first.threshold_value().to_bits(),
        second.threshold_value().to_bits(),
    );

    let logit_difference = (first.logit() - second.logit()).abs();

    let score_difference = (first.score_value() - second.score_value()).abs();

    assert!(
        logit_difference <= tolerance,
        "{experiment:?}: logit asymmetry {logit_difference}",
    );

    assert!(
        score_difference <= tolerance,
        "{experiment:?}: score asymmetry {score_difference}",
    );

    assert_eq!(
        first.class_id(),
        second.class_id(),
        "{experiment:?}: asymmetric classification",
    );
}

// ================================================================
// Representative Source-Pair Symmetry
// ================================================================

#[test]
fn every_experiment_preserves_source_pair_symmetry() {
    let sources = [
        (SOURCE_A, SOURCE_B),
        ("x = 1\n", "y = 2\n"),
        (
            "def total(x, y):\n    return x + y\n",
            "def difference(x, y):\n    return x - y\n",
        ),
        (
            "for i in range(10):\n    print(i)\n",
            "def value():\n    return 42\n",
        ),
        (
            "def identity(x):\n    return x\n",
            "def identity(x):\n    return x\n",
        ),
        ("café = 1\n", "变量 = 2\n"),
    ];

    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        for (first, second) in sources {
            let pair = SourcePair::from_text(first, second);

            let forward = fixture.engine.predict(pair).unwrap();

            let reverse = fixture.engine.predict(pair.reversed()).unwrap();

            assert_symmetric(experiment, forward, reverse);
        }
    }
}

#[test]
fn measured_execution_preserves_symmetry() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let pair = SourcePair::from_text(SOURCE_A, SOURCE_B);

        let forward = fixture.engine.predict_measured(pair);

        let reverse = fixture.engine.predict_measured(pair.reversed());

        assert!(forward.is_success());
        assert!(reverse.is_success());

        assert_symmetric(
            experiment,
            *forward.output().unwrap(),
            *reverse.output().unwrap(),
        );
    }
}

#[test]
fn reversal_matches_direct_canonical_execution() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let reference = fixture.reference(SOURCE_B, SOURCE_A);

        let actual = fixture.engine.predict_text(SOURCE_B, SOURCE_A).unwrap();

        assert_eq!(actual.as_model_output(), &reference, "{experiment:?}",);
    }
}

// ================================================================
// Failure Orientation
// ================================================================

#[test]
fn source_reversal_preserves_invalid_fragment_identity() {
    for experiment in experiments() {
        let fixture = Fixture::new(experiment);

        let pair = SourcePair::new(&[0xFF], SOURCE_B.as_bytes());

        let first = fixture.engine.predict(pair).unwrap_err();

        let second = fixture.engine.predict(pair.reversed()).unwrap_err();

        assert_eq!(first.source_side(), Some(SourceSide::First),);

        assert_eq!(second.source_side(), Some(SourceSide::Second),);

        assert_eq!(first.code(), second.code());

        assert_eq!(first.upstream_code(), second.upstream_code(),);
    }
}

// ================================================================
// Long Sequence Symmetry
// ================================================================

#[cfg(feature = "e10")]
#[test]
fn cnn_preserves_symmetry_for_long_and_short_sources() {
    let fixture = Fixture::new(ExperimentId::E10);

    // This source exceeds the fixed CNN token sequence length,
    // while remaining well within the source byte limit.
    let long_source = "x = x + 1\n".repeat(600);

    let short_source = "y = 1\n";

    let pair = SourcePair::from_text(&long_source, short_source);

    let forward = fixture.engine.predict(pair).unwrap();

    let reverse = fixture.engine.predict(pair.reversed()).unwrap();

    assert_symmetric(ExperimentId::E10, forward, reverse);

    let reference = fixture.reference(&long_source, short_source);

    assert_eq!(forward.as_model_output(), &reference,);
}

#[cfg(feature = "e10")]
#[test]
fn cnn_preserves_symmetry_for_empty_and_nonempty_sources() {
    let fixture = Fixture::new(ExperimentId::E10);

    let pair = SourcePair::from_text("", SOURCE_B);

    let forward = fixture.engine.predict(pair).unwrap();

    let reverse = fixture.engine.predict(pair.reversed()).unwrap();

    assert_symmetric(ExperimentId::E10, forward, reverse);
}
