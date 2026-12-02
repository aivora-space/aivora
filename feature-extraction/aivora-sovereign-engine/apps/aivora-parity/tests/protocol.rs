//! Integration tests for the versioned parity transport.

use std::io::Cursor;

use aivora_inference::{ExperimentId, RepresentationKind};

use aivora_parity::{
    HEADER_BYTES, Header, MAX_ROWS, ParityError, PredictionRecord,
    REQUEST_MAGIC, RESPONSE_MAGIC, RESPONSE_RECORD_BYTES,
};

use aivora_parity::protocol::{
    experiment_from_number, experiment_number, representation_number,
};

#[test]
fn canonical_protocol_sizes_are_exact() {
    assert_eq!(HEADER_BYTES, 16);
    assert_eq!(RESPONSE_RECORD_BYTES, 17);
    assert_eq!(MAX_ROWS, 10_000);
}

#[test]
fn magic_values_are_versioned_and_distinct() {
    assert_eq!(&REQUEST_MAGIC, b"AIVPAR01");
    assert_eq!(&RESPONSE_MAGIC, b"AIVRES01");

    assert_ne!(REQUEST_MAGIC, RESPONSE_MAGIC);
}

#[test]
fn every_experiment_round_trips() {
    for (index, experiment) in ExperimentId::ALL.iter().copied().enumerate() {
        let number = (index + 1) as u8;

        assert_eq!(experiment_from_number(number).unwrap(), experiment,);

        assert_eq!(experiment_number(experiment).unwrap(), number,);
    }
}

#[test]
fn invalid_experiment_numbers_are_rejected() {
    for number in [0, 11, 100, 255] {
        assert!(matches!(
            experiment_from_number(number),
            Err(ParityError::InvalidExperiment(_)),
        ));
    }
}

#[test]
fn representation_wire_numbers_are_canonical() {
    let representations = [
        RepresentationKind::Lexical,
        RepresentationKind::Structural,
        RepresentationKind::Hybrid,
        RepresentationKind::SequencePair,
    ];

    for (index, representation) in representations.iter().copied().enumerate() {
        assert_eq!(
            representation_number(representation,).unwrap(),
            index as u8,
        );
    }
}

#[test]
fn independent_request_fixture_is_accepted() {
    let bytes = [
        b'A', b'I', b'V', b'P', b'A', b'R', b'0', b'1', 7, 2, 0, 0, 3, 0, 0, 0,
    ];

    let header = Header::read_request(&mut Cursor::new(bytes)).unwrap();

    assert_eq!(header.experiment(), ExperimentId::E07,);

    assert_eq!(header.representation(), RepresentationKind::Hybrid,);

    assert_eq!(header.rows(), 3);
}

#[test]
fn request_encoder_matches_independent_fixture() {
    let header = Header::new(ExperimentId::E10, 1024).unwrap();

    let expected = [
        b'A', b'I', b'V', b'P', b'A', b'R', b'0', b'1', 10, 3, 0, 0, 0, 4, 0, 0,
    ];

    assert_eq!(header.encode_request().unwrap(), expected,);
}

#[test]
fn response_encoder_matches_independent_fixture() {
    let header = Header::new(ExperimentId::E04, 1).unwrap();

    let expected = [
        b'A', b'I', b'V', b'R', b'E', b'S', b'0', b'1', 4, 1, 0, 0, 1, 0, 0, 0,
    ];

    assert_eq!(header.encode_response().unwrap(), expected,);
}

#[test]
fn every_experiment_header_round_trips() {
    for experiment in ExperimentId::ALL {
        let original = Header::new(experiment, MAX_ROWS).unwrap();

        let request = original.encode_request().unwrap();

        let response = original.encode_response().unwrap();

        assert_eq!(
            Header::read_request(&mut Cursor::new(request),).unwrap(),
            original,
        );

        assert_eq!(
            Header::read_response(&mut Cursor::new(response),).unwrap(),
            original,
        );
    }
}

#[test]
fn exact_row_limit_is_accepted() {
    assert!(Header::new(ExperimentId::E01, MAX_ROWS,).is_ok());
}

#[test]
fn invalid_row_counts_are_rejected() {
    for rows in [0, MAX_ROWS + 1, u32::MAX] {
        assert!(matches!(
            Header::new(ExperimentId::E01, rows),
            Err(ParityError::InvalidRowCount(_)),
        ));
    }
}

#[test]
fn every_truncated_header_prefix_is_rejected() {
    let bytes = Header::new(ExperimentId::E01, 1)
        .unwrap()
        .encode_request()
        .unwrap();

    for length in 0..HEADER_BYTES {
        let result = Header::read_request(&mut Cursor::new(&bytes[..length]));

        assert!(matches!(result, Err(ParityError::Truncated(_)),));
    }
}

#[test]
fn invalid_magic_is_rejected() {
    let mut bytes = Header::new(ExperimentId::E01, 1)
        .unwrap()
        .encode_request()
        .unwrap();

    bytes[0] = b'X';

    assert!(Header::read_request(&mut Cursor::new(bytes),).is_err());
}

#[test]
fn unsupported_protocol_version_is_rejected() {
    let mut bytes = Header::new(ExperimentId::E01, 1)
        .unwrap()
        .encode_request()
        .unwrap();

    bytes[7] = b'2';

    assert!(Header::read_request(&mut Cursor::new(bytes),).is_err());
}

#[test]
fn response_magic_cannot_be_used_for_requests() {
    let bytes = Header::new(ExperimentId::E01, 1)
        .unwrap()
        .encode_response()
        .unwrap();

    assert!(Header::read_request(&mut Cursor::new(bytes),).is_err());
}

#[test]
fn request_magic_cannot_be_used_for_responses() {
    let bytes = Header::new(ExperimentId::E01, 1)
        .unwrap()
        .encode_request()
        .unwrap();

    assert!(Header::read_response(&mut Cursor::new(bytes),).is_err());
}

#[test]
fn reserved_bytes_must_be_zero() {
    let original = Header::new(ExperimentId::E01, 1)
        .unwrap()
        .encode_request()
        .unwrap();

    for offset in [10, 11] {
        let mut modified = original;

        modified[offset] = 1;

        assert!(Header::read_request(&mut Cursor::new(modified),).is_err());
    }
}

#[test]
fn equal_dimensions_do_not_allow_representation_substitution() {
    let mut bytes = Header::new(ExperimentId::E01, 1)
        .unwrap()
        .encode_request()
        .unwrap();

    // Structural and lexical inputs both have 11 features.
    // Their experimental identities remain distinct.
    bytes[9] = 1;

    assert!(Header::read_request(&mut Cursor::new(bytes),).is_err());
}

#[test]
fn excessive_wire_row_count_is_rejected() {
    let mut bytes = Header::new(ExperimentId::E01, 1)
        .unwrap()
        .encode_request()
        .unwrap();

    bytes[12..16].copy_from_slice(&(MAX_ROWS + 1).to_le_bytes());

    assert!(matches!(
        Header::read_request(&mut Cursor::new(bytes),),
        Err(ParityError::InvalidRowCount(_)),
    ));
}

#[test]
fn independent_prediction_fixture_is_accepted() {
    let bytes = [
        // Logit = -1.0.
        0, 0, 0, 0, 0, 0, 240, 191, // Score = 0.25.
        0, 0, 0, 0, 0, 0, 208, 63, // Class = 0.
        0,
    ];

    let record = PredictionRecord::from_bytes(bytes).unwrap();

    assert_eq!(record.logit(), -1.0);
    assert_eq!(record.score(), 0.25);
    assert_eq!(record.class(), 0);
}

#[test]
fn prediction_record_round_trips() {
    let original = PredictionRecord::new(-2.75, 0.125, 0).unwrap();

    let recovered = PredictionRecord::from_bytes(original.to_bytes()).unwrap();

    assert_eq!(recovered, original);
}

#[test]
fn signed_zero_logit_is_preserved() {
    let original = PredictionRecord::new(-0.0, 0.5, 1).unwrap();

    let recovered = PredictionRecord::from_bytes(original.to_bytes()).unwrap();

    assert_eq!(recovered.logit().to_bits(), (-0.0_f64).to_bits(),);
}

#[test]
fn widened_neural_values_are_preserved_exactly() {
    let logit = f64::from(0.123_f32);
    let score = f64::from(0.875_f32);

    let original = PredictionRecord::new(logit, score, 1).unwrap();

    let recovered = PredictionRecord::from_bytes(original.to_bytes()).unwrap();

    assert_eq!(recovered.logit().to_bits(), logit.to_bits(),);

    assert_eq!(recovered.score().to_bits(), score.to_bits(),);
}

#[test]
fn nonfinite_logits_are_rejected() {
    for logit in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(PredictionRecord::new(logit, 0.5, 1,).is_err());
    }
}

#[test]
fn invalid_scores_are_rejected() {
    for score in [-0.1, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(PredictionRecord::new(0.0, score, 0,).is_err());
    }
}

#[test]
fn score_domain_endpoints_are_accepted() {
    assert!(PredictionRecord::new(-1000.0, 0.0, 0,).is_ok());

    assert!(PredictionRecord::new(1000.0, 1.0, 1,).is_ok());
}

#[test]
fn invalid_class_identifiers_are_rejected() {
    for class in [2, 3, 127, 255] {
        assert!(PredictionRecord::new(0.0, 0.5, class,).is_err());
    }
}

#[test]
fn every_truncated_prediction_prefix_is_rejected() {
    let bytes = PredictionRecord::new(0.0, 0.5, 1).unwrap().to_bytes();

    for length in 0..RESPONSE_RECORD_BYTES {
        assert!(matches!(
            PredictionRecord::read(&mut Cursor::new(&bytes[..length]),),
            Err(ParityError::Truncated(_)),
        ));
    }
}
