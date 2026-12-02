//! End-to-end parity application regression tests.
//!
//! Synthetic fixtures exercise the transport and native
//! execution independently of the research dataset.
//!
//! The optional deployment smoke test loads all ten migrated
//! research artifacts using their trusted file digests.

use std::env;
use std::fs;
use std::io::{Cursor, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

use aivora_inference::cnn::{CnnParameterArrays, SiameseCnn};

use aivora_inference::logistic::LogisticRegression;

use aivora_inference::{
    ArtifactLimits, ExperimentId, InferenceModel, RepresentationKind,
};

use aivora_representation::vocabulary::Vocabulary;

use aivora_parity::{
    HEADER_BYTES, Header, ParityError, ParitySession, PredictionRecord,
    RESPONSE_RECORD_BYTES, parse_sha256,
};

const SEQUENCE_LENGTH: usize = 1024;
const WINDOW_COUNT: usize = 1022;

static DIRECTORY_COUNTER: AtomicU64 = AtomicU64::new(0);

struct TempDirectory {
    path: PathBuf,
}

impl TempDirectory {
    fn new() -> Self {
        for _ in 0..100 {
            let counter = DIRECTORY_COUNTER.fetch_add(1, Ordering::Relaxed);

            let name =
                format!("aivora-parity-{}-{counter}", std::process::id(),);

            let path = env::temp_dir().join(name);

            match fs::create_dir(&path) {
                Ok(()) => return Self { path },

                Err(error)
                    if error.kind() == std::io::ErrorKind::AlreadyExists =>
                {
                    continue;
                }

                Err(error) => {
                    panic!("Cannot create test directory: {error}");
                }
            }
        }

        panic!("Cannot allocate unique test directory");
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn logistic_model(experiment: ExperimentId, threshold: f64) -> InferenceModel {
    let mut weights = [0.0_f64; 11];

    weights[0] = 2.0;

    LogisticRegression::<11>::try_new(experiment, weights, -1.0, threshold)
        .unwrap()
        .into()
}

fn logistic_session() -> ParitySession {
    ParitySession::from_model(logistic_model(ExperimentId::E01, 0.5), None)
        .unwrap()
}

fn cnn_session() -> ParitySession {
    let vocabulary = Vocabulary::empty();

    let model = SiameseCnn::try_new(
        CnnParameterArrays::zeros(),
        *vocabulary.digest(),
        0.5,
    )
    .unwrap();

    ParitySession::from_model(model.into(), Some(vocabulary)).unwrap()
}

fn numerical_request(experiment: ExperimentId, rows: &[Vec<f64>]) -> Vec<u8> {
    let mut request = Header::new(experiment, rows.len() as u32)
        .unwrap()
        .encode_request()
        .unwrap()
        .to_vec();

    for row in rows {
        for value in row {
            request.extend_from_slice(&value.to_le_bytes());
        }
    }

    request
}

fn synthetic_sequence(
    count: u32,
) -> ([u8; SEQUENCE_LENGTH], [u8; WINDOW_COUNT]) {
    let retained = (count as usize).min(SEQUENCE_LENGTH);

    let mut ids = [0_u8; SEQUENCE_LENGTH];

    // UNK is a valid token even when the vocabulary has
    // no learned entries.
    ids[..retained].fill(1);

    let mut mask = [0_u8; WINDOW_COUNT];

    // Independent fixture construction based on the
    // documented padding and truncation contract.
    for (start, value) in mask.iter_mut().enumerate() {
        let inside_sequence = start + 2 < retained;

        let crosses_seam =
            count as usize > SEQUENCE_LENGTH && (start == 510 || start == 511);

        *value = u8::from(inside_sequence && !crosses_seam);
    }

    (ids, mask)
}

fn cnn_request(first_count: u32, second_count: u32) -> Vec<u8> {
    let mut request = Header::new(ExperimentId::E10, 1)
        .unwrap()
        .encode_request()
        .unwrap()
        .to_vec();

    let (first_ids, first_mask) = synthetic_sequence(first_count);

    let (second_ids, second_mask) = synthetic_sequence(second_count);

    request.extend_from_slice(&first_count.to_le_bytes());

    request.extend_from_slice(&second_count.to_le_bytes());

    request.extend_from_slice(&first_ids);
    request.extend_from_slice(&second_ids);

    request.extend_from_slice(&first_mask);
    request.extend_from_slice(&second_mask);

    request
}

fn execute(
    session: &ParitySession,
    request: &[u8],
) -> Result<Vec<u8>, ParityError> {
    let mut input = Cursor::new(request);
    let mut response = Vec::new();

    session.run(&mut input, &mut response)?;

    Ok(response)
}

fn decode_response(
    response: &[u8],
    expected: ExperimentId,
) -> Vec<PredictionRecord> {
    let mut cursor = Cursor::new(response);

    let header = Header::read_response(&mut cursor).unwrap();

    assert_eq!(header.experiment(), expected,);

    assert_eq!(
        response.len(),
        HEADER_BYTES + header.rows() as usize * RESPONSE_RECORD_BYTES,
    );

    let mut records = Vec::new();

    for _ in 0..header.rows() {
        records.push(PredictionRecord::read(&mut cursor).unwrap());
    }

    assert_eq!(cursor.position(), response.len() as u64,);

    records
}

fn assert_failed_without_output(
    session: &ParitySession,
    request: &[u8],
) -> ParityError {
    let mut input = Cursor::new(request);
    let mut response = Vec::new();

    let error = session.run(&mut input, &mut response).unwrap_err();

    assert!(
        response.is_empty(),
        "Invalid requests must not emit response frames",
    );

    error
}

fn save_logistic_fixture(directory: &TempDirectory) -> (PathBuf, [u8; 32]) {
    let model = logistic_model(ExperimentId::E01, 0.5);

    let artifact = model.to_artifact(ArtifactLimits::default()).unwrap();

    let path = directory.path().join("E01.bin");

    artifact.save_new(&path).unwrap();

    (path, artifact.file_digest())
}

fn digest_hex(digest: &[u8; 32]) -> String {
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

// ============================================================
// Numerical Execution
// ============================================================

#[test]
fn logistic_fixture_matches_analytical_prediction() {
    let session = logistic_session();

    let mut row = vec![0.0; 11];

    row[0] = 1.0;

    let request = numerical_request(ExperimentId::E01, &[row]);

    let response = execute(&session, &request).unwrap();

    let records = decode_response(&response, ExperimentId::E01);

    assert_eq!(records.len(), 1);

    let record = records[0];

    assert_eq!(record.logit(), 1.0);

    assert!((record.score() - 0.731_058_578_630_004_9).abs() <= 1e-12,);

    assert_eq!(record.class(), 1);
}

#[test]
fn request_row_order_is_preserved() {
    let session = logistic_session();

    let first = vec![0.0; 11];

    let mut second = first.clone();
    second[0] = 0.5;

    let mut third = first.clone();
    third[0] = 1.0;

    let request = numerical_request(ExperimentId::E01, &[first, second, third]);

    let records = decode_response(
        &execute(&session, &request).unwrap(),
        ExperimentId::E01,
    );

    assert_eq!(records.len(), 3);

    assert_eq!(records[0].logit(), -1.0);
    assert_eq!(records[1].logit(), 0.0);
    assert_eq!(records[2].logit(), 1.0);

    assert_eq!(records[0].class(), 0);
    assert_eq!(records[1].class(), 1);
    assert_eq!(records[2].class(), 1);
}

#[test]
fn threshold_equality_is_positive() {
    let session = logistic_session();

    let request = numerical_request(ExperimentId::E01, &[vec![0.5; 11]]);

    let records = decode_response(
        &execute(&session, &request).unwrap(),
        ExperimentId::E01,
    );

    assert_eq!(records[0].logit(), 0.0);
    assert_eq!(records[0].score(), 0.5);
    assert_eq!(records[0].class(), 1);
}

#[test]
fn structural_model_uses_structural_identity() {
    let session =
        ParitySession::from_model(logistic_model(ExperimentId::E04, 0.5), None)
            .unwrap();

    let request = numerical_request(ExperimentId::E04, &[vec![0.5; 11]]);

    let records = decode_response(
        &execute(&session, &request).unwrap(),
        ExperimentId::E04,
    );

    assert_eq!(records[0].score(), 0.5);
}

#[test]
fn hybrid_model_consumes_all_twenty_two_features() {
    let mut weights = [0.0; 22];

    weights[21] = 3.0;

    let model = LogisticRegression::<22>::try_new(
        ExperimentId::E07,
        weights,
        -1.0,
        0.5,
    )
    .unwrap();

    let session = ParitySession::from_model(model.into(), None).unwrap();

    let mut row = vec![0.0; 22];

    row[21] = 1.0;

    let request = numerical_request(ExperimentId::E07, &[row]);

    let records = decode_response(
        &execute(&session, &request).unwrap(),
        ExperimentId::E07,
    );

    assert_eq!(records[0].logit(), 2.0);
}

#[test]
fn experiment_substitution_is_rejected() {
    let session = logistic_session();

    let request = numerical_request(ExperimentId::E04, &[vec![0.5; 11]]);

    let error = assert_failed_without_output(&session, &request);

    assert!(matches!(error, ParityError::ExperimentMismatch { .. },));
}

#[test]
fn nonfinite_features_fail_at_the_correct_row() {
    let session = logistic_session();

    let valid = vec![0.0; 11];

    let mut invalid = valid.clone();
    invalid[5] = f64::NAN;

    let request = numerical_request(ExperimentId::E01, &[valid, invalid]);

    let error = assert_failed_without_output(&session, &request);

    match error {
        ParityError::Row { index, source } => {
            assert_eq!(index, 1);

            assert_eq!(source.code(), "PARITY_INFERENCE",);
        }

        _ => panic!("Expected row-level inference failure"),
    }
}

#[test]
fn out_of_domain_features_are_rejected() {
    let session = logistic_session();

    for value in [-0.001, 1.001, f64::INFINITY] {
        let mut row = vec![0.0; 11];

        row[3] = value;

        let request = numerical_request(ExperimentId::E01, &[row]);

        assert_failed_without_output(&session, &request);
    }
}

#[test]
fn truncated_numerical_record_is_rejected() {
    let session = logistic_session();

    let mut request = numerical_request(ExperimentId::E01, &[vec![0.0; 11]]);

    request.pop();

    let error = assert_failed_without_output(&session, &request);

    match error {
        ParityError::Row { index, source } => {
            assert_eq!(index, 0);

            assert_eq!(source.code(), "PARITY_TRUNCATED",);
        }

        _ => panic!("Expected truncated row"),
    }
}

#[test]
fn trailing_request_data_is_rejected() {
    let session = logistic_session();

    let mut request = numerical_request(ExperimentId::E01, &[vec![0.0; 11]]);

    request.push(0);

    let error = assert_failed_without_output(&session, &request);

    assert!(matches!(error, ParityError::TrailingData,));
}

#[test]
fn repeated_requests_are_bytewise_deterministic() {
    let session = logistic_session();

    let request = numerical_request(ExperimentId::E01, &[vec![0.75; 11]]);

    let first = execute(&session, &request).unwrap();

    let second = execute(&session, &request).unwrap();

    assert_eq!(first, second);
}

// ============================================================
// CNN Execution
// ============================================================

#[test]
fn cnn_wire_record_size_is_exact() {
    let request = cnn_request(5, 7);

    assert_eq!(request.len(), HEADER_BYTES + 4100,);
}

#[test]
fn zero_cnn_preserves_expected_prediction() {
    let session = cnn_session();

    let request = cnn_request(5, 7);

    let records = decode_response(
        &execute(&session, &request).unwrap(),
        ExperimentId::E10,
    );

    assert_eq!(records[0].logit(), 0.0);
    assert_eq!(records[0].score(), 0.5);
    assert_eq!(records[0].class(), 1);
}

#[test]
fn cnn_accepts_short_sequences_without_valid_windows() {
    let session = cnn_session();

    for (first, second) in [(0, 0), (1, 2), (2, 3)] {
        let request = cnn_request(first, second);

        assert!(execute(&session, &request,).is_ok());
    }
}

#[test]
fn cnn_accepts_truncated_sequences_with_canonical_masks() {
    let session = cnn_session();

    let request = cnn_request(1025, 2048);

    assert!(execute(&session, &request,).is_ok());
}

#[test]
fn full_length_sequences_are_not_treated_as_truncated() {
    let session = cnn_session();

    let request = cnn_request(1024, 1024);

    assert!(execute(&session, &request,).is_ok());
}

#[test]
fn cnn_rejects_reference_masks_that_hide_valid_windows() {
    let session = cnn_session();

    let mut request = cnn_request(5, 7);

    let first_mask_offset = HEADER_BYTES + 8 + 2 * SEQUENCE_LENGTH;

    request[first_mask_offset] = 0;

    let error = assert_failed_without_output(&session, &request);

    match error {
        ParityError::Row { source, .. } => {
            assert!(matches!(
                *source,
                ParityError::MaskMismatch {
                    sequence: 'A',
                    window: 0,
                    expected: 1,
                    actual: 0,
                },
            ));
        }

        _ => panic!("Expected canonical mask failure"),
    }
}

#[test]
fn cnn_rejects_windows_crossing_truncation_seam() {
    let session = cnn_session();

    let mut request = cnn_request(1025, 5);

    let first_mask_offset = HEADER_BYTES + 8 + 2 * SEQUENCE_LENGTH;

    request[first_mask_offset + 510] = 1;

    assert_failed_without_output(&session, &request);
}

#[test]
fn cnn_rejects_nonbinary_reference_masks() {
    let session = cnn_session();

    let mut request = cnn_request(5, 7);

    let first_mask_offset = HEADER_BYTES + 8 + 2 * SEQUENCE_LENGTH;

    request[first_mask_offset] = 2;

    assert_failed_without_output(&session, &request);
}

#[test]
fn cnn_rejects_out_of_range_token_identifiers() {
    let session = cnn_session();

    let mut request = cnn_request(5, 7);

    request[HEADER_BYTES + 8] = 128;

    assert_failed_without_output(&session, &request);
}

#[test]
fn cnn_rejects_inconsistent_original_token_count() {
    let session = cnn_session();

    let mut request = cnn_request(5, 7);

    request[HEADER_BYTES..HEADER_BYTES + 4]
        .copy_from_slice(&3_u32.to_le_bytes());

    assert_failed_without_output(&session, &request);
}

#[test]
fn cnn_rejects_excessive_original_token_count() {
    let session = cnn_session();

    let mut request = cnn_request(5, 7);

    request[HEADER_BYTES..HEADER_BYTES + 4]
        .copy_from_slice(&65_537_u32.to_le_bytes());

    assert_failed_without_output(&session, &request);
}

#[test]
fn truncated_cnn_record_is_rejected() {
    let session = cnn_session();

    let mut request = cnn_request(5, 7);

    request.pop();

    assert_failed_without_output(&session, &request);
}

// ============================================================
// Artifact and Vocabulary Integrity
// ============================================================

#[test]
fn model_loading_requires_the_trusted_file_digest() {
    let directory = TempDirectory::new();

    let (path, digest) = save_logistic_fixture(&directory);

    let session =
        ParitySession::load(&path, &digest, ExperimentId::E01, None).unwrap();

    assert_eq!(session.experiment(), ExperimentId::E01,);

    let mut incorrect = digest;

    incorrect[0] ^= 1;

    assert!(
        ParitySession::load(&path, &incorrect, ExperimentId::E01, None,)
            .is_err()
    );
}

#[test]
fn verified_model_still_requires_correct_experiment() {
    let directory = TempDirectory::new();

    let (path, digest) = save_logistic_fixture(&directory);

    let result = ParitySession::load(&path, &digest, ExperimentId::E04, None);

    assert!(matches!(
        result,
        Err(ParityError::ExperimentMismatch { .. }),
    ));
}

#[test]
fn corrupted_artifact_is_rejected() {
    let directory = TempDirectory::new();

    let (path, digest) = save_logistic_fixture(&directory);

    let mut bytes = fs::read(&path).unwrap();

    bytes[128] ^= 1;

    fs::write(&path, bytes).unwrap();

    assert!(
        ParitySession::load(&path, &digest, ExperimentId::E01, None,).is_err()
    );
}

#[test]
fn handcrafted_models_reject_unexpected_vocabulary() {
    let model = logistic_model(ExperimentId::E01, 0.5);

    let result = ParitySession::from_model(model, Some(Vocabulary::empty()));

    assert!(matches!(result, Err(ParityError::UnexpectedVocabulary),));
}

#[test]
fn cnn_requires_a_vocabulary() {
    let vocabulary = Vocabulary::empty();

    let model = SiameseCnn::try_new(
        CnnParameterArrays::zeros(),
        *vocabulary.digest(),
        0.5,
    )
    .unwrap();

    let result = ParitySession::from_model(model.into(), None);

    assert!(matches!(result, Err(ParityError::MissingVocabulary),));
}

#[test]
fn cnn_rejects_mismatched_vocabulary_digest() {
    let vocabulary = Vocabulary::empty();

    let mut digest = *vocabulary.digest();

    digest[0] ^= 1;

    let model =
        SiameseCnn::try_new(CnnParameterArrays::zeros(), digest, 0.5).unwrap();

    let result = ParitySession::from_model(model.into(), Some(vocabulary));

    assert!(matches!(result, Err(ParityError::VocabularyMismatch),));
}

// ============================================================
// Executable Integration
// ============================================================

#[test]
fn executable_processes_a_binary_request() {
    let directory = TempDirectory::new();

    let (path, digest) = save_logistic_fixture(&directory);

    let request = numerical_request(ExperimentId::E01, &[vec![0.5; 11]]);

    let mut child = Command::new(env!("CARGO_BIN_EXE_aivora-parity"))
        .arg(&path)
        .arg(digest_hex(&digest))
        .arg("E01")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();

    {
        let mut stdin = child.stdin.take().unwrap();

        stdin.write_all(&request).unwrap();
    }

    let output = child.wait_with_output().unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr),
    );

    assert!(output.stderr.is_empty());

    let records = decode_response(&output.stdout, ExperimentId::E01);

    assert_eq!(records[0].logit(), 0.0);
    assert_eq!(records[0].score(), 0.5);
    assert_eq!(records[0].class(), 1);
}

#[test]
fn executable_failure_keeps_stdout_empty() {
    let directory = TempDirectory::new();

    let (path, digest) = save_logistic_fixture(&directory);

    let output = Command::new(env!("CARGO_BIN_EXE_aivora-parity"))
        .arg(&path)
        .arg(digest_hex(&digest))
        .arg("E01")
        .stdin(Stdio::null())
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(1),);

    assert!(output.stdout.is_empty());

    assert!(
        String::from_utf8_lossy(&output.stderr).contains("PARITY_TRUNCATED"),
    );
}

#[test]
fn executable_rejects_invalid_arguments() {
    let output = Command::new(env!("CARGO_BIN_EXE_aivora-parity"))
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(2),);

    assert!(output.stdout.is_empty());

    assert!(String::from_utf8_lossy(&output.stderr).contains("PARITY_USAGE"),);
}

// ============================================================
// Real Deployment Smoke Test
// ============================================================

#[test]
#[ignore = "Requires AIVORA_CANONICAL_DEPLOYMENT"]
fn canonical_deployment_loads_and_executes_all_ten_models() {
    let directory =
        PathBuf::from(env::var_os("AIVORA_CANONICAL_DEPLOYMENT").expect(
            "Set AIVORA_CANONICAL_DEPLOYMENT \
             to the canonical deployment directory",
        ));

    let checksum_path = directory.join("artifacts.sha256");

    let checksums = fs::read_to_string(checksum_path).unwrap();

    let vocabulary = directory.join("vocabulary.json");

    for (index, experiment) in ExperimentId::ALL.iter().copied().enumerate() {
        let filename = format!("E{:02}.bin", index + 1,);

        let digest_text = checksums
            .lines()
            .find_map(|line| {
                let mut fields = line.split_whitespace();

                let digest = fields.next()?;

                let name = fields.next()?.trim_start_matches('*');

                if name == filename.as_str() {
                    Some(digest)
                } else {
                    None
                }
            })
            .unwrap_or_else(|| panic!("Missing checksum for {filename}"));

        let digest = parse_sha256(digest_text).unwrap();

        let vocabulary_path = if experiment == ExperimentId::E10 {
            Some(vocabulary.as_path())
        } else {
            None
        };

        let session = ParitySession::load(
            directory.join(&filename),
            &digest,
            experiment,
            vocabulary_path,
        )
        .unwrap_or_else(|error| panic!("Cannot load {filename}: {error}"));

        let request = if experiment == ExperimentId::E10 {
            cnn_request(5, 7)
        } else {
            let count =
                if experiment.representation() == RepresentationKind::Hybrid {
                    22
                } else {
                    11
                };

            numerical_request(experiment, &[vec![0.5; count]])
        };

        let response = execute(&session, &request).unwrap_or_else(|error| {
            panic!("Cannot execute {filename}: {error}")
        });

        let records = decode_response(&response, experiment);

        assert_eq!(records.len(), 1);

        let prediction = records[0];

        assert!(prediction.logit().is_finite());

        assert!((0.0..=1.0).contains(&prediction.score(),));

        assert_eq!(
            prediction.class(),
            u8::from(prediction.score() >= session.threshold(),),
        );

        println!(
            "{filename}: PASS | logit={} \
             score={} class={}",
            prediction.logit(),
            prediction.score(),
            prediction.class(),
        );
    }
}
