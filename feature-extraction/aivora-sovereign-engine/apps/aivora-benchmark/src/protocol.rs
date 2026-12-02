//! Version-one scientific NDJSON wire contract.
//!
//! This module implements the native request, response, readiness,
//! and timing schemas shared with the external scientific
//! orchestration framework.
//!
//! # Framing
//!
//! A record consists of one UTF-8 JSON object followed by exactly
//! one newline delimiter.
//!
//! The complete encoded record, including its delimiter, must
//! not exceed the canonical transport size limit.
//!
//! # Correlation
//!
//! Pair identities and run identifiers are validated before any
//! recoverable request failure can be constructed.
//!
//! # Scientific Isolation
//!
//! Training requests are accepted only for warmup run r00.
//!
//! Primary validation requests are accepted only for measured
//! repetitions r01, r02, and r03.
//!
//! Test and sensitivity partitions are not accepted by this
//! integration contract.
//!
//! Dataset membership and provenance remain the responsibility
//! of the scientific orchestrator.
//!
//! # Numerical Preservation
//!
//! Successful responses preserve native logits, scores,
//! classification thresholds, and binary decisions.
//!
//! Error responses contain explicit null prediction fields.
//!
//! Native timing measurements are validated without adjustment
//! or reconstruction.

use std::fmt;

use serde::{Deserialize, Serialize};

use aivora_engine::{
    ArtifactDigest, EngineOutput, ExecutionStage, ExperimentId,
    MAX_SOURCE_BYTES, SourcePair, TimingReport, format_sha256,
};

use crate::error::{BenchmarkError, BenchmarkResult, RequestError};

// ================================================================
// Canonical Protocol Constants
// ================================================================

/// Supported NDJSON schema version.
pub const SCHEMA_VERSION: u64 = 1;

/// Maximum encoded record size, including the newline delimiter.
pub const MAX_RECORD_BYTES: usize = 1024 * 1024;

/// Required length of a lowercase hexadecimal pair identity.
pub const PAIR_HASH_LENGTH: usize = 64;

/// Required length of a canonical run identifier.
pub const RUN_ID_LENGTH: usize = 3;

/// Authorized training-only warmup partition.
pub const WARMUP_SPLIT: &str = "primary_train";

/// Authorized measured validation partition.
pub const VALIDATION_SPLIT: &str = "primary_validation";

/// Canonical warmup run identity.
pub const WARMUP_RUN_ID: &str = "r00";

/// Canonical measured repetition identities.
pub const VALIDATION_RUN_IDS: [&str; 3] = ["r01", "r02", "r03"];

// ================================================================
// Experimental Wire Identity
// ================================================================

/// Returns the exact canonical experiment identifier.
#[must_use]
pub const fn experiment_name(experiment: ExperimentId) -> &'static str {
    match experiment {
        ExperimentId::E01 => "E01",
        ExperimentId::E02 => "E02",
        ExperimentId::E03 => "E03",
        ExperimentId::E04 => "E04",
        ExperimentId::E05 => "E05",
        ExperimentId::E06 => "E06",
        ExperimentId::E07 => "E07",
        ExperimentId::E08 => "E08",
        ExperimentId::E09 => "E09",
        ExperimentId::E10 => "E10",
    }
}

// ================================================================
// Correlation Identity Validation
// ================================================================

/// Returns whether a pair identity has canonical wire syntax.
///
/// Pair identities consist of exactly 64 lowercase ASCII
/// hexadecimal characters.
///
/// This function does not establish dataset provenance.
#[must_use]
pub fn valid_pair_hash(value: &str) -> bool {
    value.len() == PAIR_HASH_LENGTH
        && value.bytes().all(|byte| {
            matches!(
                byte,
                b'0'..=b'9' | b'a'..=b'f'
            )
        })
}

/// Returns whether a run identity has canonical wire syntax.
///
/// Syntax validation is independent of the scientific partition
/// and repetition policy.
#[must_use]
pub fn valid_run_id(value: &str) -> bool {
    let bytes = value.as_bytes();

    bytes.len() == RUN_ID_LENGTH
        && bytes[0] == b'r'
        && bytes[1].is_ascii_digit()
        && bytes[2].is_ascii_digit()
}

// ================================================================
// Private Request Wire Representation
// ================================================================

/// Exact required fields of an incoming request.
///
/// Derived struct deserialization rejects duplicate known fields
/// and missing mandatory fields.
///
/// Unknown fields are rejected explicitly.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct WireRequest {
    schema_version: u64,
    pair_hash: String,
    split: String,
    run_id: String,
    code1: String,
    code2: String,
}

// ================================================================
// Correlated Native Request
// ================================================================

/// Decoded request with validated correlation identity.
///
/// Construction requires successful frame decoding and canonical
/// pair and run identities.
///
/// Scientific request policy must additionally be validated
/// before native predictive execution.
///
/// Source buffers are owned by the decoded request and borrowed
/// by the native engine for the duration of execution.
pub struct Request {
    wire: WireRequest,
}

impl Request {
    /// Decodes exactly one complete NDJSON request.
    ///
    /// The input must include its terminating newline.
    ///
    /// # Errors
    ///
    /// Returns a fatal benchmark error when:
    ///
    /// - The encoded record exceeds the size limit.
    /// - The newline delimiter is missing or duplicated.
    /// - The payload is not a JSON object.
    /// - JSON decoding or schema validation fails.
    /// - Correlation identities are invalid.
    ///
    /// Scientific partition and source policy is evaluated
    /// separately through [`Self::validate_policy`].
    pub fn decode(record: &[u8]) -> BenchmarkResult<Self> {
        if record.len() > MAX_RECORD_BYTES {
            return Err(BenchmarkError::FrameTooLarge {
                maximum_bytes: MAX_RECORD_BYTES,
            });
        }

        let payload = record
            .strip_suffix(b"\n")
            .ok_or(BenchmarkError::InvalidFrame("missing NDJSON delimiter"))?;

        if payload.contains(&b'\n') {
            return Err(BenchmarkError::InvalidFrame(
                "unexpected additional newline delimiter",
            ));
        }

        // Serde struct deserialization may also accept a sequence.
        // The scientific contract requires a JSON object.
        let first = payload
            .iter()
            .copied()
            .find(|byte| !byte.is_ascii_whitespace());

        if first != Some(b'{') {
            return Err(BenchmarkError::InvalidFrame(
                "request must be a JSON object",
            ));
        }

        let wire: WireRequest = serde_json::from_slice(payload)
            .map_err(BenchmarkError::JsonDecode)?;

        if !valid_pair_hash(&wire.pair_hash) {
            return Err(BenchmarkError::InvalidFrame(
                "invalid pair correlation identity",
            ));
        }

        if !valid_run_id(&wire.run_id) {
            return Err(BenchmarkError::InvalidFrame(
                "invalid run correlation identity",
            ));
        }

        Ok(Self { wire })
    }

    /// Returns the decoded schema version.
    #[must_use]
    pub const fn schema_version(&self) -> u64 {
        self.wire.schema_version
    }

    /// Borrows the validated pair correlation identity.
    #[must_use]
    pub fn pair_hash(&self) -> &str {
        &self.wire.pair_hash
    }

    /// Borrows the declared dataset partition.
    #[must_use]
    pub fn split(&self) -> &str {
        &self.wire.split
    }

    /// Borrows the validated run correlation identity.
    #[must_use]
    pub fn run_id(&self) -> &str {
        &self.wire.run_id
    }

    /// Borrows the first decoded source fragment.
    #[must_use]
    pub fn code1(&self) -> &str {
        &self.wire.code1
    }

    /// Borrows the second decoded source fragment.
    #[must_use]
    pub fn code2(&self) -> &str {
        &self.wire.code2
    }

    /// Returns the native borrowed source-pair view.
    ///
    /// No additional source copies or allocations are performed.
    ///
    /// Canonical engine validation remains mandatory.
    #[must_use]
    pub fn source_pair(&self) -> SourcePair<'_> {
        SourcePair::from_text(self.code1(), self.code2())
    }

    /// Returns whether the request declares the warmup run.
    ///
    /// This operation does not replace complete policy validation.
    #[must_use]
    pub fn is_warmup(&self) -> bool {
        self.split() == WARMUP_SPLIT && self.run_id() == WARMUP_RUN_ID
    }

    /// Validates the scientific request policy.
    ///
    /// Successful validation establishes the supported schema,
    /// declared partition, repetition identity, and source-size
    /// requirements.
    ///
    /// Empty sources are rejected by the scientific protocol,
    /// independently of lower-level engine acceptance.
    ///
    /// # Errors
    ///
    /// Returns a recoverable request error. Correlation identities
    /// have already been established during decoding.
    pub fn validate_policy(&self) -> Result<(), RequestError> {
        if self.schema_version() != SCHEMA_VERSION {
            return Err(RequestError::InvalidRequest);
        }

        match self.split() {
            WARMUP_SPLIT => {
                if self.run_id() != WARMUP_RUN_ID {
                    return Err(RequestError::InvalidRunId);
                }
            }

            VALIDATION_SPLIT => {
                if !VALIDATION_RUN_IDS.contains(&self.run_id()) {
                    return Err(RequestError::InvalidRunId);
                }
            }

            _ => {
                return Err(RequestError::ForbiddenSplit);
            }
        }

        for source in [self.code1(), self.code2()] {
            if source.is_empty() {
                return Err(RequestError::EmptySource);
            }

            if source.len() > MAX_SOURCE_BYTES {
                return Err(RequestError::SourceValidation);
            }
        }

        Ok(())
    }
}

impl fmt::Debug for Request {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Request")
            .field("schema_version", &self.schema_version())
            .field("pair_hash", &self.pair_hash())
            .field("run_id", &self.run_id())
            .field("code1_bytes", &self.code1().len())
            .field("code2_bytes", &self.code2().len())
            .finish()
    }
}

// ================================================================
// Native Timing Wire Representation
// ================================================================

/// Validated nonnegative native timing measurements.
///
/// Individual stages are optional because an operational
/// failure may terminate execution before all stages are reached.
///
/// Unreached stages are omitted from serialized error responses.
///
/// The total duration is always present and is independently
/// measured.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Timings {
    #[serde(skip_serializing_if = "Option::is_none")]
    validate: Option<u128>,

    #[serde(skip_serializing_if = "Option::is_none")]
    represent: Option<u128>,

    #[serde(skip_serializing_if = "Option::is_none")]
    infer: Option<u128>,

    total: u128,
}

impl Timings {
    /// Constructs a validated timing record.
    ///
    /// Reached stages must form a contiguous prefix of the
    /// canonical execution pipeline.
    ///
    /// The observed total must be at least the sum of all
    /// individually observed stages.
    ///
    /// # Errors
    ///
    /// Returns an invalid-timing error when stage order, integer
    /// arithmetic, or total-duration consistency is invalid.
    pub fn try_new(
        validate: Option<u128>,
        represent: Option<u128>,
        infer: Option<u128>,
        total: u128,
    ) -> BenchmarkResult<Self> {
        if represent.is_some() && validate.is_none() {
            return Err(BenchmarkError::InvalidTiming(
                "representation reached before validation",
            ));
        }

        if infer.is_some() && represent.is_none() {
            return Err(BenchmarkError::InvalidTiming(
                "inference reached before representation",
            ));
        }

        let stage_sum = [validate, represent, infer]
            .into_iter()
            .flatten()
            .try_fold(0_u128, u128::checked_add)
            .ok_or(BenchmarkError::InvalidTiming(
                "stage duration sum exceeds integer range",
            ))?;

        if total < stage_sum {
            return Err(BenchmarkError::InvalidTiming(
                "observed total is below the stage sum",
            ));
        }

        Ok(Self {
            validate,
            represent,
            infer,
            total,
        })
    }

    /// Converts the canonical engine timing report to wire names.
    ///
    /// No observed duration is rounded, increased, or otherwise
    /// modified.
    ///
    /// # Errors
    ///
    /// Returns an invalid-timing error when the original report
    /// violates the scientific timing contract.
    pub fn from_report(report: &TimingReport) -> BenchmarkResult<Self> {
        Self::try_new(
            report.elapsed_ns(ExecutionStage::Validation),
            report.elapsed_ns(ExecutionStage::Representation),
            report.elapsed_ns(ExecutionStage::Inference),
            report.total_ns(),
        )
    }

    /// Constructs a timing record containing only a measured total.
    ///
    /// This is intended for requests rejected before entering the
    /// native engine pipeline.
    ///
    /// The supplied duration must be an actual observed duration,
    /// not a fabricated replacement for unavailable measurements.
    #[must_use]
    pub const fn total_only(total: u128) -> Self {
        Self {
            validate: None,
            represent: None,
            infer: None,
            total,
        }
    }

    /// Returns whether all predictive stages were reached.
    #[must_use]
    pub const fn is_complete(self) -> bool {
        self.validate.is_some()
            && self.represent.is_some()
            && self.infer.is_some()
    }

    /// Returns the native validation duration.
    #[must_use]
    pub const fn validate_ns(self) -> Option<u128> {
        self.validate
    }

    /// Returns the representation construction duration.
    #[must_use]
    pub const fn represent_ns(self) -> Option<u128> {
        self.represent
    }

    /// Returns the native inference duration.
    #[must_use]
    pub const fn infer_ns(self) -> Option<u128> {
        self.infer
    }

    /// Returns the independently measured total duration.
    #[must_use]
    pub const fn total_ns(self) -> u128 {
        self.total
    }
}

// ================================================================
// Correlated Prediction Response
// ================================================================

/// Exact version-one scientific prediction response.
///
/// All eleven top-level fields are serialized.
///
/// Error responses retain explicit null values for prediction
/// fields. They are not represented as negative predictions.
///
/// Correlation identities borrow the originating request.
#[derive(Debug, Serialize)]
pub struct Response<'a> {
    schema_version: u64,
    experiment_id: &'static str,
    pair_hash: &'a str,
    run_id: &'a str,
    status: &'static str,
    logit: Option<f64>,
    score: Option<f64>,
    threshold: Option<f64>,
    y_pred: Option<u8>,
    error_code: Option<&'static str>,
    timings_ns: Timings,
}

impl<'a> Response<'a> {
    /// Constructs a successful native prediction response.
    ///
    /// The original native prediction is preserved.
    ///
    /// The expected experiment and classification threshold must
    /// originate from the initialized, verified worker.
    ///
    /// # Errors
    ///
    /// Returns a fatal response error when the request policy,
    /// experiment identity, numerical output, classification,
    /// or timing report violates the protocol.
    pub fn success(
        request: &'a Request,
        experiment: ExperimentId,
        expected_threshold: f64,
        output: EngineOutput,
        timings: Timings,
    ) -> BenchmarkResult<Self> {
        if request.validate_policy().is_err() {
            return Err(BenchmarkError::InvalidResponse(
                "successful response for rejected request",
            ));
        }

        if output.experiment() != experiment {
            return Err(BenchmarkError::InvalidResponse(
                "native output experiment mismatch",
            ));
        }

        if !timings.is_complete() {
            return Err(BenchmarkError::InvalidResponse(
                "successful response has incomplete timings",
            ));
        }

        let logit = output.logit();
        let score = output.score_value();
        let threshold = output.threshold_value();
        let class = output.class_id();

        validate_prediction(
            logit,
            score,
            threshold,
            class,
            expected_threshold,
        )?;

        Ok(Self {
            schema_version: SCHEMA_VERSION,
            experiment_id: experiment_name(experiment),
            pair_hash: request.pair_hash(),
            run_id: request.run_id(),
            status: "ok",
            logit: Some(logit),
            score: Some(score),
            threshold: Some(threshold),
            y_pred: Some(class),
            error_code: None,
            timings_ns: timings,
        })
    }

    /// Constructs a correlated operational failure response.
    ///
    /// All predictive numerical fields are explicitly absent.
    ///
    /// Correlation identities are preserved exactly.
    #[must_use]
    pub fn failure(
        request: &'a Request,
        experiment: ExperimentId,
        error: RequestError,
        timings: Timings,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            experiment_id: experiment_name(experiment),
            pair_hash: request.pair_hash(),
            run_id: request.run_id(),
            status: "error",
            logit: None,
            score: None,
            threshold: None,
            y_pred: None,
            error_code: Some(error.code()),
            timings_ns: timings,
        }
    }

    /// Returns whether the response represents a prediction.
    #[must_use]
    pub fn is_success(&self) -> bool {
        self.status == "ok"
    }

    /// Borrows the response pair correlation identity.
    #[must_use]
    pub const fn pair_hash(&self) -> &str {
        self.pair_hash
    }

    /// Borrows the response run correlation identity.
    #[must_use]
    pub const fn run_id(&self) -> &str {
        self.run_id
    }

    /// Returns the request-level diagnostic code, when present.
    #[must_use]
    pub const fn error_code(&self) -> Option<&'static str> {
        self.error_code
    }

    /// Borrows the validated native timing record.
    #[must_use]
    pub const fn timings(&self) -> &Timings {
        &self.timings_ns
    }

    /// Encodes the response as one complete NDJSON record.
    ///
    /// # Errors
    ///
    /// Returns a serialization or record-size error when the
    /// response cannot be encoded within the transport contract.
    pub fn encode(&self) -> BenchmarkResult<Vec<u8>> {
        encode_record(self)
    }
}

// ================================================================
// Native Prediction Invariants
// ================================================================

/// Validates native prediction values without modifying them.
///
/// Classification is checked against the canonical inclusive
/// decision boundary. The original native class remains the
/// value serialized in the response.
fn validate_prediction(
    logit: f64,
    score: f64,
    threshold: f64,
    class: u8,
    expected_threshold: f64,
) -> BenchmarkResult<()> {
    if !logit.is_finite() {
        return Err(BenchmarkError::InvalidResponse("nonfinite native logit"));
    }

    if !(0.0..=1.0).contains(&score) {
        return Err(BenchmarkError::InvalidResponse(
            "invalid native prediction score",
        ));
    }

    if !(0.0..=1.0).contains(&threshold) {
        return Err(BenchmarkError::InvalidResponse(
            "invalid native classification threshold",
        ));
    }

    if threshold.to_bits() != expected_threshold.to_bits() {
        return Err(BenchmarkError::InvalidResponse(
            "native threshold differs from verified worker",
        ));
    }

    if class > 1 || class != u8::from(score >= threshold) {
        return Err(BenchmarkError::InvalidResponse(
            "native class violates decision semantics",
        ));
    }

    Ok(())
}

// ================================================================
// Worker Readiness
// ================================================================

/// Independent worker initialization record.
///
/// This record contains exactly the four fields established by
/// the shared readiness contract.
///
/// Persistent execution emits the record only when the caller
/// enables the readiness handshake.
///
/// Probe execution emits it unconditionally.
///
/// Construction must follow successful model and vocabulary
/// initialization.
#[derive(Debug, Serialize)]
pub struct Ready {
    schema_version: u64,
    status: &'static str,
    experiment_id: &'static str,
    model_sha256: String,
}

impl Ready {
    /// Constructs readiness metadata from a verified worker.
    ///
    /// The supplied digest must identify the model artifact
    /// already verified by the native engine.
    #[must_use]
    pub fn new(
        experiment: ExperimentId,
        verified_digest: &ArtifactDigest,
    ) -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            status: "ready",
            experiment_id: experiment_name(experiment),
            model_sha256: format_sha256(verified_digest),
        }
    }

    /// Encodes readiness as one complete NDJSON record.
    ///
    /// # Errors
    ///
    /// Returns a serialization or record-size error when
    /// encoding fails.
    pub fn encode(&self) -> BenchmarkResult<Vec<u8>> {
        encode_record(self)
    }
}

// ================================================================
// Outgoing Record Serialization
// ================================================================

/// Encodes a trusted, internally constructed wire record.
///
/// JSON string escaping is delegated to Serde.
///
/// The complete serialized output includes exactly one final
/// newline delimiter.
fn encode_record<T>(value: &T) -> BenchmarkResult<Vec<u8>>
where
    T: Serialize + ?Sized,
{
    let mut bytes =
        serde_json::to_vec(value).map_err(BenchmarkError::JsonEncode)?;

    // Reserve one byte within the limit for the delimiter.
    if bytes.len() >= MAX_RECORD_BYTES {
        return Err(BenchmarkError::FrameTooLarge {
            maximum_bytes: MAX_RECORD_BYTES,
        });
    }

    bytes.try_reserve_exact(1)?;

    bytes.push(b'\n');

    Ok(bytes)
}

// ================================================================
// Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use serde_json::{Value, json};

    const PAIR_HASH: &str = concat!(
        "3a3436765885cdf2edc179512c22dd4c4",
        "259410f0d18f391cbc8d83a837c678e",
    );

    fn request_value() -> Value {
        json!({
            "schema_version": 1,
            "pair_hash": PAIR_HASH,
            "split": "primary_validation",
            "run_id": "r01",
            "code1": "x = 1",
            "code2": "y = 1"
        })
    }

    fn decode_value(value: &Value) -> BenchmarkResult<Request> {
        Request::decode(&encode_record(value)?)
    }

    fn fixture() -> Request {
        decode_value(&request_value()).unwrap()
    }

    // ============================================================
    // Canonical Correlation
    // ============================================================

    #[test]
    fn pair_identity_matches_reference_fixture() {
        assert_eq!(PAIR_HASH.len(), 64);
        assert!(valid_pair_hash(PAIR_HASH));
    }

    #[test]
    fn pair_identity_rejects_uppercase_hexadecimal() {
        assert!(!valid_pair_hash(&"AB".repeat(32)));
    }

    #[test]
    fn invalid_pair_identity_lengths_are_rejected() {
        for length in [0, 1, 63, 65, 128] {
            assert!(!valid_pair_hash(&"a".repeat(length)));
        }
    }

    #[test]
    fn pair_identity_rejects_invalid_characters() {
        assert!(!valid_pair_hash(&"g".repeat(64)));
        assert!(!valid_pair_hash(&"é".repeat(32)));
    }

    #[test]
    fn run_identity_syntax_is_independent_of_policy() {
        for value in ["r00", "r01", "r03", "r99"] {
            assert!(valid_run_id(value));
        }
    }

    #[test]
    fn invalid_run_identity_syntax_is_rejected() {
        for value in ["", "R01", "r1", "r001", "r-1", "r0a", "r０１", " r01"]
        {
            assert!(!valid_run_id(value));
        }
    }

    // ============================================================
    // Request Decoding
    // ============================================================

    #[test]
    fn reference_request_is_decoded() {
        let request = fixture();

        assert_eq!(request.schema_version(), 1);
        assert_eq!(request.pair_hash(), PAIR_HASH);
        assert_eq!(request.run_id(), "r01");
        assert_eq!(request.code1(), "x = 1");
        assert_eq!(request.code2(), "y = 1");
        assert!(request.validate_policy().is_ok());
    }

    #[test]
    fn missing_delimiter_is_rejected() {
        assert!(Request::decode(b"{}").is_err());
    }

    #[test]
    fn multiple_records_are_rejected() {
        let mut bytes = encode_record(&request_value()).unwrap();

        bytes.extend_from_slice(b"{}\n");

        assert!(Request::decode(&bytes).is_err());
    }

    #[test]
    fn json_arrays_are_rejected() {
        let value = json!([1, PAIR_HASH, VALIDATION_SPLIT, "r01", "x", "y"]);

        assert!(decode_value(&value).is_err());
    }

    #[test]
    fn json_scalars_are_rejected() {
        for value in [json!(null), json!(true), json!(1)] {
            assert!(decode_value(&value).is_err());
        }
    }

    #[test]
    fn missing_required_fields_are_rejected() {
        for field in [
            "schema_version",
            "pair_hash",
            "split",
            "run_id",
            "code1",
            "code2",
        ] {
            let mut value = request_value();

            value.as_object_mut().unwrap().remove(field);

            assert!(decode_value(&value).is_err());
        }
    }

    #[test]
    fn unknown_fields_are_rejected() {
        let mut value = request_value();

        value["y_true"] = json!(1);

        assert!(matches!(
            decode_value(&value),
            Err(BenchmarkError::JsonDecode(_)),
        ));
    }

    #[test]
    fn duplicate_json_fields_are_rejected() {
        let value = request_value();

        let original = serde_json::to_string(&value).unwrap();

        let duplicate = format!("{{\"schema_version\":1,{}\n", &original[1..],);

        assert!(matches!(
            Request::decode(duplicate.as_bytes()),
            Err(BenchmarkError::JsonDecode(_)),
        ));
    }

    #[test]
    fn boolean_schema_version_is_rejected() {
        let mut value = request_value();

        value["schema_version"] = json!(true);

        assert!(decode_value(&value).is_err());
    }

    #[test]
    fn floating_point_schema_version_is_rejected() {
        let mut value = request_value();

        value["schema_version"] = json!(1.0);

        assert!(decode_value(&value).is_err());
    }

    #[test]
    fn nontextual_source_is_rejected() {
        let mut value = request_value();

        value["code1"] = json!(123);

        assert!(decode_value(&value).is_err());
    }

    #[test]
    fn invalid_utf8_record_is_rejected() {
        assert!(Request::decode(&[b'{', 0xff, b'}', b'\n'],).is_err());
    }

    #[test]
    fn invalid_pair_identity_is_a_fatal_frame_error() {
        let mut value = request_value();

        value["pair_hash"] = json!("invalid");

        assert!(matches!(
            decode_value(&value),
            Err(BenchmarkError::InvalidFrame(_)),
        ));
    }

    #[test]
    fn invalid_run_syntax_is_a_fatal_frame_error() {
        let mut value = request_value();

        value["run_id"] = json!("invalid");

        assert!(matches!(
            decode_value(&value),
            Err(BenchmarkError::InvalidFrame(_)),
        ));
    }

    #[test]
    fn oversized_encoded_record_is_rejected() {
        let bytes = vec![b'x'; MAX_RECORD_BYTES + 1];

        assert!(matches!(
            Request::decode(&bytes),
            Err(BenchmarkError::FrameTooLarge { .. }),
        ));
    }

    #[test]
    fn escaped_source_newlines_are_preserved() {
        let mut value = request_value();

        value["code1"] = json!("def f():\n    return \"café\"\n");

        let bytes = encode_record(&value).unwrap();

        assert_eq!(bytes.iter().filter(|&&byte| byte == b'\n').count(), 1,);

        let request = Request::decode(&bytes).unwrap();

        assert_eq!(request.code1(), "def f():\n    return \"café\"\n",);
    }

    // ============================================================
    // Scientific Request Policy
    // ============================================================

    #[test]
    fn unsupported_version_is_recoverable() {
        let mut value = request_value();

        value["schema_version"] = json!(2);

        let request = decode_value(&value).unwrap();

        assert_eq!(
            request.validate_policy(),
            Err(RequestError::InvalidRequest),
        );
    }

    #[test]
    fn all_measured_repetitions_are_accepted() {
        for run_id in VALIDATION_RUN_IDS {
            let mut value = request_value();

            value["run_id"] = json!(run_id);

            let request = decode_value(&value).unwrap();

            assert!(request.validate_policy().is_ok());
            assert!(!request.is_warmup());
        }
    }

    #[test]
    fn training_warmup_is_accepted() {
        let mut value = request_value();

        value["split"] = json!(WARMUP_SPLIT);
        value["run_id"] = json!(WARMUP_RUN_ID);

        let request = decode_value(&value).unwrap();

        assert!(request.validate_policy().is_ok());
        assert!(request.is_warmup());
    }

    #[test]
    fn validation_rejects_warmup_run_identity() {
        let mut value = request_value();

        value["run_id"] = json!(WARMUP_RUN_ID);

        let request = decode_value(&value).unwrap();

        assert_eq!(request.validate_policy(), Err(RequestError::InvalidRunId),);
    }

    #[test]
    fn training_rejects_measured_run_identity() {
        let mut value = request_value();

        value["split"] = json!(WARMUP_SPLIT);
        value["run_id"] = json!("r01");

        let request = decode_value(&value).unwrap();

        assert_eq!(request.validate_policy(), Err(RequestError::InvalidRunId),);
    }

    #[test]
    fn unsupported_repetitions_are_rejected() {
        for run_id in ["r04", "r05", "r99"] {
            let mut value = request_value();

            value["run_id"] = json!(run_id);

            let request = decode_value(&value).unwrap();

            assert_eq!(
                request.validate_policy(),
                Err(RequestError::InvalidRunId),
            );
        }
    }

    #[test]
    fn test_and_sensitivity_partitions_remain_sealed() {
        for split in [
            "primary_test",
            "sensitivity_test",
            "sensitivity_validation",
            "sensitivity_train",
            "test",
        ] {
            let mut value = request_value();

            value["split"] = json!(split);

            let request = decode_value(&value).unwrap();

            assert_eq!(
                request.validate_policy(),
                Err(RequestError::ForbiddenSplit),
            );
        }
    }

    #[test]
    fn either_empty_source_is_rejected() {
        for field in ["code1", "code2"] {
            let mut value = request_value();

            value[field] = json!("");

            let request = decode_value(&value).unwrap();

            assert_eq!(
                request.validate_policy(),
                Err(RequestError::EmptySource),
            );
        }
    }

    #[test]
    fn source_limit_is_inclusive() {
        let mut value = request_value();

        value["code1"] = json!("x".repeat(MAX_SOURCE_BYTES));

        let request = decode_value(&value).unwrap();

        assert!(request.validate_policy().is_ok());
    }

    #[test]
    fn oversized_source_is_rejected_without_truncation() {
        let mut value = request_value();

        value["code2"] = json!("x".repeat(MAX_SOURCE_BYTES + 1));

        let request = decode_value(&value).unwrap();

        assert_eq!(
            request.validate_policy(),
            Err(RequestError::SourceValidation),
        );

        assert_eq!(request.code2().len(), MAX_SOURCE_BYTES + 1,);
    }

    #[test]
    fn unicode_source_limits_measure_encoded_bytes() {
        let mut value = request_value();

        value["code1"] = json!("é".repeat(MAX_SOURCE_BYTES / 2));

        let request = decode_value(&value).unwrap();

        assert!(request.validate_policy().is_ok());

        value["code1"] = json!("é".repeat(MAX_SOURCE_BYTES / 2 + 1));

        let request = decode_value(&value).unwrap();

        assert_eq!(
            request.validate_policy(),
            Err(RequestError::SourceValidation),
        );
    }

    #[test]
    fn native_source_pair_borrows_decoded_storage() {
        let request = fixture();

        let pair = request.source_pair();

        assert_eq!(pair.first().as_ptr(), request.code1().as_ptr(),);

        assert_eq!(pair.second().as_ptr(), request.code2().as_ptr(),);
    }

    #[test]
    fn request_debug_formatting_redacts_source_contents() {
        let mut value = request_value();

        value["code1"] = json!("private_source_fragment");

        let request = decode_value(&value).unwrap();

        assert!(!format!("{request:?}").contains("private_source"),);
    }

    // ============================================================
    // Native Timing Contract
    // ============================================================

    #[test]
    fn complete_timing_record_preserves_original_values() {
        let timings =
            Timings::try_new(Some(100), Some(200), Some(300), 650).unwrap();

        assert!(timings.is_complete());
        assert_eq!(timings.total_ns(), 650);

        assert_eq!(
            serde_json::to_value(timings).unwrap(),
            json!({
                "validate": 100,
                "represent": 200,
                "infer": 300,
                "total": 650
            }),
        );
    }

    #[test]
    fn total_equal_to_stage_sum_is_accepted() {
        assert!(
            Timings::try_new(Some(100), Some(200), Some(300), 600,).is_ok()
        );
    }

    #[test]
    fn inconsistent_total_is_rejected_not_corrected() {
        assert!(matches!(
            Timings::try_new(Some(100), Some(200), Some(300), 599,),
            Err(BenchmarkError::InvalidTiming(_)),
        ));
    }

    #[test]
    fn duration_sum_overflow_is_rejected() {
        assert!(
            Timings::try_new(Some(u128::MAX), Some(1), Some(0), u128::MAX,)
                .is_err()
        );
    }

    #[test]
    fn representation_requires_prior_validation() {
        assert!(Timings::try_new(None, Some(100), None, 100,).is_err());
    }

    #[test]
    fn inference_requires_prior_representation() {
        assert!(Timings::try_new(Some(100), None, Some(100), 200,).is_err());
    }

    #[test]
    fn zero_duration_is_preserved_as_reached_stage() {
        let timings = Timings::try_new(Some(0), None, None, 0).unwrap();

        assert_eq!(timings.validate_ns(), Some(0));
        assert_eq!(timings.represent_ns(), None);

        assert_eq!(
            serde_json::to_value(timings).unwrap(),
            json!({
                "validate": 0,
                "total": 0
            }),
        );
    }

    #[test]
    fn unreached_timing_stages_are_omitted() {
        let timings = Timings::total_only(100);

        assert_eq!(
            serde_json::to_value(timings).unwrap(),
            json!({"total": 100}),
        );
    }

    // ============================================================
    // Native Prediction Invariants
    // ============================================================

    #[test]
    fn decision_boundary_is_inclusive() {
        assert!(validate_prediction(0.0, 0.5, 0.5, 1, 0.5,).is_ok());

        assert!(validate_prediction(0.0, 0.5, 0.5, 0, 0.5,).is_err());
    }

    #[test]
    fn nonfinite_logits_are_rejected() {
        for logit in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(validate_prediction(logit, 0.5, 0.5, 1, 0.5,).is_err());
        }
    }

    #[test]
    fn invalid_scores_are_rejected() {
        for score in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(validate_prediction(0.0, score, 0.5, 1, 0.5,).is_err());
        }
    }

    #[test]
    fn invalid_thresholds_are_rejected() {
        for threshold in [f64::NAN, f64::INFINITY, -0.1, 1.1] {
            assert!(
                validate_prediction(0.0, 0.5, threshold, 1, threshold,)
                    .is_err()
            );
        }
    }

    #[test]
    fn mismatched_threshold_is_rejected() {
        assert!(
            validate_prediction(0.0, 0.5, 0.5, 1, 0.5000000000000001,).is_err()
        );
    }

    #[test]
    fn nonbinary_class_is_rejected() {
        assert!(validate_prediction(0.0, 0.5, 0.5, 2, 0.5,).is_err());
    }

    // ============================================================
    // Error Response Serialization
    // ============================================================

    #[test]
    fn error_response_has_exactly_eleven_fields() {
        let request = fixture();

        let response = Response::failure(
            &request,
            ExperimentId::E01,
            RequestError::Representation,
            Timings::total_only(100),
        );

        let value = serde_json::to_value(&response).unwrap();

        assert_eq!(value.as_object().unwrap().len(), 11,);

        assert_eq!(
            value,
            json!({
                "schema_version": 1,
                "experiment_id": "E01",
                "pair_hash": PAIR_HASH,
                "run_id": "r01",
                "status": "error",
                "logit": null,
                "score": null,
                "threshold": null,
                "y_pred": null,
                "error_code": "ENGINE_REPRESENTATION",
                "timings_ns": {
                    "total": 100
                }
            }),
        );
    }

    #[test]
    fn failure_preserves_correlation_identity() {
        let request = fixture();

        let response = Response::failure(
            &request,
            ExperimentId::E01,
            RequestError::Inference,
            Timings::total_only(50),
        );

        assert!(!response.is_success());

        assert_eq!(response.pair_hash(), request.pair_hash(),);

        assert_eq!(response.run_id(), request.run_id(),);

        assert_eq!(response.error_code(), Some("ENGINE_INFERENCE"),);
    }

    #[test]
    fn encoded_response_contains_one_final_delimiter() {
        let request = fixture();

        let response = Response::failure(
            &request,
            ExperimentId::E01,
            RequestError::InvalidRequest,
            Timings::total_only(0),
        );

        let record = response.encode().unwrap();

        assert!(record.ends_with(b"\n"));

        assert_eq!(record.iter().filter(|&&byte| byte == b'\n').count(), 1,);
    }

    // ============================================================
    // Readiness Serialization
    // ============================================================

    #[test]
    fn readiness_matches_the_four_field_contract() {
        let ready = Ready::new(ExperimentId::E01, &[0xab; 32]);

        assert_eq!(
            serde_json::to_value(ready).unwrap(),
            json!({
                "schema_version": 1,
                "status": "ready",
                "experiment_id": "E01",
                "model_sha256": "ab".repeat(32)
            }),
        );
    }

    #[test]
    fn readiness_supports_every_experimental_identity() {
        for experiment in ExperimentId::ALL {
            let ready = Ready::new(experiment, &[0x42; 32]);

            let encoded = ready.encode().unwrap();

            assert!(encoded.ends_with(b"\n"));

            let value: Value = serde_json::from_slice(&encoded).unwrap();

            assert_eq!(value["experiment_id"], experiment_name(experiment),);

            assert_eq!(value.as_object().unwrap().len(), 4,);
        }
    }
}
