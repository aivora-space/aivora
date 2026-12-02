//! Verified native model execution for parity requests.
//!
//! This module owns the boundary between external binary input
//! and the canonical representation and inference libraries.
//!
//! Model parameters are loaded once per session. Each input
//! record is decoded independently, and no representation
//! cache is maintained.
//!
//! Vocabulary decoding errors and native inference errors are
//! propagated through their respective application error
//! variants.
//!
//! Successful response bytes are buffered until all records
//! have completed and the request boundary has been validated.
//!
//! This module never implements mathematical model operations.
//! All numerical execution is delegated to `aivora-inference`.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use aivora_inference::schema::CNN_WINDOW_COUNT;

use aivora_inference::{
    ArtifactDigest, ArtifactLimits, ExperimentId, InferenceError,
    InferenceModel, ModelOutput, RepresentationKind, load_verified_model,
};

use aivora_representation::schema::SEQUENCE_LENGTH;

use aivora_representation::sequence::{EncodedPair, EncodedSequence};

use aivora_representation::vocabulary::Vocabulary;

use crate::error::{ParityError, ParityResult};

use crate::protocol::{
    HEADER_BYTES, Header, MAX_FEATURES, MAX_ORIGINAL_TOKENS, PredictionRecord,
    RESPONSE_RECORD_BYTES, read_field, require_eof,
};

/// Maximum accepted vocabulary JSON file size.
///
/// The canonical vocabulary is substantially smaller than
/// this limit. Bounded reading protects against oversized
/// external files.
///
/// The limit applies to the serialized JSON representation,
/// not the canonical vocabulary digest or token capacity.
pub const MAX_VOCABULARY_BYTES: usize = 1024 * 1024;

/// Parses a hexadecimal SHA-256 digest.
///
/// Both uppercase and lowercase ASCII hexadecimal characters
/// are accepted. Whitespace, prefixes and separators are
/// rejected.
///
/// # Errors
///
/// Returns [`ParityError::InvalidDigest`] unless the input
/// consists of exactly 64 valid hexadecimal characters.
pub fn parse_sha256(value: &str) -> ParityResult<ArtifactDigest> {
    let bytes = value.as_bytes();

    if bytes.len() != 64 {
        return Err(ParityError::InvalidDigest);
    }

    let (pairs, remainder) = bytes.as_chunks::<2>();

    debug_assert!(remainder.is_empty());

    let mut digest = [0_u8; 32];

    for (index, pair) in pairs.iter().enumerate() {
        let high = hex_digit(pair[0]).ok_or(ParityError::InvalidDigest)?;

        let low = hex_digit(pair[1]).ok_or(ParityError::InvalidDigest)?;

        digest[index] = (high << 4) | low;
    }

    Ok(digest)
}

/// Converts one ASCII hexadecimal digit into its numerical value.
fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),

        b'a'..=b'f' => Some(byte - b'a' + 10),

        b'A'..=b'F' => Some(byte - b'A' + 10),

        _ => None,
    }
}

/// Loads a bounded canonical vocabulary from a JSON file.
///
/// Reading is limited to one byte beyond the maximum accepted
/// size, allowing oversized input to be detected without
/// reading an unbounded file into memory.
///
/// Vocabulary decoding is delegated entirely to the canonical
/// representation library.
///
/// Vocabulary errors retain their original upstream type.
fn load_vocabulary(path: &Path) -> ParityResult<Vocabulary> {
    let file = File::open(path)?;

    let mut bytes = Vec::new();

    bytes.try_reserve_exact(MAX_VOCABULARY_BYTES + 1)?;

    file.take((MAX_VOCABULARY_BYTES + 1) as u64)
        .read_to_end(&mut bytes)?;

    if bytes.len() > MAX_VOCABULARY_BYTES {
        return Err(ParityError::VocabularyTooLarge);
    }

    let vocabulary = Vocabulary::from_json_bytes(&bytes)?;

    Ok(vocabulary)
}

/// Verifies that two experimental identities are identical.
fn validate_experiment(
    expected: ExperimentId,
    actual: ExperimentId,
) -> ParityResult<()> {
    if expected != actual {
        return Err(ParityError::ExperimentMismatch { expected, actual });
    }

    Ok(())
}

/// Verifies vocabulary availability and canonical identity.
///
/// Handcrafted models must not receive a vocabulary.
///
/// Sequence models must receive a vocabulary whose canonical
/// digest exactly matches the identity stored in the model
/// artifact.
fn validate_vocabulary(
    model: &InferenceModel,
    vocabulary: Option<&Vocabulary>,
) -> ParityResult<()> {
    match (model.vocabulary_digest(), vocabulary) {
        (None, None) => Ok(()),

        (None, Some(_)) => Err(ParityError::UnexpectedVocabulary),

        (Some(_), None) => Err(ParityError::MissingVocabulary),

        (Some(expected), Some(actual)) => {
            if expected != actual.digest() {
                return Err(ParityError::VocabularyMismatch);
            }

            Ok(())
        }
    }
}

/// Reads a bounded original token count from the wire.
///
/// Original token counts refer to sequences before padding
/// and truncation.
fn read_original_count<R: Read + ?Sized>(
    input: &mut R,
    field: &'static str,
) -> ParityResult<usize> {
    let mut bytes = [0_u8; 4];

    read_field(input, &mut bytes, field)?;

    let count = u32::from_le_bytes(bytes);

    if count > MAX_ORIGINAL_TOKENS {
        return Err(ParityError::InvalidTokenCount(count));
    }

    usize::try_from(count).map_err(|_| ParityError::InvalidTokenCount(count))
}

/// Verifies a Python reference mask against canonical windows.
///
/// Reference masks are evidence supplied by the caller.
/// They must never override native sequence semantics.
///
/// Canonical windows are obtained from the representation
/// library, ensuring that this application does not maintain
/// an independent implementation of padding or truncation
/// behavior.
fn verify_reference_mask(
    sequence: &EncodedSequence,
    reference: &[u8; CNN_WINDOW_COUNT],
    name: char,
) -> ParityResult<()> {
    let mut expected = [0_u8; CNN_WINDOW_COUNT];

    for (position, _) in sequence.valid_windows() {
        let slot = expected
            .get_mut(position)
            .ok_or(ParityError::InvalidHeader("canonical window position"))?;

        *slot = 1;
    }

    for (window, (&expected, &actual)) in
        expected.iter().zip(reference.iter()).enumerate()
    {
        if expected != actual {
            return Err(ParityError::MaskMismatch {
                sequence: name,
                window,
                expected,
                actual,
            });
        }
    }

    Ok(())
}

/// Reads and reconstructs one canonical CNN sequence pair.
///
/// Wire ordering:
///
/// - Original token count A: little-endian u32.
/// - Original token count B: little-endian u32.
/// - Token identifiers A: 1024 u8 values.
/// - Token identifiers B: 1024 u8 values.
/// - Reference window mask A: 1022 u8 values.
/// - Reference window mask B: 1022 u8 values.
///
/// Sequence construction validates the token arrays against
/// the supplied canonical vocabulary.
fn read_sequence_pair<R: Read + ?Sized>(
    input: &mut R,
    vocabulary: &Vocabulary,
) -> ParityResult<EncodedPair> {
    let first_count = read_original_count(input, "first original token count")?;

    let second_count =
        read_original_count(input, "second original token count")?;

    let mut first_ids = [0_u8; SEQUENCE_LENGTH];
    let mut second_ids = [0_u8; SEQUENCE_LENGTH];

    let mut first_mask = [0_u8; CNN_WINDOW_COUNT];
    let mut second_mask = [0_u8; CNN_WINDOW_COUNT];

    read_field(input, &mut first_ids, "first token sequence")?;

    read_field(input, &mut second_ids, "second token sequence")?;

    read_field(input, &mut first_mask, "first reference window mask")?;

    read_field(input, &mut second_mask, "second reference window mask")?;

    let first = EncodedSequence::try_new(first_ids, first_count, vocabulary)
        .map_err(InferenceError::from)?;

    let second = EncodedSequence::try_new(second_ids, second_count, vocabulary)
        .map_err(InferenceError::from)?;

    verify_reference_mask(&first, &first_mask, 'A')?;

    verify_reference_mask(&second, &second_mask, 'B')?;

    let pair =
        EncodedPair::try_new(first, second).map_err(InferenceError::from)?;

    Ok(pair)
}
/// Reads one numerical feature record.
///
/// A fixed-size stack buffer accommodates every supported
/// handcrafted representation.
///
/// Feature-domain and finiteness validation are performed
/// by the canonical inference library.
fn read_features<R: Read + ?Sized>(
    input: &mut R,
    count: usize,
) -> ParityResult<[f64; MAX_FEATURES]> {
    if count == 0 || count > MAX_FEATURES {
        return Err(ParityError::InvalidFeatureCount(count));
    }

    let mut bytes = [0_u8; MAX_FEATURES * 8];

    let length = count * 8;

    read_field(input, &mut bytes[..length], "numerical features")?;

    let (encoded, remainder) = bytes[..length].as_chunks::<8>();

    debug_assert!(remainder.is_empty());

    let mut features = [0.0_f64; MAX_FEATURES];

    for (destination, source) in
        features[..count].iter_mut().zip(encoded.iter())
    {
        *destination = f64::from_le_bytes(*source);
    }

    Ok(features)
}

/// Converts native model output into a validated wire record.
///
/// Native neural values are widened without recomputing
/// their logits, activation functions or classifications.
fn prediction_record(output: ModelOutput) -> ParityResult<PredictionRecord> {
    PredictionRecord::new(
        output.logit(),
        output.score_value(),
        output.class_id(),
    )
}

/// Verified model execution context.
///
/// A session owns one immutable native model and, when required,
/// its associated canonical vocabulary.
///
/// The session may process multiple independent request frames
/// through separate calls to [`Self::run`].
///
/// Artifact loading and vocabulary validation occur before
/// any request records are processed.
///
/// No training state, optimizer state or external machine
/// learning runtime is retained.
pub struct ParitySession {
    model: InferenceModel,
    vocabulary: Option<Vocabulary>,
}

impl ParitySession {
    /// Loads a model using an externally trusted SHA-256 digest.
    ///
    /// The expected experiment is checked independently of the
    /// artifact metadata.
    ///
    /// CNN models require a vocabulary file. Handcrafted models
    /// reject unnecessary vocabulary input.
    ///
    /// # Errors
    ///
    /// Returns an error on:
    ///
    /// - Artifact integrity or decoding failure.
    /// - Unsupported model metadata.
    /// - Experiment identity mismatch.
    /// - Missing or unexpected vocabulary.
    /// - Vocabulary decoding or identity failure.
    /// - Resource-limit violation.
    /// - Input or output failure.
    pub fn load(
        artifact_path: impl AsRef<Path>,
        expected_digest: &ArtifactDigest,
        expected_experiment: ExperimentId,
        vocabulary_path: Option<&Path>,
    ) -> ParityResult<Self> {
        let model = load_verified_model(
            artifact_path,
            expected_digest,
            ArtifactLimits::default(),
        )?;

        validate_experiment(expected_experiment, model.experiment())?;

        let vocabulary = match (model.requires_vocabulary(), vocabulary_path) {
            (false, None) => None,

            (false, Some(_)) => {
                return Err(ParityError::UnexpectedVocabulary);
            }

            (true, None) => {
                return Err(ParityError::MissingVocabulary);
            }

            (true, Some(path)) => Some(load_vocabulary(path)?),
        };

        Self::from_model(model, vocabulary)
    }

    /// Constructs a session from an existing native model.
    ///
    /// This constructor supports in-process integration and
    /// synthetic regression fixtures.
    ///
    /// Artifact provenance is the caller's responsibility
    /// when using this entry point.
    ///
    /// Use [`Self::load`] when loading deployed model files
    /// from external storage.
    ///
    /// # Errors
    ///
    /// Returns an error if the supplied vocabulary is missing,
    /// unnecessary or incompatible with the model.
    pub fn from_model(
        model: InferenceModel,
        vocabulary: Option<Vocabulary>,
    ) -> ParityResult<Self> {
        validate_vocabulary(&model, vocabulary.as_ref())?;

        Ok(Self { model, vocabulary })
    }

    /// Returns the loaded experiment identity.
    #[must_use]
    pub fn experiment(&self) -> ExperimentId {
        self.model.experiment()
    }

    /// Returns the loaded model representation.
    #[must_use]
    pub fn representation(&self) -> RepresentationKind {
        self.model.representation()
    }

    /// Returns the model's frozen classification threshold.
    #[must_use]
    pub fn threshold(&self) -> f64 {
        self.model.threshold_value()
    }

    /// Returns a borrowed reference to the native model.
    ///
    /// The model remains immutable throughout the session.
    #[must_use]
    pub fn model(&self) -> &InferenceModel {
        &self.model
    }

    /// Returns the canonical vocabulary when required.
    #[must_use]
    pub fn vocabulary(&self) -> Option<&Vocabulary> {
        self.vocabulary.as_ref()
    }

    /// Decodes and executes one request record.
    ///
    /// Representation identity is validated before execution
    /// by the request header and session experiment contract.
    ///
    /// This method delegates all mathematical computation to
    /// the canonical inference model.
    fn execute_record<R: Read + ?Sized>(
        &self,
        input: &mut R,
        representation: RepresentationKind,
    ) -> ParityResult<PredictionRecord> {
        if representation == RepresentationKind::SequencePair {
            let vocabulary = self
                .vocabulary
                .as_ref()
                .ok_or(ParityError::MissingVocabulary)?;

            let pair = read_sequence_pair(input, vocabulary)?;

            let output = self.model.forward_sequence(&pair)?;

            return prediction_record(output);
        }

        let count = self
            .model
            .feature_count()
            .ok_or(ParityError::InvalidFeatureCount(0))?;

        let features = read_features(input, count)?;

        let output = self
            .model
            .forward_features(representation, &features[..count])?;

        prediction_record(output)
    }

    /// Executes one complete binary parity request.
    ///
    /// The input stream must contain exactly one request frame
    /// followed by end-of-file.
    ///
    /// Predictions are emitted only after every declared row
    /// has been processed successfully and trailing data has
    /// been rejected.
    ///
    /// The maximum response allocation is bounded by the
    /// protocol row limit. Input records are processed one
    /// at a time.
    ///
    /// # Errors
    ///
    /// Returns an error for:
    ///
    /// - Malformed binary input.
    /// - Experimental identity mismatch.
    /// - Invalid numerical features.
    /// - Incompatible sequence metadata.
    /// - Canonical mask disagreement.
    /// - Native inference failure.
    /// - Allocation failure.
    /// - Input or output failure.
    ///
    /// Validation failures produce no response bytes.
    ///
    /// A failure in the final output write may leave an
    /// incomplete response. Callers must reject output from
    /// failed processes.
    pub fn run<R: Read, W: Write>(
        &self,
        input: &mut R,
        output: &mut W,
    ) -> ParityResult<()> {
        let header = Header::read_request(input)?;

        validate_experiment(self.experiment(), header.experiment())?;

        let rows = header.rows() as usize;

        let response_bytes = HEADER_BYTES + rows * RESPONSE_RECORD_BYTES;

        let mut response = Vec::new();

        response.try_reserve_exact(response_bytes)?;

        response.extend_from_slice(&header.encode_response()?);

        for index in 0..rows {
            let record = self
                .execute_record(input, header.representation())
                .map_err(|error| error.at_row(index))?;

            response.extend_from_slice(&record.to_bytes());
        }

        require_eof(input)?;

        output.write_all(&response)?;

        output.flush()?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::Cursor;

    #[test]
    fn sha256_accepts_lowercase() {
        let digest = parse_sha256(&"ab".repeat(32)).unwrap();

        assert_eq!(digest, [0xab; 32],);
    }

    #[test]
    fn sha256_accepts_uppercase() {
        let digest = parse_sha256(&"AB".repeat(32)).unwrap();

        assert_eq!(digest, [0xab; 32],);
    }

    #[test]
    fn sha256_accepts_mixed_case() {
        let digest = parse_sha256(&"aB".repeat(32)).unwrap();

        assert_eq!(digest, [0xab; 32],);
    }

    #[test]
    fn sha256_preserves_byte_order() {
        let value = (0_u8..32)
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();

        let digest = parse_sha256(&value).unwrap();

        for (index, byte) in digest.iter().enumerate() {
            assert_eq!(*byte, index as u8,);
        }
    }

    #[test]
    fn sha256_accepts_all_zero_bytes() {
        let digest = parse_sha256(&"00".repeat(32)).unwrap();

        assert_eq!(digest, [0_u8; 32],);
    }

    #[test]
    fn sha256_accepts_maximum_byte_values() {
        let digest = parse_sha256(&"ff".repeat(32)).unwrap();

        assert_eq!(digest, [255_u8; 32],);
    }

    #[test]
    fn sha256_rejects_wrong_lengths() {
        for value in [String::new(), "0".repeat(63), "0".repeat(65)] {
            assert!(matches!(
                parse_sha256(&value),
                Err(ParityError::InvalidDigest),
            ),);
        }
    }

    #[test]
    fn sha256_rejects_non_hexadecimal_input() {
        for value in ["z".repeat(64), " ".repeat(64), "é".repeat(32)] {
            assert!(matches!(
                parse_sha256(&value),
                Err(ParityError::InvalidDigest),
            ),);
        }
    }

    #[test]
    fn sha256_rejects_prefixes() {
        let value = format!("0x{}", "0".repeat(62),);

        assert!(matches!(
            parse_sha256(&value),
            Err(ParityError::InvalidDigest),
        ),);
    }

    #[test]
    fn matching_experiment_is_accepted() {
        for experiment in ExperimentId::ALL {
            assert!(validate_experiment(experiment, experiment,).is_ok(),);
        }
    }

    #[test]
    fn mismatched_experiment_preserves_both_identities() {
        let error = validate_experiment(ExperimentId::E01, ExperimentId::E04)
            .unwrap_err();

        match error {
            ParityError::ExperimentMismatch { expected, actual } => {
                assert_eq!(expected, ExperimentId::E01,);

                assert_eq!(actual, ExperimentId::E04,);
            }

            _ => panic!("Expected experiment mismatch"),
        }
    }

    #[test]
    fn original_token_count_preserves_wire_value() {
        for count in [0_u32, 1, 1024, 1025, MAX_ORIGINAL_TOKENS] {
            let bytes = count.to_le_bytes();

            let mut input = Cursor::new(bytes);

            let result = read_original_count(&mut input, "fixture").unwrap();

            assert_eq!(result, count as usize,);
        }
    }

    #[test]
    fn original_token_count_rejects_excessive_values() {
        for count in [MAX_ORIGINAL_TOKENS + 1, u32::MAX] {
            let mut input = Cursor::new(count.to_le_bytes());

            let error = read_original_count(&mut input, "fixture").unwrap_err();

            assert!(matches!(
                error,
                ParityError::InvalidTokenCount(value)
                    if value == count,
            ),);
        }
    }

    #[test]
    fn original_token_count_rejects_truncated_input() {
        let mut input = Cursor::new([0_u8; 3]);

        let result = read_original_count(&mut input, "fixture");

        assert!(matches!(result, Err(ParityError::Truncated("fixture")),),);
    }

    #[test]
    fn numerical_record_preserves_feature_order() {
        let expected =
            [0.0_f64, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0];

        let mut bytes = Vec::new();

        for value in expected {
            bytes.extend_from_slice(&value.to_le_bytes());
        }

        let mut input = Cursor::new(bytes);

        let actual = read_features(&mut input, expected.len()).unwrap();

        assert_eq!(&actual[..expected.len()], &expected,);
    }

    #[test]
    fn numerical_record_preserves_signed_zero() {
        let mut input = Cursor::new((-0.0_f64).to_le_bytes());

        let features = read_features(&mut input, 1).unwrap();

        assert_eq!(features[0].to_bits(), (-0.0_f64).to_bits(),);
    }

    #[test]
    fn numerical_record_accepts_maximum_cardinality() {
        let mut bytes = Vec::new();

        for _ in 0..MAX_FEATURES {
            bytes.extend_from_slice(&0.5_f64.to_le_bytes());
        }

        let features =
            read_features(&mut Cursor::new(bytes), MAX_FEATURES).unwrap();

        assert_eq!(features, [0.5; MAX_FEATURES],);
    }

    #[test]
    fn numerical_record_rejects_invalid_cardinality() {
        for count in [0, MAX_FEATURES + 1, usize::MAX] {
            let mut input = Cursor::new(Vec::<u8>::new());

            let error = read_features(&mut input, count).unwrap_err();

            assert!(matches!(
                error,
                ParityError::InvalidFeatureCount(value)
                    if value == count,
            ),);
        }
    }

    #[test]
    fn numerical_record_rejects_truncated_input() {
        let mut input = Cursor::new([0_u8; 7]);

        let error = read_features(&mut input, 1).unwrap_err();

        assert!(matches!(
            error,
            ParityError::Truncated("numerical features"),
        ),);
    }

    #[test]
    fn canonical_vocabulary_decoding_preserves_error_type() {
        fn decode() -> ParityResult<Vocabulary> {
            let vocabulary =
                Vocabulary::from_json_bytes(b"malformed vocabulary")?;

            Ok(vocabulary)
        }

        assert!(matches!(decode(), Err(ParityError::Vocabulary(_)),),);
    }
}
