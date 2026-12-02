//! Versioned binary transport for native parity verification.
//!
//! The protocol preserves experimental identity, representation
//! identity, row cardinality and native prediction values.
//!
//! # Wire format
//!
//! Every frame begins with a 16-byte header:
//!
//! - Bytes 0..8: request or response magic.
//! - Byte 8: canonical experiment number, 1 through 10.
//! - Byte 9: representation identifier.
//! - Bytes 10..12: reserved, required to be zero.
//! - Bytes 12..16: row count as little-endian u32.
//!
//! Numerical request records contain canonical f64 features.
//!
//! CNN request records contain two original token counts,
//! two token arrays and two reference window masks.
//!
//! Response records contain an f64 logit, an f64 score and
//! a binary classification encoded as u8.

use std::io::{self, Read};

use aivora_inference::{ExperimentId, RepresentationKind};

use crate::error::{ParityError, ParityResult};

/// Request frame identity and protocol version.
pub const REQUEST_MAGIC: [u8; 8] = *b"AIVPAR01";

/// Response frame identity and protocol version.
pub const RESPONSE_MAGIC: [u8; 8] = *b"AIVRES01";

/// Complete request or response header size.
pub const HEADER_BYTES: usize = 16;

/// Maximum number of rows accepted in one request.
pub const MAX_ROWS: u32 = 10_000;

/// Number of bytes in a single prediction response.
pub const RESPONSE_RECORD_BYTES: usize = 17;

/// Maximum numerical feature cardinality.
pub const MAX_FEATURES: usize = 22;

/// Maximum original token count per source fragment.
///
/// This application limit follows the 65,536-byte source
/// resource policy of the experimental protocol.
pub const MAX_ORIGINAL_TOKENS: u32 = 65_536;

/// Resolves a canonical wire experiment number.
///
/// # Errors
///
/// Returns an error for values outside the canonical registry.
pub fn experiment_from_number(number: u8) -> ParityResult<ExperimentId> {
    let index = usize::from(number)
        .checked_sub(1)
        .ok_or(ParityError::InvalidExperiment(number))?;

    ExperimentId::ALL
        .get(index)
        .copied()
        .ok_or(ParityError::InvalidExperiment(number))
}

/// Returns the canonical wire number for an experiment.
pub fn experiment_number(experiment: ExperimentId) -> ParityResult<u8> {
    ExperimentId::ALL
        .iter()
        .position(|candidate| *candidate == experiment)
        .map(|index| (index + 1) as u8)
        .ok_or(ParityError::InvalidHeader("experiment"))
}

/// Returns the protocol identifier for a representation.
pub fn representation_number(
    representation: RepresentationKind,
) -> ParityResult<u8> {
    let kinds = [
        RepresentationKind::Lexical,
        RepresentationKind::Structural,
        RepresentationKind::Hybrid,
        RepresentationKind::SequencePair,
    ];

    kinds
        .iter()
        .position(|candidate| *candidate == representation)
        .map(|index| index as u8)
        .ok_or(ParityError::InvalidHeader("representation"))
}

/// Reads an exact field while preserving truncation diagnostics.
pub(crate) fn read_field<R: Read + ?Sized>(
    input: &mut R,
    buffer: &mut [u8],
    field: &'static str,
) -> ParityResult<()> {
    match input.read_exact(buffer) {
        Ok(()) => Ok(()),

        Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => {
            Err(ParityError::Truncated(field))
        }

        Err(error) => Err(error.into()),
    }
}

/// Ensures that no undeclared request bytes remain.
pub(crate) fn require_eof<R: Read + ?Sized>(input: &mut R) -> ParityResult<()> {
    let mut byte = [0_u8; 1];

    loop {
        match input.read(&mut byte) {
            Ok(0) => return Ok(()),

            Ok(_) => return Err(ParityError::TrailingData),

            Err(error) if error.kind() == io::ErrorKind::Interrupted => {
                continue;
            }

            Err(error) => return Err(error.into()),
        }
    }
}

/// Validated request or response frame metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Header {
    experiment: ExperimentId,
    rows: u32,
}

impl Header {
    /// Constructs validated frame metadata.
    ///
    /// # Errors
    ///
    /// Rejects unsupported experiments and row populations.
    pub fn new(experiment: ExperimentId, rows: u32) -> ParityResult<Self> {
        experiment_number(experiment)?;

        representation_number(experiment.representation())?;

        if rows == 0 || rows > MAX_ROWS {
            return Err(ParityError::InvalidRowCount(rows));
        }

        Ok(Self { experiment, rows })
    }

    /// Returns the canonical experimental identity.
    #[must_use]
    pub const fn experiment(self) -> ExperimentId {
        self.experiment
    }

    /// Returns the declared number of records.
    #[must_use]
    pub const fn rows(self) -> u32 {
        self.rows
    }

    /// Returns the representation associated with the experiment.
    #[must_use]
    pub fn representation(self) -> RepresentationKind {
        self.experiment.representation()
    }

    fn encode(self, magic: [u8; 8]) -> ParityResult<[u8; HEADER_BYTES]> {
        let mut bytes = [0_u8; HEADER_BYTES];

        bytes[..8].copy_from_slice(&magic);

        bytes[8] = experiment_number(self.experiment)?;

        bytes[9] = representation_number(self.representation())?;

        bytes[12..16].copy_from_slice(&self.rows.to_le_bytes());

        Ok(bytes)
    }

    fn decode(
        bytes: [u8; HEADER_BYTES],
        expected_magic: [u8; 8],
    ) -> ParityResult<Self> {
        if bytes[..8] != expected_magic[..] {
            return Err(ParityError::InvalidHeader("magic"));
        }

        if bytes[10] != 0 || bytes[11] != 0 {
            return Err(ParityError::InvalidHeader("reserved"));
        }

        let experiment = experiment_from_number(bytes[8])?;

        let expected_representation =
            representation_number(experiment.representation())?;

        if bytes[9] != expected_representation {
            return Err(ParityError::InvalidHeader("representation"));
        }

        let rows =
            u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);

        Self::new(experiment, rows)
    }

    /// Encodes a request header.
    pub fn encode_request(self) -> ParityResult<[u8; HEADER_BYTES]> {
        self.encode(REQUEST_MAGIC)
    }

    /// Encodes a response header.
    pub fn encode_response(self) -> ParityResult<[u8; HEADER_BYTES]> {
        self.encode(RESPONSE_MAGIC)
    }

    /// Decodes and validates a request header.
    pub fn read_request<R: Read + ?Sized>(input: &mut R) -> ParityResult<Self> {
        let mut bytes = [0_u8; HEADER_BYTES];

        read_field(input, &mut bytes, "request header")?;

        Self::decode(bytes, REQUEST_MAGIC)
    }

    /// Decodes and validates a response header.
    pub fn read_response<R: Read + ?Sized>(
        input: &mut R,
    ) -> ParityResult<Self> {
        let mut bytes = [0_u8; HEADER_BYTES];

        read_field(input, &mut bytes, "response header")?;

        Self::decode(bytes, RESPONSE_MAGIC)
    }
}

/// Validated native prediction transport record.
///
/// Neural values are widened to f64 before transport. This
/// conversion does not recompute the native sigmoid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PredictionRecord {
    logit: f64,
    score: f64,
    class: u8,
}

impl PredictionRecord {
    /// Constructs a validated prediction record.
    ///
    /// # Errors
    ///
    /// Rejects non-finite values, scores outside [0, 1]
    /// and non-binary classification identifiers.
    pub fn new(logit: f64, score: f64, class: u8) -> ParityResult<Self> {
        if !logit.is_finite() {
            return Err(ParityError::InvalidPrediction("logit"));
        }

        if !score.is_finite() || !(0.0..=1.0).contains(&score) {
            return Err(ParityError::InvalidPrediction("score"));
        }

        if class > 1 {
            return Err(ParityError::InvalidPrediction("class"));
        }

        Ok(Self {
            logit,
            score,
            class,
        })
    }

    /// Returns the native classification logit.
    #[must_use]
    pub const fn logit(self) -> f64 {
        self.logit
    }

    /// Returns the native prediction score.
    #[must_use]
    pub const fn score(self) -> f64 {
        self.score
    }

    /// Returns the native binary classification identifier.
    #[must_use]
    pub const fn class(self) -> u8 {
        self.class
    }

    /// Encodes the record into its canonical wire representation.
    #[must_use]
    pub fn to_bytes(self) -> [u8; RESPONSE_RECORD_BYTES] {
        let mut bytes = [0_u8; RESPONSE_RECORD_BYTES];

        bytes[..8].copy_from_slice(&self.logit.to_le_bytes());

        bytes[8..16].copy_from_slice(&self.score.to_le_bytes());

        bytes[16] = self.class;

        bytes
    }

    /// Decodes and validates one prediction record.
    pub fn from_bytes(
        bytes: [u8; RESPONSE_RECORD_BYTES],
    ) -> ParityResult<Self> {
        let mut logit = [0_u8; 8];
        let mut score = [0_u8; 8];

        logit.copy_from_slice(&bytes[..8]);
        score.copy_from_slice(&bytes[8..16]);

        Self::new(
            f64::from_le_bytes(logit),
            f64::from_le_bytes(score),
            bytes[16],
        )
    }

    /// Reads one prediction record from a response stream.
    pub fn read<R: Read + ?Sized>(input: &mut R) -> ParityResult<Self> {
        let mut bytes = [0_u8; RESPONSE_RECORD_BYTES];

        read_field(input, &mut bytes, "prediction record")?;

        Self::from_bytes(bytes)
    }
}
