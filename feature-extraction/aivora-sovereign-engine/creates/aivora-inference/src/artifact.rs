//! Versioned binary persistence for native inference models.
//!
//! This module implements a deterministic little-endian artifact
//! format for the canonical experiments of the Aivora Sovereign
//! Engine.
//!
//! # Architecture
//!
//! Model artifacts contain a fixed-size header, model-specific
//! numerical payload and SHA-256 integrity digest.
//!
//! Native Rust memory layouts are never serialized. Numerical
//! parameters are encoded explicitly using their canonical
//! IEEE 754 representations.
//!
//! # Artifact Layout
//!
//! ```text
//! +----------------------+
//! | Header: 128 bytes    |
//! +----------------------+
//! | Model payload        |
//! +----------------------+
//! | SHA-256: 32 bytes    |
//! +----------------------+
//! ```
//!
//! The embedded integrity digest covers the complete header
//! and payload, excluding the digest itself.
//!
//! # Validation
//!
//! Artifact loading validates:
//!
//! - Magic signature and format version.
//! - Inference and representation schema identities.
//! - Experiment, model and representation compatibility.
//! - Numerical precision and parameter cardinality.
//! - Payload boundaries and exact artifact length.
//! - Resource limits before variable-size model allocation.
//! - SHA-256 integrity.
//! - Numerical parameter finiteness.
//! - Classification threshold validity.
//! - Regression-tree topology.
//! - CNN padding and vocabulary identity.
//!
//! Mathematical and structural invariants are established by
//! the corresponding validated native model constructors.
//!
//! # Feature Configuration
//!
//! Artifact inspection is available independently of all
//! mathematical model families.
//!
//! Model serialization and reconstruction require at least
//! one enabled mathematical model family.
//!
//! Disabled model artifacts remain inspectable without
//! including their mathematical execution implementations.
//!
//! # Security
//!
//! SHA-256 integrity verification detects content modifications
//! but does not establish artifact authenticity.
//!
//! Trusted external artifact digests may be supplied separately.
//!
//! Resource limits constrain artifact size and logical model
//! dimensions. They are not complete process-memory guarantees.
//!
//! Ordinary model boxing and cloning use standard Rust
//! allocation semantics.
//!
//! # Portability
//!
//! The artifact format does not depend on native pointer width,
//! Rust enumeration layout, platform alignment or native byte
//! order.
//!
//! # Architectural Boundaries
//!
//! This module does not train models, select thresholds,
//! extract source-code features or evaluate predictive accuracy.

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use sha2::{Digest, Sha256};

use aivora_representation::{
    REPRESENTATION_SCHEMA_ID, REPRESENTATION_SCHEMA_VERSION,
};

use crate::error::{
    ArtifactField, InferenceError, InferenceResult, ResourceKind,
};

use crate::parameters::{checked_resource_add, validate_resource_limit};

use crate::prediction::DecisionThreshold;

use crate::schema::{
    ExperimentId, ExperimentSchema, INFERENCE_SCHEMA_ID,
    INFERENCE_SCHEMA_VERSION, ModelFamily, NumericPrecision,
    RepresentationKind, validate_model_enabled,
};

// ================================================================
// AIVORA AI
// Sovereign Engine / Research Division
//
// Native Model Artifact Persistence
// ================================================================

// ================================================================
// Artifact Format Constants
// ================================================================

/// Canonical eight-byte model artifact magic signature.
pub const ARTIFACT_MAGIC: [u8; 8] = *b"AIVORAML";

/// Supported binary artifact wire-format version.
pub const ARTIFACT_VERSION: u32 = 1;

/// Fixed serialized artifact header size.
pub const ARTIFACT_HEADER_BYTES: usize = 128;

/// SHA-256 digest size in bytes.
pub const ARTIFACT_DIGEST_BYTES: usize = 32;

/// Minimum serialized artifact envelope size.
///
/// Includes the fixed header and embedded integrity digest.
pub const ARTIFACT_MIN_BYTES: usize =
    ARTIFACT_HEADER_BYTES + ARTIFACT_DIGEST_BYTES;

/// Default maximum complete artifact size.
pub const DEFAULT_MAX_ARTIFACT_BYTES: usize = 1024 * 1024;

/// Default maximum number of numerical model parameters.
pub const DEFAULT_MAX_ARTIFACT_PARAMETERS: usize = 16_384;

/// Wire identifier for single-precision numerical parameters.
pub const ARTIFACT_F32_ENCODING: u8 = 1;

/// Wire identifier for double-precision numerical parameters.
pub const ARTIFACT_F64_ENCODING: u8 = 2;

/// Fixed serialized regression-tree node size.
pub const ARTIFACT_TREE_NODE_BYTES: usize = 24;

/// Wire identifier for an internal regression-tree node.
pub const ARTIFACT_SPLIT_NODE_TAG: u8 = 0;

/// Wire identifier for a terminal regression-tree node.
pub const ARTIFACT_LEAF_NODE_TAG: u8 = 1;

/// SHA-256 model artifact identity.
pub type ArtifactDigest = [u8; ARTIFACT_DIGEST_BYTES];

// ================================================================
// Artifact Resource Limits
// ================================================================

/// Logical resource limits applied to model artifact operations.
///
/// Default limits accommodate the canonical research
/// architecture space.
///
/// Resource limits constrain serialized byte counts and
/// logical model dimensions rather than total process memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArtifactLimits {
    /// Maximum complete serialized artifact size.
    pub max_artifact_bytes: usize,

    /// Maximum number of numerical model parameters.
    pub max_parameters: usize,

    /// Maximum number of regression trees.
    pub max_trees: usize,

    /// Maximum node count in an individual regression tree.
    pub max_nodes_per_tree: usize,

    /// Maximum total node count across an ensemble.
    pub max_total_nodes: usize,

    /// Maximum permitted tree depth, with root depth zero.
    pub max_tree_depth: usize,
}

impl ArtifactLimits {
    /// Default limits for the canonical research architectures.
    pub const RESEARCH: Self = Self {
        max_artifact_bytes: DEFAULT_MAX_ARTIFACT_BYTES,
        max_parameters: DEFAULT_MAX_ARTIFACT_PARAMETERS,
        max_trees: 128,
        max_nodes_per_tree: 31,
        max_total_nodes: 3968,
        max_tree_depth: 4,
    };

    /// Returns the maximum complete artifact size.
    #[must_use]
    pub const fn maximum_bytes(self) -> usize {
        self.max_artifact_bytes
    }

    /// Returns the maximum numerical parameter count.
    #[must_use]
    pub const fn maximum_parameters(self) -> usize {
        self.max_parameters
    }

    /// Validates the complete artifact size.
    ///
    /// # Errors
    ///
    /// Returns a resource-limit error when the size exceeds
    /// the configured maximum.
    pub fn validate_artifact_bytes(self, actual: usize) -> InferenceResult<()> {
        validate_resource_limit(
            ResourceKind::ArtifactBytes,
            actual,
            self.max_artifact_bytes,
        )
    }

    /// Validates the numerical parameter count.
    ///
    /// # Errors
    ///
    /// Returns a resource-limit error.
    pub fn validate_parameter_count(
        self,
        actual: usize,
    ) -> InferenceResult<()> {
        validate_resource_limit(
            ResourceKind::ParameterCount,
            actual,
            self.max_parameters,
        )
    }

    /// Converts artifact limits into native boosting limits.
    #[cfg(feature = "boosting")]
    #[must_use]
    pub const fn boosting_limits(self) -> crate::boosting::BoostingLimits {
        crate::boosting::BoostingLimits {
            max_trees: self.max_trees,
            max_nodes_per_tree: self.max_nodes_per_tree,
            max_total_nodes: self.max_total_nodes,
            max_depth: self.max_tree_depth,
        }
    }
}

impl Default for ArtifactLimits {
    fn default() -> Self {
        Self::RESEARCH
    }
}

// ================================================================
// Artifact Integrity Operations
// ================================================================

/// Computes the SHA-256 digest of an arbitrary byte sequence.
///
/// When supplied a complete serialized artifact, this operation
/// includes the embedded integrity digest in its calculation.
#[must_use]
pub fn sha256_digest(bytes: &[u8]) -> ArtifactDigest {
    Sha256::digest(bytes).into()
}

/// Computes the canonical artifact schema identity digest.
///
/// The input consists of:
///
/// - ASCII domain separator `AIVORA-SCHEMA-01` and one NUL byte.
/// - Inference schema identifier length as little-endian u64.
/// - Inference schema identifier UTF-8 bytes.
/// - Representation schema identifier length as little-endian u64.
/// - Representation schema identifier UTF-8 bytes.
///
/// Length prefixes prevent ambiguous identifier concatenation.
#[must_use]
pub fn artifact_schema_digest() -> ArtifactDigest {
    let mut hasher = Sha256::new();

    hasher.update(b"AIVORA-SCHEMA-01\0");

    hasher.update((INFERENCE_SCHEMA_ID.len() as u64).to_le_bytes());

    hasher.update(INFERENCE_SCHEMA_ID.as_bytes());

    hasher.update((REPRESENTATION_SCHEMA_ID.len() as u64).to_le_bytes());

    hasher.update(REPRESENTATION_SCHEMA_ID.as_bytes());

    hasher.finalize().into()
}

/// Verifies bytes against a trusted external SHA-256 digest.
///
/// The expected digest must originate from an independently
/// trusted source.
///
/// # Errors
///
/// Returns an integrity mismatch error.
pub fn verify_artifact_digest(
    bytes: &[u8],
    expected: &ArtifactDigest,
) -> InferenceResult<()> {
    if &sha256_digest(bytes) != expected {
        return Err(InferenceError::IntegrityMismatch);
    }

    Ok(())
}

// ================================================================
// Internal Error and Resource Operations
// ================================================================

fn metadata_error(field: ArtifactField) -> InferenceError {
    InferenceError::InvalidArtifactMetadata { field }
}

fn size_error() -> InferenceError {
    InferenceError::SizeOverflow {
        resource: ResourceKind::ArtifactBytes,
    }
}

fn to_usize(value: u64) -> InferenceResult<usize> {
    usize::try_from(value).map_err(|_| size_error())
}

fn checked_end(offset: usize, length: usize) -> InferenceResult<usize> {
    checked_resource_add(ResourceKind::ArtifactBytes, offset, length)
}

// ================================================================
// Checked Binary Reader
// ================================================================

struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
    base: usize,
}

impl<'a> Reader<'a> {
    fn new(bytes: &'a [u8], base: usize) -> Self {
        Self {
            bytes,
            position: 0,
            base,
        }
    }

    fn remaining(&self) -> usize {
        self.bytes.len() - self.position
    }

    fn take(&mut self, count: usize) -> InferenceResult<&'a [u8]> {
        let end = checked_end(self.position, count)?;

        let result = self.bytes.get(self.position..end).ok_or(
            InferenceError::TruncatedArtifact {
                offset: checked_end(self.base, self.position)?,
                required: count,
                available: self.remaining(),
            },
        )?;

        self.position = end;

        Ok(result)
    }

    fn array<const N: usize>(&mut self) -> InferenceResult<[u8; N]> {
        let mut result = [0_u8; N];

        result.copy_from_slice(self.take(N)?);

        Ok(result)
    }

    fn u8(&mut self) -> InferenceResult<u8> {
        Ok(self.array::<1>()?[0])
    }

    fn u32(&mut self) -> InferenceResult<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> InferenceResult<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn f64(&mut self) -> InferenceResult<f64> {
        Ok(f64::from_le_bytes(self.array()?))
    }

    #[cfg(any(feature = "mlp", feature = "cnn"))]
    fn f32(&mut self) -> InferenceResult<f32> {
        Ok(f32::from_le_bytes(self.array()?))
    }

    #[cfg(feature = "logistic")]
    fn f64_array<const N: usize>(&mut self) -> InferenceResult<[f64; N]> {
        let mut values = [0.0_f64; N];

        for value in &mut values {
            *value = self.f64()?;
        }

        Ok(values)
    }

    #[cfg(any(feature = "mlp", feature = "cnn"))]
    fn f32_array<const N: usize>(&mut self) -> InferenceResult<[f32; N]> {
        let mut values = [0.0_f32; N];

        for value in &mut values {
            *value = self.f32()?;
        }

        Ok(values)
    }

    #[cfg(any(feature = "mlp", feature = "cnn"))]
    fn f32_matrix<const R: usize, const C: usize>(
        &mut self,
    ) -> InferenceResult<[[f32; C]; R]> {
        let mut values = [[0.0_f32; C]; R];

        for row in &mut values {
            *row = self.f32_array()?;
        }

        Ok(values)
    }

    fn finish(self) -> InferenceResult<()> {
        let remaining = self.remaining();

        if remaining != 0 {
            return Err(InferenceError::TrailingArtifactData {
                count: remaining,
            });
        }

        Ok(())
    }
}

// ================================================================
// Canonical Wire Identity Conversion
// ================================================================

fn experiment_from_wire(value: u8) -> InferenceResult<ExperimentId> {
    match value {
        1 => Ok(ExperimentId::E01),
        2 => Ok(ExperimentId::E02),
        3 => Ok(ExperimentId::E03),
        4 => Ok(ExperimentId::E04),
        5 => Ok(ExperimentId::E05),
        6 => Ok(ExperimentId::E06),
        7 => Ok(ExperimentId::E07),
        8 => Ok(ExperimentId::E08),
        9 => Ok(ExperimentId::E09),
        10 => Ok(ExperimentId::E10),

        _ => Err(metadata_error(ArtifactField::Experiment)),
    }
}

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
    test,
))]
fn experiment_to_wire(experiment: ExperimentId) -> u8 {
    match experiment {
        ExperimentId::E01 => 1,
        ExperimentId::E02 => 2,
        ExperimentId::E03 => 3,
        ExperimentId::E04 => 4,
        ExperimentId::E05 => 5,
        ExperimentId::E06 => 6,
        ExperimentId::E07 => 7,
        ExperimentId::E08 => 8,
        ExperimentId::E09 => 9,
        ExperimentId::E10 => 10,
    }
}

fn model_to_wire(model: ModelFamily) -> u8 {
    match model {
        ModelFamily::LogisticRegression => 0,
        ModelFamily::GradientBoosting => 1,
        ModelFamily::MultilayerPerceptron => 2,
        ModelFamily::SiameseCnn => 3,
    }
}

fn representation_to_wire(
    representation: RepresentationKind,
) -> InferenceResult<u8> {
    #[allow(unreachable_patterns)]
    match representation {
        RepresentationKind::Lexical => Ok(0),
        RepresentationKind::Structural => Ok(1),
        RepresentationKind::Hybrid => Ok(2),
        RepresentationKind::SequencePair => Ok(3),

        _ => Err(metadata_error(ArtifactField::Representation)),
    }
}

fn precision_from_wire(value: u8) -> InferenceResult<NumericPrecision> {
    match value {
        ARTIFACT_F32_ENCODING => Ok(NumericPrecision::F32),
        ARTIFACT_F64_ENCODING => Ok(NumericPrecision::F64),

        _ => Err(InferenceError::UnsupportedNumericEncoding { actual: value }),
    }
}

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
    test,
))]
fn precision_to_wire(precision: NumericPrecision) -> InferenceResult<u8> {
    #[allow(unreachable_patterns)]
    match precision {
        NumericPrecision::F32 => Ok(ARTIFACT_F32_ENCODING),
        NumericPrecision::F64 => Ok(ARTIFACT_F64_ENCODING),

        _ => Err(metadata_error(ArtifactField::NumericEncoding)),
    }
}

// ================================================================
// Validated Artifact Header
// ================================================================

/// Validated model artifact envelope metadata.
///
/// Header validation establishes canonical architecture identity,
/// numerical precision, parameter cardinality and payload
/// boundaries.
///
/// It does not independently establish the mathematical
/// validity of every serialized numerical parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ArtifactHeader {
    experiment: ExperimentId,
    precision: NumericPrecision,
    feature_count: usize,
    parameter_count: usize,
    payload_length: usize,
    threshold: DecisionThreshold,
    vocabulary_digest: ArtifactDigest,
}

impl ArtifactHeader {
    /// Returns the supported artifact wire-format version.
    #[must_use]
    pub const fn version(self) -> u32 {
        ARTIFACT_VERSION
    }

    /// Returns the canonical experimental identity.
    #[must_use]
    pub const fn experiment(self) -> ExperimentId {
        self.experiment
    }

    /// Returns the canonical experiment schema.
    #[must_use]
    pub const fn schema(self) -> ExperimentSchema {
        ExperimentSchema::new(self.experiment)
    }

    /// Returns the mathematical model family.
    #[must_use]
    pub fn model_family(self) -> ModelFamily {
        self.experiment.model_family()
    }

    /// Returns the required canonical representation.
    #[must_use]
    pub fn representation(self) -> RepresentationKind {
        self.experiment.representation()
    }

    /// Returns the original numerical parameter precision.
    #[must_use]
    pub const fn parameter_precision(self) -> NumericPrecision {
        self.precision
    }

    /// Returns the required handcrafted feature count.
    ///
    /// Sequence-based architectures return `None`.
    #[must_use]
    pub const fn feature_count(self) -> Option<usize> {
        if self.feature_count == 0 {
            None
        } else {
            Some(self.feature_count)
        }
    }

    /// Returns the declared numerical parameter count.
    #[must_use]
    pub const fn parameter_count(self) -> usize {
        self.parameter_count
    }

    /// Returns the canonical model payload byte offset.
    #[must_use]
    pub const fn payload_offset(self) -> usize {
        ARTIFACT_HEADER_BYTES
    }

    /// Returns the serialized model payload length.
    #[must_use]
    pub const fn payload_length(self) -> usize {
        self.payload_length
    }

    /// Returns the validated classification threshold.
    #[must_use]
    pub const fn threshold(self) -> DecisionThreshold {
        self.threshold
    }

    /// Returns the numerical classification threshold.
    #[must_use]
    pub const fn threshold_value(self) -> f64 {
        self.threshold.value()
    }

    /// Returns the expected vocabulary digest when applicable.
    ///
    /// Handcrafted models return `None`.
    #[must_use]
    pub fn vocabulary_digest(&self) -> Option<&ArtifactDigest> {
        if self.requires_vocabulary() {
            Some(&self.vocabulary_digest)
        } else {
            None
        }
    }

    /// Returns whether this architecture requires a vocabulary.
    #[must_use]
    pub fn requires_vocabulary(self) -> bool {
        self.schema().requires_vocabulary()
    }

    /// Returns the complete serialized artifact size.
    ///
    /// # Errors
    ///
    /// Returns a size-overflow error.
    pub fn artifact_bytes(self) -> InferenceResult<usize> {
        checked_end(ARTIFACT_MIN_BYTES, self.payload_length)
    }

    /// Returns whether the required mathematical model is enabled.
    #[must_use]
    pub fn is_model_enabled(self) -> bool {
        self.schema().is_model_enabled()
    }
}

// ================================================================
// Header Parsing
// ================================================================

fn parse_header(
    bytes: &[u8],
    limits: ArtifactLimits,
) -> InferenceResult<ArtifactHeader> {
    let header_bytes = bytes.get(..ARTIFACT_HEADER_BYTES).ok_or(
        InferenceError::TruncatedArtifact {
            offset: 0,
            required: ARTIFACT_HEADER_BYTES,
            available: bytes.len(),
        },
    )?;

    let mut reader = Reader::new(header_bytes, 0);

    if reader.array::<8>()? != ARTIFACT_MAGIC {
        return Err(InferenceError::InvalidArtifactMagic);
    }

    let version = reader.u32()?;

    if version != ARTIFACT_VERSION {
        return Err(InferenceError::UnsupportedArtifactVersion {
            actual: version,
        });
    }

    if reader.u32()? != INFERENCE_SCHEMA_VERSION {
        return Err(metadata_error(ArtifactField::Architecture));
    }

    if reader.u32()? != REPRESENTATION_SCHEMA_VERSION {
        return Err(metadata_error(ArtifactField::RepresentationSpecification));
    }

    let experiment = experiment_from_wire(reader.u8()?)?;

    let schema = ExperimentSchema::new(experiment);

    if reader.u8()? != model_to_wire(experiment.model_family()) {
        return Err(metadata_error(ArtifactField::ModelFamily));
    }

    if reader.u8()? != representation_to_wire(experiment.representation())? {
        return Err(metadata_error(ArtifactField::Representation));
    }

    let precision = precision_from_wire(reader.u8()?)?;

    if Some(precision) != schema.parameter_precision() {
        return Err(metadata_error(ArtifactField::NumericEncoding));
    }

    let feature_count = to_usize(u64::from(reader.u32()?))?;

    if feature_count != schema.feature_count().unwrap_or(0) {
        return Err(metadata_error(ArtifactField::Dimensions));
    }

    let parameter_count = to_usize(u64::from(reader.u32()?))?;

    limits.validate_parameter_count(parameter_count)?;

    if let Some(expected) = schema.parameter_count() {
        if parameter_count != expected {
            return Err(metadata_error(ArtifactField::ParameterCount));
        }
    } else if parameter_count < 3 {
        // A boosting ensemble requires two global numerical
        // parameters and at least one terminal tree node.

        return Err(metadata_error(ArtifactField::ParameterCount));
    }

    let payload_offset = to_usize(reader.u64()?)?;

    if payload_offset != ARTIFACT_HEADER_BYTES {
        return Err(metadata_error(ArtifactField::PayloadOffset));
    }

    let payload_length = to_usize(reader.u64()?)?;

    let threshold = DecisionThreshold::try_new(reader.f64()?)?;

    let vocabulary_digest = reader.array::<32>()?;

    if !schema.requires_vocabulary() && vocabulary_digest != [0_u8; 32] {
        return Err(metadata_error(ArtifactField::VocabularyDigest));
    }

    if reader.array::<32>()? != artifact_schema_digest() {
        return Err(metadata_error(ArtifactField::RepresentationSpecification));
    }

    if reader.array::<8>()? != [0_u8; 8] {
        return Err(metadata_error(ArtifactField::Architecture));
    }

    reader.finish()?;

    if let Some(expected) = schema.parameter_payload_bytes() {
        if payload_length != expected {
            return Err(metadata_error(ArtifactField::PayloadLength));
        }
    } else {
        // Minimum boosting payload:
        //
        // 16 bytes: global numerical parameters.
        //  4 bytes: tree count.
        //  4 bytes: first tree node count.
        // 24 bytes: first terminal node.

        if payload_length < 48 {
            return Err(metadata_error(ArtifactField::PayloadLength));
        }
    }

    let header = ArtifactHeader {
        experiment,
        precision,
        feature_count,
        parameter_count,
        payload_length,
        threshold,
        vocabulary_digest,
    };

    limits.validate_artifact_bytes(header.artifact_bytes()?)?;

    Ok(header)
}

// ================================================================
// Borrowed Verified Artifact
// ================================================================

/// Borrowed artifact with validated envelope and integrity.
///
/// Construction establishes canonical metadata, exact payload
/// boundaries and embedded SHA-256 integrity.
///
/// The original serialized bytes are borrowed without copying.
///
/// Mathematical validation occurs during native reconstruction.
#[derive(Clone, Copy)]
pub struct ArtifactView<'a> {
    bytes: &'a [u8],
    header: ArtifactHeader,
    digest: ArtifactDigest,
}

impl<'a> ArtifactView<'a> {
    /// Parses and verifies a complete artifact.
    ///
    /// Mathematical model availability is not required.
    ///
    /// # Errors
    ///
    /// Returns an artifact metadata, integrity, numerical
    /// threshold or resource-limit error.
    pub fn parse(
        bytes: &'a [u8],
        limits: ArtifactLimits,
    ) -> InferenceResult<Self> {
        limits.validate_artifact_bytes(bytes.len())?;

        let header = parse_header(bytes, limits)?;

        let expected_length = header.artifact_bytes()?;

        if bytes.len() < expected_length {
            return Err(InferenceError::TruncatedArtifact {
                offset: bytes.len(),
                required: expected_length - bytes.len(),
                available: 0,
            });
        }

        if bytes.len() > expected_length {
            return Err(InferenceError::TrailingArtifactData {
                count: bytes.len() - expected_length,
            });
        }

        let digest_offset = expected_length - ARTIFACT_DIGEST_BYTES;

        let mut digest = [0_u8; ARTIFACT_DIGEST_BYTES];

        digest.copy_from_slice(&bytes[digest_offset..]);

        let actual = sha256_digest(&bytes[..digest_offset]);

        if actual != digest {
            return Err(InferenceError::IntegrityMismatch);
        }

        Ok(Self {
            bytes,
            header,
            digest,
        })
    }

    /// Verifies a trusted external digest before envelope parsing.
    ///
    /// The external digest covers the complete artifact,
    /// including its embedded integrity digest.
    ///
    /// # Errors
    ///
    /// Returns a resource, integrity or artifact validation error.
    pub fn parse_verified(
        bytes: &'a [u8],
        expected: &ArtifactDigest,
        limits: ArtifactLimits,
    ) -> InferenceResult<Self> {
        limits.validate_artifact_bytes(bytes.len())?;

        verify_artifact_digest(bytes, expected)?;

        Self::parse(bytes, limits)
    }

    /// Returns the validated artifact header.
    #[must_use]
    pub const fn header(self) -> ArtifactHeader {
        self.header
    }

    /// Borrows the complete immutable serialized artifact.
    #[must_use]
    pub const fn as_bytes(self) -> &'a [u8] {
        self.bytes
    }

    /// Borrows the complete model payload.
    #[must_use]
    pub fn payload(self) -> &'a [u8] {
        let end = ARTIFACT_HEADER_BYTES + self.header.payload_length();

        &self.bytes[ARTIFACT_HEADER_BYTES..end]
    }

    /// Returns the verified embedded integrity digest.
    ///
    /// This digest covers the header and payload only.
    #[must_use]
    pub const fn embedded_digest(&self) -> &ArtifactDigest {
        &self.digest
    }

    /// Computes the SHA-256 digest of the complete artifact.
    #[must_use]
    pub fn file_digest(self) -> ArtifactDigest {
        sha256_digest(self.bytes)
    }

    /// Returns the complete serialized artifact byte count.
    #[must_use]
    pub const fn len(self) -> usize {
        self.bytes.len()
    }

    /// Returns whether the complete serialized artifact is empty.
    ///
    /// Validated artifacts are never empty.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.bytes.is_empty()
    }

    /// Validates availability of the required model family.
    ///
    /// # Errors
    ///
    /// Returns a disabled-model error.
    pub fn validate_model_enabled(self) -> InferenceResult<()> {
        validate_model_enabled(self.header.model_family())
    }

    /// Validates an externally supplied vocabulary identity.
    ///
    /// Handcrafted models do not accept vocabulary digests.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary mismatch error.
    pub fn validate_vocabulary(
        self,
        expected: &ArtifactDigest,
    ) -> InferenceResult<()> {
        if self.header.vocabulary_digest() != Some(expected) {
            return Err(InferenceError::VocabularyMismatch);
        }

        Ok(())
    }
}

impl std::fmt::Debug for ArtifactView<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArtifactView")
            .field("header", &self.header)
            .field("artifact_bytes", &self.bytes.len())
            .finish_non_exhaustive()
    }
}

// ================================================================
// Owned Verified Artifact
// ================================================================

/// Owned serialized artifact with validated envelope integrity.
///
/// Underlying serialized bytes remain immutable.
///
/// Mathematical reconstruction performs additional parameter
/// and structural validation.
///
/// Cloning uses standard Rust allocation semantics.
#[derive(Clone, PartialEq, Eq)]
pub struct ModelArtifact {
    bytes: Vec<u8>,
}

impl ModelArtifact {
    /// Takes ownership of a verified serialized artifact.
    ///
    /// # Errors
    ///
    /// Returns an artifact validation error.
    pub fn try_from_bytes(
        bytes: Vec<u8>,
        limits: ArtifactLimits,
    ) -> InferenceResult<Self> {
        ArtifactView::parse(&bytes, limits)?;

        Ok(Self { bytes })
    }

    /// Takes ownership after trusted external digest verification.
    ///
    /// # Errors
    ///
    /// Returns a resource, integrity or artifact validation error.
    pub fn try_from_verified_bytes(
        bytes: Vec<u8>,
        expected: &ArtifactDigest,
        limits: ArtifactLimits,
    ) -> InferenceResult<Self> {
        ArtifactView::parse_verified(&bytes, expected, limits)?;

        Ok(Self { bytes })
    }

    /// Copies an artifact into independent owned storage.
    ///
    /// Validation precedes owned allocation.
    ///
    /// # Errors
    ///
    /// Returns an artifact validation or allocation error.
    pub fn try_copy_from_slice(
        bytes: &[u8],
        limits: ArtifactLimits,
    ) -> InferenceResult<Self> {
        ArtifactView::parse(bytes, limits)?;

        let mut owned = Vec::new();

        owned.try_reserve_exact(bytes.len())?;

        owned.extend_from_slice(bytes);

        Ok(Self { bytes: owned })
    }

    /// Borrows the complete serialized artifact.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Returns the complete serialized byte count.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    /// Returns whether the serialized artifact is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Consumes the artifact and returns its owned bytes.
    #[must_use]
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }

    /// Borrows a verified view under the supplied resource limits.
    ///
    /// # Errors
    ///
    /// Returns an artifact validation error.
    pub fn view(
        &self,
        limits: ArtifactLimits,
    ) -> InferenceResult<ArtifactView<'_>> {
        ArtifactView::parse(&self.bytes, limits)
    }

    /// Computes the complete artifact SHA-256 digest.
    #[must_use]
    pub fn file_digest(&self) -> ArtifactDigest {
        sha256_digest(&self.bytes)
    }

    /// Reads an artifact from a bounded binary input stream.
    ///
    /// The input stream is consumed until EOF or a resource
    /// violation is encountered.
    ///
    /// # Errors
    ///
    /// Returns an I/O, resource, allocation or validation error.
    pub fn read_from<R: Read>(
        reader: R,
        limits: ArtifactLimits,
    ) -> InferenceResult<Self> {
        let bytes = read_bounded(reader, limits)?;

        Self::try_from_bytes(bytes, limits)
    }

    /// Loads an artifact from a filesystem path.
    ///
    /// # Errors
    ///
    /// Returns an I/O, resource or validation error.
    pub fn load(
        path: impl AsRef<Path>,
        limits: ArtifactLimits,
    ) -> InferenceResult<Self> {
        let file = File::open(path)?;

        Self::read_from(file, limits)
    }

    /// Loads an artifact using a trusted external digest.
    ///
    /// # Errors
    ///
    /// Returns an I/O, resource, integrity or validation error.
    pub fn load_verified(
        path: impl AsRef<Path>,
        expected: &ArtifactDigest,
        limits: ArtifactLimits,
    ) -> InferenceResult<Self> {
        let file = File::open(path)?;

        let bytes = read_bounded(file, limits)?;

        Self::try_from_verified_bytes(bytes, expected, limits)
    }

    /// Writes the complete artifact to a binary output stream.
    ///
    /// This method does not flush the caller's writer.
    ///
    /// # Errors
    ///
    /// Returns an I/O error.
    pub fn write_to<W: Write>(&self, mut writer: W) -> InferenceResult<()> {
        writer.write_all(&self.bytes)?;

        Ok(())
    }

    /// Creates a new artifact file without overwriting data.
    ///
    /// This operation is not an atomic replacement transaction.
    /// A write failure may leave a partial newly created file.
    ///
    /// # Errors
    ///
    /// Returns an I/O error.
    pub fn save_new(&self, path: impl AsRef<Path>) -> InferenceResult<()> {
        let mut file =
            File::options().write(true).create_new(true).open(path)?;

        self.write_to(&mut file)?;

        file.sync_all()?;

        Ok(())
    }
}

impl AsRef<[u8]> for ModelArtifact {
    fn as_ref(&self) -> &[u8] {
        self.as_bytes()
    }
}

impl std::fmt::Debug for ModelArtifact {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModelArtifact")
            .field("artifact_bytes", &self.len())
            .finish_non_exhaustive()
    }
}

// ================================================================
// Bounded Binary Input
// ================================================================

fn read_bounded<R: Read>(
    mut reader: R,
    limits: ArtifactLimits,
) -> InferenceResult<Vec<u8>> {
    let mut bytes = Vec::new();

    let mut buffer = [0_u8; 8192];

    loop {
        // Read at most the remaining permitted byte count
        // plus one byte to detect oversized input.
        //
        // Saturating arithmetic also supports a custom
        // maximum equal to usize::MAX.

        let remaining = limits.max_artifact_bytes - bytes.len();

        let capacity = remaining.saturating_add(1).min(buffer.len());

        let count = match reader.read(&mut buffer[..capacity]) {
            Ok(count) => count,

            Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {
                continue;
            }

            Err(error) => return Err(error.into()),
        };

        if count == 0 {
            break;
        }

        // A custom Read implementation must not report
        // a count larger than its supplied destination.

        if count > capacity {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "reader returned an invalid byte count",
            )
            .into());
        }

        let required = checked_end(bytes.len(), count)?;

        limits.validate_artifact_bytes(required)?;

        bytes.try_reserve_exact(count)?;

        bytes.extend_from_slice(&buffer[..count]);
    }

    Ok(bytes)
}

// ================================================================
// Public Artifact Inspection
// ================================================================

/// Inspects an artifact without constructing a native model.
///
/// Complete envelope metadata and embedded integrity are
/// validated before returning the header.
///
/// # Errors
///
/// Returns an artifact validation error.
pub fn inspect_artifact(
    bytes: &[u8],
    limits: ArtifactLimits,
) -> InferenceResult<ArtifactHeader> {
    Ok(ArtifactView::parse(bytes, limits)?.header())
}

// ================================================================
// Native Model Persistence
// ================================================================

// Serialization-only constants, imports and helpers are confined
// to this module. Artifact-only builds therefore do not compile
// unused native reconstruction infrastructure.

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
))]
mod native {
    use super::*;

    use crate::model::InferenceModel;

    #[cfg(feature = "boosting")]
    use crate::parameters::checked_resource_mul;

    // ============================================================
    // Internal Header Offsets
    // ============================================================

    const MAGIC_OFFSET: usize = 0;
    const VERSION_OFFSET: usize = 8;
    const INFERENCE_VERSION_OFFSET: usize = 12;
    const REPRESENTATION_VERSION_OFFSET: usize = 16;

    const EXPERIMENT_OFFSET: usize = 20;
    const MODEL_OFFSET: usize = 21;
    const REPRESENTATION_OFFSET: usize = 22;
    const PRECISION_OFFSET: usize = 23;

    const FEATURE_COUNT_OFFSET: usize = 24;
    const PARAMETER_COUNT_OFFSET: usize = 28;

    const PAYLOAD_OFFSET_OFFSET: usize = 32;
    const PAYLOAD_LENGTH_OFFSET: usize = 40;

    const THRESHOLD_OFFSET: usize = 48;
    const VOCABULARY_OFFSET: usize = 56;

    const SCHEMA_DIGEST_OFFSET: usize = 88;
    const RESERVED_OFFSET: usize = 120;

    // ============================================================
    // Checked Wire Integer Conversion
    // ============================================================

    fn to_u32(value: usize) -> InferenceResult<u32> {
        u32::try_from(value).map_err(|_| size_error())
    }

    fn to_u64(value: usize) -> InferenceResult<u64> {
        u64::try_from(value).map_err(|_| size_error())
    }

    // ============================================================
    // Header Serialization
    // ============================================================

    fn encode_header(
        header: ArtifactHeader,
    ) -> InferenceResult<[u8; ARTIFACT_HEADER_BYTES]> {
        let mut bytes = [0_u8; ARTIFACT_HEADER_BYTES];

        bytes[MAGIC_OFFSET..VERSION_OFFSET].copy_from_slice(&ARTIFACT_MAGIC);

        bytes[VERSION_OFFSET..INFERENCE_VERSION_OFFSET]
            .copy_from_slice(&ARTIFACT_VERSION.to_le_bytes());

        bytes[INFERENCE_VERSION_OFFSET..REPRESENTATION_VERSION_OFFSET]
            .copy_from_slice(&INFERENCE_SCHEMA_VERSION.to_le_bytes());

        bytes[REPRESENTATION_VERSION_OFFSET..EXPERIMENT_OFFSET]
            .copy_from_slice(&REPRESENTATION_SCHEMA_VERSION.to_le_bytes());

        bytes[EXPERIMENT_OFFSET] = experiment_to_wire(header.experiment());

        bytes[MODEL_OFFSET] = model_to_wire(header.model_family());

        bytes[REPRESENTATION_OFFSET] =
            representation_to_wire(header.representation())?;

        bytes[PRECISION_OFFSET] =
            precision_to_wire(header.parameter_precision())?;

        bytes[FEATURE_COUNT_OFFSET..PARAMETER_COUNT_OFFSET]
            .copy_from_slice(&to_u32(header.feature_count)?.to_le_bytes());

        bytes[PARAMETER_COUNT_OFFSET..PAYLOAD_OFFSET_OFFSET]
            .copy_from_slice(&to_u32(header.parameter_count)?.to_le_bytes());

        bytes[PAYLOAD_OFFSET_OFFSET..PAYLOAD_LENGTH_OFFSET]
            .copy_from_slice(&to_u64(ARTIFACT_HEADER_BYTES)?.to_le_bytes());

        bytes[PAYLOAD_LENGTH_OFFSET..THRESHOLD_OFFSET]
            .copy_from_slice(&to_u64(header.payload_length)?.to_le_bytes());

        bytes[THRESHOLD_OFFSET..VOCABULARY_OFFSET]
            .copy_from_slice(&header.threshold_value().to_le_bytes());

        bytes[VOCABULARY_OFFSET..SCHEMA_DIGEST_OFFSET]
            .copy_from_slice(&header.vocabulary_digest);

        bytes[SCHEMA_DIGEST_OFFSET..RESERVED_OFFSET]
            .copy_from_slice(&artifact_schema_digest());

        Ok(bytes)
    }

    // ============================================================
    // Bounded Payload Writer
    // ============================================================

    struct PayloadWriter {
        bytes: Vec<u8>,
        expected: usize,
    }

    impl PayloadWriter {
        fn new(
            expected: usize,
            limits: ArtifactLimits,
        ) -> InferenceResult<Self> {
            let total = checked_end(expected, ARTIFACT_MIN_BYTES)?;

            limits.validate_artifact_bytes(total)?;

            let mut bytes = Vec::new();

            bytes.try_reserve_exact(expected)?;

            Ok(Self { bytes, expected })
        }

        fn append(&mut self, bytes: &[u8]) -> InferenceResult<()> {
            let end = checked_end(self.bytes.len(), bytes.len())?;

            if end > self.expected {
                return Err(metadata_error(ArtifactField::PayloadLength));
            }

            self.bytes.extend_from_slice(bytes);

            Ok(())
        }

        #[cfg(feature = "boosting")]
        fn u32(&mut self, value: u32) -> InferenceResult<()> {
            self.append(&value.to_le_bytes())
        }

        #[cfg(any(feature = "logistic", feature = "boosting",))]
        fn f64(&mut self, value: f64) -> InferenceResult<()> {
            self.append(&value.to_le_bytes())
        }

        #[cfg(any(feature = "mlp", feature = "cnn"))]
        fn f32(&mut self, value: f32) -> InferenceResult<()> {
            self.append(&value.to_le_bytes())
        }

        #[cfg(any(feature = "mlp", feature = "cnn"))]
        fn f32_slice(&mut self, values: &[f32]) -> InferenceResult<()> {
            for &value in values {
                self.f32(value)?;
            }

            Ok(())
        }

        fn finish(self) -> InferenceResult<Vec<u8>> {
            if self.bytes.len() != self.expected {
                return Err(metadata_error(ArtifactField::PayloadLength));
            }

            Ok(self.bytes)
        }
    }

    // ============================================================
    // Logistic Regression Serialization
    // ============================================================

    #[cfg(feature = "logistic")]
    fn encode_logistic<const N: usize>(
        model: &crate::logistic::LogisticRegression<N>,
        writer: &mut PayloadWriter,
    ) -> InferenceResult<()> {
        for &weight in model.parameters().weight_slice() {
            writer.f64(weight)?;
        }

        writer.f64(model.bias())?;

        Ok(())
    }

    #[cfg(feature = "logistic")]
    fn decode_logistic<const N: usize>(
        header: ArtifactHeader,
        reader: &mut Reader<'_>,
    ) -> InferenceResult<crate::logistic::LogisticRegression<N>> {
        let weights = reader.f64_array::<N>()?;

        let bias = reader.f64()?;

        crate::logistic::LogisticRegression::try_new(
            header.experiment(),
            weights,
            bias,
            header.threshold_value(),
        )
    }

    // ============================================================
    // Gradient Boosting Resource Validation
    // ============================================================

    #[cfg(feature = "boosting")]
    fn boosting_payload_bytes<const N: usize>(
        model: &crate::boosting::GradientBoosting<N>,
    ) -> InferenceResult<usize> {
        let tree_headers = checked_resource_mul(
            ResourceKind::ArtifactBytes,
            model.tree_count(),
            size_of::<u32>(),
        )?;

        let nodes = checked_resource_mul(
            ResourceKind::ArtifactBytes,
            model.node_count(),
            ARTIFACT_TREE_NODE_BYTES,
        )?;

        // Initial score: 8 bytes.
        // Learning rate: 8 bytes.
        // Tree count: 4 bytes.

        checked_end(checked_end(20, tree_headers)?, nodes)
    }

    #[cfg(feature = "boosting")]
    fn validate_boosting_limits<const N: usize>(
        model: &crate::boosting::GradientBoosting<N>,
        limits: ArtifactLimits,
    ) -> InferenceResult<()> {
        validate_resource_limit(
            ResourceKind::TreeCount,
            model.tree_count(),
            limits.max_trees,
        )?;

        validate_resource_limit(
            ResourceKind::EnsembleNodeCount,
            model.node_count(),
            limits.max_total_nodes,
        )?;

        for (index, tree) in model.trees().iter().enumerate() {
            validate_resource_limit(
                ResourceKind::TreeNodeCount,
                tree.node_count(),
                limits.max_nodes_per_tree,
            )?;

            if tree.maximum_depth() > limits.max_tree_depth {
                return Err(InferenceError::TreeDepthExceeded {
                    tree: index,
                    maximum: limits.max_tree_depth,
                    actual: tree.maximum_depth(),
                });
            }
        }

        Ok(())
    }

    // ============================================================
    // Gradient Boosting Serialization
    // ============================================================

    #[cfg(feature = "boosting")]
    fn encode_boosting<const N: usize>(
        model: &crate::boosting::GradientBoosting<N>,
        writer: &mut PayloadWriter,
    ) -> InferenceResult<()> {
        use crate::boosting::TreeNode;

        writer.f64(model.initial_score())?;

        writer.f64(model.learning_rate())?;

        writer.u32(to_u32(model.tree_count())?)?;

        for tree in model.trees() {
            writer.u32(to_u32(tree.node_count())?)?;

            for node in tree.nodes() {
                match *node {
                    TreeNode::Split {
                        feature,
                        threshold,
                        left,
                        right,
                    } => {
                        writer.append(&[ARTIFACT_SPLIT_NODE_TAG, 0, 0, 0])?;

                        writer.u32(to_u32(feature)?)?;
                        writer.u32(to_u32(left)?)?;
                        writer.u32(to_u32(right)?)?;

                        writer.f64(threshold)?;
                    }

                    TreeNode::Leaf { value } => {
                        writer.append(&[ARTIFACT_LEAF_NODE_TAG, 0, 0, 0])?;

                        writer.u32(0)?;
                        writer.u32(0)?;
                        writer.u32(0)?;

                        writer.f64(value)?;
                    }
                }
            }
        }

        Ok(())
    }

    #[cfg(feature = "boosting")]
    fn decode_boosting<const N: usize>(
        header: ArtifactHeader,
        reader: &mut Reader<'_>,
        limits: ArtifactLimits,
    ) -> InferenceResult<crate::boosting::GradientBoosting<N>> {
        use crate::boosting::{
            BOOSTING_GLOBAL_PARAMETER_COUNT, GradientBoosting, TreeNode,
        };

        let initial_score = reader.f64()?;

        let learning_rate = reader.f64()?;

        let tree_count = to_usize(u64::from(reader.u32()?))?;

        if tree_count == 0 {
            return Err(InferenceError::InvalidTreeCount { actual: 0 });
        }

        validate_resource_limit(
            ResourceKind::TreeCount,
            tree_count,
            limits.max_trees,
        )?;

        // Every tree requires a node count and at least
        // one fixed-size node record.

        let minimum_tree_bytes = checked_resource_mul(
            ResourceKind::ArtifactBytes,
            tree_count,
            4 + ARTIFACT_TREE_NODE_BYTES,
        )?;

        if minimum_tree_bytes > reader.remaining() {
            return Err(metadata_error(ArtifactField::PayloadLength));
        }

        let mut trees = Vec::new();

        trees.try_reserve_exact(tree_count)?;

        let mut total_nodes = 0;

        for tree in 0..tree_count {
            let node_count = to_usize(u64::from(reader.u32()?))?;

            if node_count == 0 {
                return Err(InferenceError::InvalidNodeCount {
                    tree,
                    actual: 0,
                });
            }

            validate_resource_limit(
                ResourceKind::TreeNodeCount,
                node_count,
                limits.max_nodes_per_tree,
            )?;

            total_nodes = checked_resource_add(
                ResourceKind::EnsembleNodeCount,
                total_nodes,
                node_count,
            )?;

            validate_resource_limit(
                ResourceKind::EnsembleNodeCount,
                total_nodes,
                limits.max_total_nodes,
            )?;

            let parameter_count = checked_resource_add(
                ResourceKind::ParameterCount,
                total_nodes,
                BOOSTING_GLOBAL_PARAMETER_COUNT,
            )?;

            limits.validate_parameter_count(parameter_count)?;

            if parameter_count > header.parameter_count() {
                return Err(metadata_error(ArtifactField::ParameterCount));
            }

            let node_bytes = checked_resource_mul(
                ResourceKind::ArtifactBytes,
                node_count,
                ARTIFACT_TREE_NODE_BYTES,
            )?;

            if node_bytes > reader.remaining() {
                return Err(metadata_error(ArtifactField::PayloadLength));
            }

            let mut nodes = Vec::new();

            nodes.try_reserve_exact(node_count)?;

            for _ in 0..node_count {
                let tag = reader.u8()?;

                if reader.array::<3>()? != [0; 3] {
                    return Err(metadata_error(ArtifactField::TreeLayout));
                }

                let feature = reader.u32()?;

                let left = reader.u32()?;

                let right = reader.u32()?;

                let value = reader.f64()?;

                let node = match tag {
                    ARTIFACT_SPLIT_NODE_TAG => TreeNode::split(
                        to_usize(u64::from(feature))?,
                        value,
                        to_usize(u64::from(left))?,
                        to_usize(u64::from(right))?,
                    ),

                    ARTIFACT_LEAF_NODE_TAG => {
                        if feature != 0 || left != 0 || right != 0 {
                            return Err(metadata_error(
                                ArtifactField::TreeLayout,
                            ));
                        }

                        TreeNode::leaf(value)
                    }

                    _ => {
                        return Err(metadata_error(ArtifactField::TreeLayout));
                    }
                };

                nodes.push(node);
            }

            trees.push(nodes);
        }

        let parameter_count = checked_resource_add(
            ResourceKind::ParameterCount,
            total_nodes,
            BOOSTING_GLOBAL_PARAMETER_COUNT,
        )?;

        if parameter_count != header.parameter_count() {
            return Err(metadata_error(ArtifactField::ParameterCount));
        }

        GradientBoosting::try_new(
            header.experiment(),
            trees,
            initial_score,
            learning_rate,
            header.threshold_value(),
            limits.boosting_limits(),
        )
    }

    // ============================================================
    // Multilayer Perceptron Serialization
    // ============================================================

    #[cfg(feature = "mlp")]
    fn encode_mlp<const N: usize>(
        model: &crate::mlp::MultilayerPerceptron<N>,
        writer: &mut PayloadWriter,
    ) -> InferenceResult<()> {
        let parameters = model.parameters().as_slices();

        writer.f32_slice(parameters.first_weights)?;
        writer.f32_slice(parameters.first_biases)?;

        writer.f32_slice(parameters.second_weights)?;
        writer.f32_slice(parameters.second_biases)?;

        writer.f32_slice(parameters.output_weights)?;
        writer.f32_slice(parameters.output_biases)?;

        Ok(())
    }

    #[cfg(feature = "mlp")]
    fn decode_mlp<const N: usize>(
        header: ArtifactHeader,
        reader: &mut Reader<'_>,
    ) -> InferenceResult<crate::mlp::MultilayerPerceptron<N>> {
        use crate::mlp::{MlpParameterArrays, MultilayerPerceptron};

        let arrays = MlpParameterArrays {
            first_weights: reader.f32_matrix::<16, N>()?,
            first_biases: reader.f32_array::<16>()?,

            second_weights: reader.f32_matrix::<8, 16>()?,
            second_biases: reader.f32_array::<8>()?,

            output_weights: reader.f32_matrix::<1, 8>()?,
            output_biases: reader.f32_array::<1>()?,
        };

        MultilayerPerceptron::try_new(
            header.experiment(),
            arrays,
            header.threshold_value(),
        )
    }

    // ============================================================
    // Siamese CNN Serialization
    // ============================================================

    #[cfg(feature = "cnn")]
    fn encode_cnn(
        model: &crate::cnn::SiameseCnn,
        writer: &mut PayloadWriter,
    ) -> InferenceResult<()> {
        let parameters = model.parameters().as_slices();

        writer.f32_slice(parameters.embedding)?;

        writer.f32_slice(parameters.convolution_weights)?;

        writer.f32_slice(parameters.convolution_biases)?;

        writer.f32_slice(parameters.head_weights)?;

        writer.f32_slice(parameters.head_bias)?;

        Ok(())
    }

    #[cfg(feature = "cnn")]
    fn decode_cnn(
        header: ArtifactHeader,
        reader: &mut Reader<'_>,
    ) -> InferenceResult<crate::cnn::SiameseCnn> {
        use crate::cnn::{CnnParameterArrays, SiameseCnn};

        let embedding = reader.f32_matrix::<128, 16>()?;

        let mut convolution_weights = [[[0.0_f32; 3]; 16]; 32];

        for filter in &mut convolution_weights {
            *filter = reader.f32_matrix::<16, 3>()?;
        }

        let arrays = CnnParameterArrays {
            embedding,
            convolution_weights,
            convolution_biases: reader.f32_array::<32>()?,
            head_weights: reader.f32_array::<32>()?,
            head_bias: reader.f32()?,
        };

        SiameseCnn::try_new(
            arrays,
            header.vocabulary_digest,
            header.threshold_value(),
        )
    }

    // ============================================================
    // Unified Payload Size
    // ============================================================

    fn payload_bytes(
        model: &InferenceModel,
        limits: ArtifactLimits,
    ) -> InferenceResult<usize> {
        limits.validate_parameter_count(model.parameter_count())?;

        #[allow(unreachable_patterns)]
        match model {
            #[cfg(feature = "boosting")]
            InferenceModel::Boosting11(model) => {
                validate_boosting_limits(model, limits)?;

                boosting_payload_bytes(model)
            }

            #[cfg(feature = "boosting")]
            InferenceModel::Boosting22(model) => {
                validate_boosting_limits(model, limits)?;

                boosting_payload_bytes(model)
            }

            _ => Ok(model.parameter_payload_bytes()),
        }
    }

    // ============================================================
    // Unified Payload Serialization
    // ============================================================

    fn encode_payload(
        model: &InferenceModel,
        limits: ArtifactLimits,
    ) -> InferenceResult<Vec<u8>> {
        let expected = payload_bytes(model, limits)?;

        let mut writer = PayloadWriter::new(expected, limits)?;

        match model {
            #[cfg(feature = "logistic")]
            InferenceModel::Logistic11(model) => {
                encode_logistic(model, &mut writer)?;
            }

            #[cfg(feature = "logistic")]
            InferenceModel::Logistic22(model) => {
                encode_logistic(model, &mut writer)?;
            }

            #[cfg(feature = "boosting")]
            InferenceModel::Boosting11(model) => {
                encode_boosting(model, &mut writer)?;
            }

            #[cfg(feature = "boosting")]
            InferenceModel::Boosting22(model) => {
                encode_boosting(model, &mut writer)?;
            }

            #[cfg(feature = "mlp")]
            InferenceModel::Mlp11(model) => {
                encode_mlp(model, &mut writer)?;
            }

            #[cfg(feature = "mlp")]
            InferenceModel::Mlp22(model) => {
                encode_mlp(model, &mut writer)?;
            }

            #[cfg(feature = "cnn")]
            InferenceModel::Cnn(model) => {
                encode_cnn(model, &mut writer)?;
            }
        }

        writer.finish()
    }

    // ============================================================
    // Native Model Reconstruction
    // ============================================================

    fn decode_payload(
        view: ArtifactView<'_>,
        limits: ArtifactLimits,
    ) -> InferenceResult<InferenceModel> {
        let header = view.header();

        limits.validate_artifact_bytes(view.len())?;

        limits.validate_parameter_count(header.parameter_count())?;

        view.validate_model_enabled()?;

        let mut reader = Reader::new(view.payload(), ARTIFACT_HEADER_BYTES);

        #[allow(unreachable_patterns)]
        let model =
            match header.experiment() {
                #[cfg(feature = "logistic")]
                ExperimentId::E01 | ExperimentId::E04 => InferenceModel::from(
                    decode_logistic::<11>(header, &mut reader)?,
                ),

                #[cfg(feature = "logistic")]
                ExperimentId::E07 => InferenceModel::from(
                    decode_logistic::<22>(header, &mut reader)?,
                ),

                #[cfg(feature = "boosting")]
                ExperimentId::E02 | ExperimentId::E05 => InferenceModel::from(
                    decode_boosting::<11>(header, &mut reader, limits)?,
                ),

                #[cfg(feature = "boosting")]
                ExperimentId::E08 => InferenceModel::from(
                    decode_boosting::<22>(header, &mut reader, limits)?,
                ),

                #[cfg(feature = "mlp")]
                ExperimentId::E03 | ExperimentId::E06 => {
                    InferenceModel::from(decode_mlp::<11>(header, &mut reader)?)
                }

                #[cfg(feature = "mlp")]
                ExperimentId::E09 => {
                    InferenceModel::from(decode_mlp::<22>(header, &mut reader)?)
                }

                #[cfg(feature = "cnn")]
                ExperimentId::E10 => {
                    InferenceModel::from(decode_cnn(header, &mut reader)?)
                }

                _ => {
                    return Err(InferenceError::DisabledModel {
                        model: header.model_family(),
                    });
                }
            };

        reader.finish()?;

        // Independently confirm reconstructed metadata.

        if model.experiment() != header.experiment() {
            return Err(metadata_error(ArtifactField::Experiment));
        }

        if model.model_family() != header.model_family() {
            return Err(metadata_error(ArtifactField::ModelFamily));
        }

        if model.representation() != header.representation() {
            return Err(metadata_error(ArtifactField::Representation));
        }

        if model.feature_count() != header.feature_count() {
            return Err(metadata_error(ArtifactField::Dimensions));
        }

        if model.parameter_count() != header.parameter_count() {
            return Err(metadata_error(ArtifactField::ParameterCount));
        }

        if model.parameter_precision() != Some(header.parameter_precision()) {
            return Err(metadata_error(ArtifactField::NumericEncoding));
        }

        if model.threshold_value().to_bits()
            != header.threshold_value().to_bits()
        {
            return Err(metadata_error(ArtifactField::Threshold));
        }

        #[cfg(feature = "cnn")]
        if model.vocabulary_digest() != header.vocabulary_digest() {
            return Err(InferenceError::VocabularyMismatch);
        }

        Ok(model)
    }

    // ============================================================
    // Public Native Serialization
    // ============================================================

    /// Serializes a validated native inference model.
    ///
    /// The serialized representation is independent of native
    /// Rust memory layout.
    ///
    /// # Errors
    ///
    /// Returns a resource, allocation or metadata error.
    pub fn serialize_model(
        model: &InferenceModel,
        limits: ArtifactLimits,
    ) -> InferenceResult<ModelArtifact> {
        limits.validate_parameter_count(model.parameter_count())?;

        let precision = model
            .parameter_precision()
            .ok_or(metadata_error(ArtifactField::NumericEncoding))?;

        // Check wire cardinality before payload allocation.

        to_u32(model.parameter_count())?;

        to_u32(model.feature_count().unwrap_or(0))?;

        let payload = encode_payload(model, limits)?;

        #[cfg(feature = "cnn")]
        let vocabulary_digest =
            model.vocabulary_digest().copied().unwrap_or([0_u8; 32]);

        #[cfg(not(feature = "cnn"))]
        let vocabulary_digest = [0_u8; 32];

        let header = ArtifactHeader {
            experiment: model.experiment(),
            precision,
            feature_count: model.feature_count().unwrap_or(0),
            parameter_count: model.parameter_count(),
            payload_length: payload.len(),
            threshold: model.threshold(),
            vocabulary_digest,
        };

        let header_bytes = encode_header(header)?;

        let total = header.artifact_bytes()?;

        limits.validate_artifact_bytes(total)?;

        let mut bytes = Vec::new();

        bytes.try_reserve_exact(total)?;

        bytes.extend_from_slice(&header_bytes);

        bytes.extend_from_slice(&payload);

        let digest = sha256_digest(&bytes);

        bytes.extend_from_slice(&digest);

        ModelArtifact::try_from_bytes(bytes, limits)
    }

    /// Deserializes a complete native inference model artifact.
    ///
    /// Envelope integrity and native mathematical invariants
    /// are validated before returning the model.
    ///
    /// # Errors
    ///
    /// Returns an artifact, integrity, numerical, structural,
    /// disabled-model or resource error.
    pub fn deserialize_model(
        bytes: &[u8],
        limits: ArtifactLimits,
    ) -> InferenceResult<InferenceModel> {
        ArtifactView::parse(bytes, limits)?.decode(limits)
    }

    /// Deserializes a model using a trusted external digest.
    ///
    /// # Errors
    ///
    /// Returns an integrity, artifact or native model error.
    pub fn deserialize_verified_model(
        bytes: &[u8],
        expected: &ArtifactDigest,
        limits: ArtifactLimits,
    ) -> InferenceResult<InferenceModel> {
        ArtifactView::parse_verified(bytes, expected, limits)?.decode(limits)
    }

    /// Loads a native inference model from a filesystem path.
    ///
    /// # Errors
    ///
    /// Returns an I/O, artifact or native model error.
    pub fn load_model(
        path: impl AsRef<Path>,
        limits: ArtifactLimits,
    ) -> InferenceResult<InferenceModel> {
        let file = File::open(path)?;

        let bytes = read_bounded(file, limits)?;

        deserialize_model(&bytes, limits)
    }

    /// Loads a native model using a trusted external file digest.
    ///
    /// # Errors
    ///
    /// Returns an I/O, integrity or native model error.
    pub fn load_verified_model(
        path: impl AsRef<Path>,
        expected: &ArtifactDigest,
        limits: ArtifactLimits,
    ) -> InferenceResult<InferenceModel> {
        let file = File::open(path)?;

        let bytes = read_bounded(file, limits)?;

        deserialize_verified_model(&bytes, expected, limits)
    }

    // ============================================================
    // Borrowed Artifact Native Integration
    // ============================================================

    impl ArtifactView<'_> {
        /// Reconstructs the validated native inference model.
        ///
        /// A stricter resource policy may be applied during
        /// reconstruction.
        ///
        /// # Errors
        ///
        /// Returns an artifact or native model validation error.
        pub fn decode(
            self,
            limits: ArtifactLimits,
        ) -> InferenceResult<InferenceModel> {
            decode_payload(self, limits)
        }
    }

    // ============================================================
    // Owned Artifact Native Integration
    // ============================================================

    impl ModelArtifact {
        /// Serializes an existing validated native model.
        ///
        /// # Errors
        ///
        /// Returns a serialization or resource error.
        pub fn from_model(
            model: &InferenceModel,
            limits: ArtifactLimits,
        ) -> InferenceResult<Self> {
            serialize_model(model, limits)
        }

        /// Reconstructs the validated native inference model.
        ///
        /// # Errors
        ///
        /// Returns an artifact or native model validation error.
        pub fn decode(
            &self,
            limits: ArtifactLimits,
        ) -> InferenceResult<InferenceModel> {
            self.view(limits)?.decode(limits)
        }
    }

    // ============================================================
    // Unified Model Artifact Integration
    // ============================================================

    impl InferenceModel {
        /// Serializes this model into its canonical binary format.
        ///
        /// # Errors
        ///
        /// Returns a serialization or resource error.
        pub fn to_artifact(
            &self,
            limits: ArtifactLimits,
        ) -> InferenceResult<ModelArtifact> {
            serialize_model(self, limits)
        }

        /// Reconstructs a model from a complete binary artifact.
        ///
        /// # Errors
        ///
        /// Returns an artifact or native model validation error.
        pub fn from_artifact(
            bytes: &[u8],
            limits: ArtifactLimits,
        ) -> InferenceResult<Self> {
            deserialize_model(bytes, limits)
        }
    }
}

#[cfg(any(
    feature = "logistic",
    feature = "boosting",
    feature = "mlp",
    feature = "cnn",
))]
pub use native::{
    deserialize_model, deserialize_verified_model, load_model,
    load_verified_model, serialize_model,
};

// ================================================================
// Unit Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn limits() -> ArtifactLimits {
        ArtifactLimits::default()
    }

    // ============================================================
    // Independent Binary Fixtures
    // ============================================================

    // This fixture deliberately avoids native serialization.
    //
    // Artifact-only configurations can therefore verify binary
    // inspection independently of mathematical model support.

    fn logistic_fixture() -> Vec<u8> {
        let mut bytes = vec![0_u8; ARTIFACT_HEADER_BYTES];

        bytes[..8].copy_from_slice(b"AIVORAML");

        bytes[8..12].copy_from_slice(&1_u32.to_le_bytes());

        bytes[12..16].copy_from_slice(&INFERENCE_SCHEMA_VERSION.to_le_bytes());

        bytes[16..20]
            .copy_from_slice(&REPRESENTATION_SCHEMA_VERSION.to_le_bytes());

        bytes[20] = 1;
        bytes[21] = 0;
        bytes[22] = 0;
        bytes[23] = 2;

        bytes[24..28].copy_from_slice(&11_u32.to_le_bytes());

        bytes[28..32].copy_from_slice(&12_u32.to_le_bytes());

        bytes[32..40].copy_from_slice(&128_u64.to_le_bytes());

        bytes[40..48].copy_from_slice(&96_u64.to_le_bytes());

        bytes[48..56].copy_from_slice(&0.5_f64.to_le_bytes());

        bytes[88..120].copy_from_slice(&artifact_schema_digest());

        for _ in 0..11 {
            bytes.extend_from_slice(&0.0_f64.to_le_bytes());
        }

        bytes.extend_from_slice(&0.25_f64.to_le_bytes());

        let digest = sha256_digest(&bytes);

        bytes.extend_from_slice(&digest);

        bytes
    }

    fn reseal(bytes: &mut [u8]) {
        let offset = bytes.len() - ARTIFACT_DIGEST_BYTES;

        let digest = sha256_digest(&bytes[..offset]);

        bytes[offset..].copy_from_slice(&digest);
    }

    // ============================================================
    // Artifact Format Constants
    // ============================================================

    #[test]
    fn artifact_constants_match_wire_contract() {
        assert_eq!(ARTIFACT_MAGIC, *b"AIVORAML");
        assert_eq!(ARTIFACT_VERSION, 1);
        assert_eq!(ARTIFACT_HEADER_BYTES, 128);
        assert_eq!(ARTIFACT_DIGEST_BYTES, 32);
        assert_eq!(ARTIFACT_MIN_BYTES, 160);
        assert_eq!(ARTIFACT_TREE_NODE_BYTES, 24);
        assert_eq!(ARTIFACT_F32_ENCODING, 1);
        assert_eq!(ARTIFACT_F64_ENCODING, 2);
        assert_eq!(ARTIFACT_SPLIT_NODE_TAG, 0);
        assert_eq!(ARTIFACT_LEAF_NODE_TAG, 1);
    }

    #[test]
    fn default_resource_limits_match_research_architecture() {
        let policy = limits();

        assert_eq!(policy.max_artifact_bytes, 1024 * 1024);
        assert_eq!(policy.max_parameters, 16_384);
        assert_eq!(policy.max_trees, 128);
        assert_eq!(policy.max_nodes_per_tree, 31);
        assert_eq!(policy.max_total_nodes, 3968);
        assert_eq!(policy.max_tree_depth, 4);
    }

    #[test]
    fn canonical_experiment_wire_ids_round_trip() {
        for (index, experiment) in ExperimentId::ALL.into_iter().enumerate() {
            let wire = u8::try_from(index + 1).unwrap();

            assert_eq!(experiment_from_wire(wire).unwrap(), experiment,);

            assert_eq!(experiment_to_wire(experiment), wire,);
        }
    }

    #[test]
    fn invalid_experiment_wire_ids_are_rejected() {
        for value in [0, 11, 127, 255] {
            assert!(experiment_from_wire(value).is_err());
        }
    }

    #[test]
    fn canonical_model_family_wire_ids_are_correct() {
        assert_eq!(model_to_wire(ModelFamily::LogisticRegression), 0,);

        assert_eq!(model_to_wire(ModelFamily::GradientBoosting), 1,);

        assert_eq!(model_to_wire(ModelFamily::MultilayerPerceptron), 2,);

        assert_eq!(model_to_wire(ModelFamily::SiameseCnn), 3,);
    }

    #[test]
    fn canonical_representation_wire_ids_are_correct() {
        assert_eq!(
            representation_to_wire(RepresentationKind::Lexical,).unwrap(),
            0,
        );

        assert_eq!(
            representation_to_wire(RepresentationKind::Structural,).unwrap(),
            1,
        );

        assert_eq!(
            representation_to_wire(RepresentationKind::Hybrid,).unwrap(),
            2,
        );

        assert_eq!(
            representation_to_wire(RepresentationKind::SequencePair,).unwrap(),
            3,
        );
    }

    #[test]
    fn numerical_precision_wire_ids_round_trip() {
        for precision in [NumericPrecision::F32, NumericPrecision::F64] {
            let wire = precision_to_wire(precision).unwrap();

            assert_eq!(precision_from_wire(wire).unwrap(), precision,);
        }
    }

    // ============================================================
    // SHA-256 Integrity
    // ============================================================

    #[test]
    fn sha256_matches_independent_known_vector() {
        assert_eq!(
            sha256_digest(b"abc"),
            [
                0xba, 0x78, 0x16, 0xbf, 0x8f, 0x01, 0xcf, 0xea, 0x41, 0x41,
                0x40, 0xde, 0x5d, 0xae, 0x22, 0x23, 0xb0, 0x03, 0x61, 0xa3,
                0x96, 0x17, 0x7a, 0x9c, 0xb4, 0x10, 0xff, 0x61, 0xf2, 0x00,
                0x15, 0xad,
            ],
        );
    }

    #[test]
    fn sha256_empty_input_matches_known_vector() {
        assert_eq!(
            sha256_digest(b""),
            [
                0xe3, 0xb0, 0xc4, 0x42, 0x98, 0xfc, 0x1c, 0x14, 0x9a, 0xfb,
                0xf4, 0xc8, 0x99, 0x6f, 0xb9, 0x24, 0x27, 0xae, 0x41, 0xe4,
                0x64, 0x9b, 0x93, 0x4c, 0xa4, 0x95, 0x99, 0x1b, 0x78, 0x52,
                0xb8, 0x55,
            ],
        );
    }

    #[test]
    fn schema_digest_is_deterministic() {
        let expected = artifact_schema_digest();

        for _ in 0..32 {
            assert_eq!(artifact_schema_digest(), expected,);
        }
    }

    #[test]
    fn embedded_and_complete_digests_are_distinct() {
        let bytes = logistic_fixture();

        let view = ArtifactView::parse(&bytes, limits()).unwrap();

        let offset = bytes.len() - ARTIFACT_DIGEST_BYTES;

        assert_eq!(view.embedded_digest(), &sha256_digest(&bytes[..offset]),);

        assert_eq!(view.file_digest(), sha256_digest(&bytes),);

        assert_ne!(*view.embedded_digest(), view.file_digest(),);
    }

    #[test]
    fn modified_payload_is_rejected_by_integrity_check() {
        let mut bytes = logistic_fixture();

        bytes[128] ^= 1;

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::IntegrityMismatch)
        ));
    }

    #[test]
    fn modified_digest_is_rejected() {
        let mut bytes = logistic_fixture();

        let last = bytes.len() - 1;

        bytes[last] ^= 1;

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::IntegrityMismatch)
        ));
    }

    #[test]
    fn trusted_external_digest_is_accepted() {
        let bytes = logistic_fixture();

        let digest = sha256_digest(&bytes);

        assert!(
            ArtifactView::parse_verified(&bytes, &digest, limits(),).is_ok()
        );
    }

    #[test]
    fn incorrect_external_digest_is_rejected() {
        let bytes = logistic_fixture();

        let mut digest = sha256_digest(&bytes);

        digest[0] ^= 1;

        assert!(matches!(
            ArtifactView::parse_verified(&bytes, &digest, limits(),),
            Err(InferenceError::IntegrityMismatch)
        ));
    }

    #[test]
    fn resealed_modification_fails_trusted_digest() {
        let mut bytes = logistic_fixture();

        let digest = sha256_digest(&bytes);

        bytes[128] ^= 1;

        reseal(&mut bytes);

        assert!(ArtifactView::parse(&bytes, limits()).is_ok());

        assert!(matches!(
            ArtifactView::parse_verified(&bytes, &digest, limits(),),
            Err(InferenceError::IntegrityMismatch)
        ));
    }

    // ============================================================
    // Valid Artifact Envelope
    // ============================================================

    #[test]
    fn independent_logistic_envelope_is_accepted() {
        let bytes = logistic_fixture();

        let artifact = ArtifactView::parse(&bytes, limits()).unwrap();

        let header = artifact.header();

        assert_eq!(header.version(), 1);
        assert_eq!(header.experiment(), ExperimentId::E01);
        assert_eq!(header.feature_count(), Some(11));
        assert_eq!(header.parameter_count(), 12);
        assert_eq!(header.payload_offset(), 128);
        assert_eq!(header.payload_length(), 96);
        assert_eq!(header.threshold_value(), 0.5);
        assert_eq!(header.artifact_bytes().unwrap(), 256);
        assert_eq!(artifact.len(), 256);

        assert!(!artifact.is_empty());

        assert_eq!(header.parameter_precision(), NumericPrecision::F64,);

        assert_eq!(header.model_family(), ModelFamily::LogisticRegression,);

        assert_eq!(header.representation(), RepresentationKind::Lexical,);

        assert_eq!(header.vocabulary_digest(), None);

        assert!(!header.requires_vocabulary());
    }

    #[test]
    fn payload_borrows_original_storage() {
        let bytes = logistic_fixture();

        let view = ArtifactView::parse(&bytes, limits()).unwrap();

        assert_eq!(
            view.payload().as_ptr(),
            bytes[ARTIFACT_HEADER_BYTES..].as_ptr(),
        );
    }

    #[test]
    fn artifact_view_preserves_original_bytes() {
        let bytes = logistic_fixture();

        let view = ArtifactView::parse(&bytes, limits()).unwrap();

        assert_eq!(view.as_bytes(), bytes.as_slice());

        assert_eq!(view.as_bytes().as_ptr(), bytes.as_ptr(),);
    }

    #[test]
    fn artifact_inspection_does_not_require_model_feature() {
        let bytes = logistic_fixture();

        let header = inspect_artifact(&bytes, limits()).unwrap();

        assert_eq!(header.experiment(), ExperimentId::E01);

        assert_eq!(header.is_model_enabled(), cfg!(feature = "logistic"),);
    }

    // ============================================================
    // Invalid Artifact Boundaries
    // ============================================================

    #[test]
    fn every_truncated_prefix_is_rejected() {
        let bytes = logistic_fixture();

        for length in 0..bytes.len() {
            assert!(
                ArtifactView::parse(&bytes[..length], limits(),).is_err(),
                "accepted truncated prefix of length {length}",
            );
        }
    }

    #[test]
    fn trailing_bytes_are_rejected() {
        let mut bytes = logistic_fixture();

        bytes.push(0);

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::TrailingArtifactData { count: 1 })
        ));
    }

    #[test]
    fn invalid_payload_offset_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[32..40].copy_from_slice(&129_u64.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMetadata {
                field: ArtifactField::PayloadOffset,
            })
        ));
    }

    #[test]
    fn invalid_fixed_payload_length_is_rejected() {
        for length in [0_u64, 1, 95, 97, 128] {
            let mut bytes = logistic_fixture();

            bytes[40..48].copy_from_slice(&length.to_le_bytes());

            reseal(&mut bytes);

            assert!(matches!(
                ArtifactView::parse(&bytes, limits()),
                Err(InferenceError::InvalidArtifactMetadata {
                    field: ArtifactField::PayloadLength,
                })
            ));
        }
    }

    #[test]
    fn maximum_payload_length_cannot_overflow() {
        let mut bytes = logistic_fixture();

        bytes[40..48].copy_from_slice(&u64::MAX.to_le_bytes());

        reseal(&mut bytes);

        assert!(ArtifactView::parse(&bytes, limits()).is_err());
    }

    // ============================================================
    // Artifact Identity Validation
    // ============================================================

    #[test]
    fn invalid_magic_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[0] ^= 1;

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMagic)
        ));
    }

    #[test]
    fn unsupported_version_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[8..12].copy_from_slice(&2_u32.to_le_bytes());

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::UnsupportedArtifactVersion { actual: 2 })
        ));
    }

    #[test]
    fn incorrect_inference_schema_version_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[12..16].copy_from_slice(&u32::MAX.to_le_bytes());

        reseal(&mut bytes);

        assert!(ArtifactView::parse(&bytes, limits()).is_err());
    }

    #[test]
    fn incorrect_representation_schema_version_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[16..20].copy_from_slice(&u32::MAX.to_le_bytes());

        reseal(&mut bytes);

        assert!(ArtifactView::parse(&bytes, limits()).is_err());
    }

    #[test]
    fn invalid_experiment_identifier_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[20] = 255;

        reseal(&mut bytes);

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMetadata {
                field: ArtifactField::Experiment,
            })
        ));
    }

    #[test]
    fn model_family_mismatch_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[21] = 1;

        reseal(&mut bytes);

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMetadata {
                field: ArtifactField::ModelFamily,
            })
        ));
    }

    #[test]
    fn equal_dimension_representation_mismatch_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[22] = 1;

        reseal(&mut bytes);

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMetadata {
                field: ArtifactField::Representation,
            })
        ));
    }

    #[test]
    fn unsupported_precision_encoding_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[23] = 255;

        reseal(&mut bytes);

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::UnsupportedNumericEncoding { actual: 255 })
        ));
    }

    #[test]
    fn incorrect_model_precision_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[23] = ARTIFACT_F32_ENCODING;

        reseal(&mut bytes);

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMetadata {
                field: ArtifactField::NumericEncoding,
            })
        ));
    }

    #[test]
    fn incorrect_feature_count_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[24..28].copy_from_slice(&22_u32.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMetadata {
                field: ArtifactField::Dimensions,
            })
        ));
    }

    #[test]
    fn incorrect_parameter_count_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[28..32].copy_from_slice(&13_u32.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMetadata {
                field: ArtifactField::ParameterCount,
            })
        ));
    }

    #[test]
    fn incorrect_schema_identity_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[88] ^= 1;

        reseal(&mut bytes);

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMetadata {
                field: ArtifactField::RepresentationSpecification,
            })
        ));
    }

    #[test]
    fn nonzero_reserved_header_bytes_are_rejected() {
        for index in 120..128 {
            let mut bytes = logistic_fixture();

            bytes[index] = 1;

            reseal(&mut bytes);

            assert!(ArtifactView::parse(&bytes, limits(),).is_err());
        }
    }

    // ============================================================
    // Threshold and Vocabulary Metadata
    // ============================================================

    #[test]
    fn invalid_thresholds_are_rejected() {
        for value in [-0.1_f64, 1.1, f64::NAN, f64::INFINITY, f64::NEG_INFINITY]
        {
            let mut bytes = logistic_fixture();

            bytes[48..56].copy_from_slice(&value.to_le_bytes());

            reseal(&mut bytes);

            assert!(matches!(
                ArtifactView::parse(&bytes, limits()),
                Err(InferenceError::InvalidThreshold)
            ));
        }
    }

    #[test]
    fn threshold_endpoints_are_accepted() {
        for value in [0.0_f64, 1.0] {
            let mut bytes = logistic_fixture();

            bytes[48..56].copy_from_slice(&value.to_le_bytes());

            reseal(&mut bytes);

            let header = inspect_artifact(&bytes, limits()).unwrap();

            assert_eq!(header.threshold_value().to_bits(), value.to_bits(),);
        }
    }

    #[test]
    fn noncnn_vocabulary_digest_is_rejected() {
        let mut bytes = logistic_fixture();

        bytes[56] = 1;

        reseal(&mut bytes);

        assert!(matches!(
            ArtifactView::parse(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMetadata {
                field: ArtifactField::VocabularyDigest,
            })
        ));
    }

    #[test]
    fn handcrafted_artifact_rejects_vocabulary_validation() {
        let bytes = logistic_fixture();

        let view = ArtifactView::parse(&bytes, limits()).unwrap();

        assert!(matches!(
            view.validate_vocabulary(&[0_u8; 32]),
            Err(InferenceError::VocabularyMismatch)
        ));
    }

    // ============================================================
    // Resource Limit Validation
    // ============================================================

    #[test]
    fn exact_artifact_size_limit_is_accepted() {
        let bytes = logistic_fixture();

        let policy = ArtifactLimits {
            max_artifact_bytes: bytes.len(),
            ..limits()
        };

        assert!(ArtifactView::parse(&bytes, policy).is_ok());
    }

    #[test]
    fn excessive_artifact_size_is_rejected() {
        let bytes = logistic_fixture();

        let policy = ArtifactLimits {
            max_artifact_bytes: bytes.len() - 1,
            ..limits()
        };

        assert!(matches!(
            ArtifactView::parse(&bytes, policy),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::ArtifactBytes,
                ..
            })
        ));
    }

    #[test]
    fn excessive_parameter_count_is_rejected() {
        let bytes = logistic_fixture();

        let policy = ArtifactLimits {
            max_parameters: 11,
            ..limits()
        };

        assert!(matches!(
            ArtifactView::parse(&bytes, policy),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::ParameterCount,
                ..
            })
        ));
    }

    #[test]
    fn exact_parameter_limit_is_accepted() {
        let bytes = logistic_fixture();

        let policy = ArtifactLimits {
            max_parameters: 12,
            ..limits()
        };

        assert!(ArtifactView::parse(&bytes, policy).is_ok());
    }

    #[test]
    fn bounded_stream_rejects_excessive_input() {
        let bytes = vec![0_u8; 8193];

        let policy = ArtifactLimits {
            max_artifact_bytes: 8192,
            ..limits()
        };

        assert!(matches!(
            ModelArtifact::read_from(bytes.as_slice(), policy,),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::ArtifactBytes,
                ..
            })
        ));
    }

    #[test]
    fn bounded_stream_accepts_exact_limit() {
        let bytes = logistic_fixture();

        let policy = ArtifactLimits {
            max_artifact_bytes: bytes.len(),
            ..limits()
        };

        let artifact =
            ModelArtifact::read_from(bytes.as_slice(), policy).unwrap();

        assert_eq!(artifact.as_bytes(), bytes.as_slice());
    }

    #[test]
    fn zero_stream_limit_rejects_nonempty_input() {
        let policy = ArtifactLimits {
            max_artifact_bytes: 0,
            ..limits()
        };

        assert!(matches!(
            read_bounded([1_u8].as_slice(), policy),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::ArtifactBytes,
                maximum: 0,
                actual: 1,
            })
        ));
    }

    #[test]
    fn stream_reading_retries_interrupted_operations() {
        struct InterruptedOnce<'a> {
            bytes: &'a [u8],
            interrupted: bool,
        }

        impl Read for InterruptedOnce<'_> {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                if !self.interrupted {
                    self.interrupted = true;

                    return Err(std::io::Error::from(
                        std::io::ErrorKind::Interrupted,
                    ));
                }

                self.bytes.read(buffer)
            }
        }

        let bytes = logistic_fixture();

        let reader = InterruptedOnce {
            bytes: &bytes,
            interrupted: false,
        };

        let artifact = ModelArtifact::read_from(reader, limits()).unwrap();

        assert_eq!(artifact.as_bytes(), bytes.as_slice());
    }

    #[test]
    fn invalid_reader_count_is_rejected_without_panicking() {
        struct InvalidReader;

        impl Read for InvalidReader {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                Ok(buffer.len() + 1)
            }
        }

        assert!(matches!(
            read_bounded(InvalidReader, limits()),
            Err(InferenceError::ArtifactIo(_))
        ));
    }

    // ============================================================
    // Owned Artifact Operations
    // ============================================================

    #[test]
    fn owned_artifact_round_trip_preserves_bytes() {
        let bytes = logistic_fixture();

        let artifact =
            ModelArtifact::try_from_bytes(bytes.clone(), limits()).unwrap();

        assert_eq!(artifact.as_bytes(), bytes.as_slice());

        assert_eq!(artifact.into_bytes(), bytes);
    }

    #[test]
    fn owned_artifact_copy_is_independent() {
        let mut bytes = logistic_fixture();

        let artifact =
            ModelArtifact::try_copy_from_slice(&bytes, limits()).unwrap();

        bytes[0] ^= 1;

        assert_ne!(artifact.as_bytes(), bytes.as_slice());

        assert!(artifact.view(limits()).is_ok());
    }

    #[test]
    fn owned_artifact_supports_as_ref() {
        let bytes = logistic_fixture();

        let artifact =
            ModelArtifact::try_from_bytes(bytes.clone(), limits()).unwrap();

        let borrowed: &[u8] = artifact.as_ref();

        assert_eq!(borrowed, bytes.as_slice());
    }

    #[test]
    fn owned_artifact_verified_construction_preserves_digest() {
        let bytes = logistic_fixture();

        let digest = sha256_digest(&bytes);

        let artifact =
            ModelArtifact::try_from_verified_bytes(bytes, &digest, limits())
                .unwrap();

        assert_eq!(artifact.file_digest(), digest);
    }

    #[test]
    fn artifact_stream_round_trip_preserves_bytes() {
        let bytes = logistic_fixture();

        let artifact =
            ModelArtifact::read_from(bytes.as_slice(), limits()).unwrap();

        let mut output = Vec::new();

        artifact.write_to(&mut output).unwrap();

        assert_eq!(output, bytes);
    }

    #[test]
    fn artifact_write_errors_are_propagated() {
        struct FailingWriter;

        impl Write for FailingWriter {
            fn write(&mut self, _bytes: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::from(std::io::ErrorKind::BrokenPipe))
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let artifact =
            ModelArtifact::try_from_bytes(logistic_fixture(), limits())
                .unwrap();

        assert!(matches!(
            artifact.write_to(FailingWriter),
            Err(InferenceError::ArtifactIo(_))
        ));
    }

    #[test]
    fn artifact_debug_does_not_include_payload() {
        let artifact =
            ModelArtifact::try_from_bytes(logistic_fixture(), limits())
                .unwrap();

        let diagnostic = format!("{artifact:?}");

        assert!(diagnostic.contains("artifact_bytes"));

        assert!(!diagnostic.contains("bytes: ["));
    }

    #[test]
    fn owned_artifact_revalidation_enforces_stricter_limits() {
        let artifact =
            ModelArtifact::try_from_bytes(logistic_fixture(), limits())
                .unwrap();

        let policy = ArtifactLimits {
            max_parameters: 1,
            ..limits()
        };

        assert!(artifact.view(policy).is_err());
    }

    // ============================================================
    // Logistic Regression Reconstruction
    // ============================================================

    #[cfg(feature = "logistic")]
    #[test]
    fn independent_logistic_fixture_executes_correctly() {
        let model = deserialize_model(&logistic_fixture(), limits()).unwrap();

        let output = model
            .forward_features(RepresentationKind::Lexical, &[0.0; 11])
            .unwrap();

        assert_eq!(output.logit(), 0.25);

        assert!(output.is_positive());
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn logistic_artifact_matches_independent_wire_fixture() {
        let native =
            crate::logistic::lexical_logistic_regression([0.0; 11], 0.25, 0.5)
                .unwrap();

        let model = crate::model::InferenceModel::from(native);

        let artifact = serialize_model(&model, limits()).unwrap();

        assert_eq!(artifact.as_bytes(), logistic_fixture().as_slice(),);
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn logistic_round_trip_preserves_native_model() {
        let native = crate::logistic::lexical_logistic_regression(
            [0.125; 11],
            -0.25,
            0.625,
        )
        .unwrap();

        let model = crate::model::InferenceModel::from(native);

        let artifact = model.to_artifact(limits()).unwrap();

        let decoded = artifact.decode(limits()).unwrap();

        assert_eq!(decoded, model);

        let features = [0.75; 11];

        assert_eq!(
            decoded
                .forward_features(RepresentationKind::Lexical, &features,)
                .unwrap(),
            model
                .forward_features(RepresentationKind::Lexical, &features,)
                .unwrap(),
        );
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn nonfinite_logistic_parameter_is_rejected_after_integrity() {
        let mut bytes = logistic_fixture();

        bytes[128..136].copy_from_slice(&f64::NAN.to_le_bytes());

        reseal(&mut bytes);

        assert!(ArtifactView::parse(&bytes, limits()).is_ok());

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::NonFiniteParameter { .. })
        ));
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn logistic_artifact_preserves_signed_zero_bits() {
        let native =
            crate::logistic::lexical_logistic_regression([-0.0; 11], -0.0, 0.5)
                .unwrap();

        let model = crate::model::InferenceModel::from(native);

        let artifact = model.to_artifact(limits()).unwrap();

        let decoded = artifact.decode(limits()).unwrap();

        let native = decoded.as_logistic11().unwrap();

        assert_eq!(native.bias().to_bits(), (-0.0_f64).to_bits(),);

        for &weight in native.parameters().weight_slice() {
            assert_eq!(weight.to_bits(), (-0.0_f64).to_bits(),);
        }
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn repeated_serialization_is_bytewise_deterministic() {
        let model = deserialize_model(&logistic_fixture(), limits()).unwrap();

        let first = serialize_model(&model, limits()).unwrap();

        for _ in 0..32 {
            let actual = serialize_model(&model, limits()).unwrap();

            assert_eq!(actual, first);
        }
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn verified_model_deserialization_preserves_native_output() {
        let bytes = logistic_fixture();

        let digest = sha256_digest(&bytes);

        let verified =
            deserialize_verified_model(&bytes, &digest, limits()).unwrap();

        let ordinary = deserialize_model(&bytes, limits()).unwrap();

        assert_eq!(verified, ordinary);
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn borrowed_view_enforces_stricter_decoding_limits() {
        let bytes = logistic_fixture();

        let view = ArtifactView::parse(&bytes, limits()).unwrap();

        let policy = ArtifactLimits {
            max_parameters: 11,
            ..limits()
        };

        assert!(matches!(
            view.decode(policy),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::ParameterCount,
                ..
            })
        ));
    }

    #[cfg(feature = "logistic")]
    #[test]
    fn serialization_enforces_artifact_size_limit() {
        let model = deserialize_model(&logistic_fixture(), limits()).unwrap();

        let policy = ArtifactLimits {
            max_artifact_bytes: 255,
            ..limits()
        };

        assert!(matches!(
            serialize_model(&model, policy),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::ArtifactBytes,
                ..
            })
        ));
    }

    // ============================================================
    // Gradient Boosting Reconstruction
    // ============================================================

    #[cfg(feature = "boosting")]
    fn boosting_fixture() -> crate::model::InferenceModel {
        use crate::boosting::{
            BoostingLimits, TreeNode, lexical_gradient_boosting,
        };

        let trees = vec![
            vec![
                TreeNode::split(0, 0.5, 1, 2),
                TreeNode::leaf(-2.0),
                TreeNode::leaf(2.0),
            ],
            vec![TreeNode::leaf(0.25)],
        ];

        let native = lexical_gradient_boosting(
            trees,
            -0.25,
            0.125,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        crate::model::InferenceModel::from(native)
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn boosting_round_trip_preserves_tree_topology() {
        let model = boosting_fixture();

        let artifact = model.to_artifact(limits()).unwrap();

        let decoded = artifact.decode(limits()).unwrap();

        assert_eq!(decoded, model);

        let tree = decoded.as_boosting11().unwrap().tree(0).unwrap();

        assert_eq!(tree.node_count(), 3);

        assert_eq!(tree.node(0).unwrap().children(), Some((1, 2)),);
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn boosting_payload_size_includes_integer_topology() {
        let model = boosting_fixture();

        let artifact = model.to_artifact(limits()).unwrap();

        let header = artifact.view(limits()).unwrap().header();

        // 20 global bytes.
        //  8 tree-header bytes.
        // 96 node-record bytes.

        assert_eq!(header.payload_length(), 124);
        assert_eq!(header.parameter_count(), 6);
        assert_eq!(model.parameter_payload_bytes(), 48);
        assert_eq!(artifact.len(), 284);
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn boosting_round_trip_preserves_split_boundaries() {
        let model = boosting_fixture();

        let decoded = model
            .to_artifact(limits())
            .unwrap()
            .decode(limits())
            .unwrap();

        for value in [0.25, 0.5, 0.75] {
            let features = [value; 11];

            assert_eq!(
                model
                    .forward_features(RepresentationKind::Lexical, &features,)
                    .unwrap(),
                decoded
                    .forward_features(RepresentationKind::Lexical, &features,)
                    .unwrap(),
            );
        }
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn excessive_boosting_tree_count_is_rejected() {
        let mut bytes = boosting_fixture()
            .to_artifact(limits())
            .unwrap()
            .into_bytes();

        bytes[144..148].copy_from_slice(&u32::MAX.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::TreeCount,
                ..
            })
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn empty_boosting_ensemble_is_rejected() {
        let mut bytes = boosting_fixture()
            .to_artifact(limits())
            .unwrap()
            .into_bytes();

        bytes[144..148].copy_from_slice(&0_u32.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::InvalidTreeCount { actual: 0 })
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn excessive_boosting_node_count_is_rejected() {
        let mut bytes = boosting_fixture()
            .to_artifact(limits())
            .unwrap()
            .into_bytes();

        bytes[148..152].copy_from_slice(&u32::MAX.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::TreeNodeCount,
                ..
            })
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn empty_boosting_tree_is_rejected() {
        let mut bytes = boosting_fixture()
            .to_artifact(limits())
            .unwrap()
            .into_bytes();

        bytes[148..152].copy_from_slice(&0_u32.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::InvalidNodeCount { tree: 0, actual: 0 })
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn unknown_tree_node_tag_is_rejected() {
        let mut bytes = boosting_fixture()
            .to_artifact(limits())
            .unwrap()
            .into_bytes();

        bytes[152] = 255;

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMetadata {
                field: ArtifactField::TreeLayout,
            })
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn nonzero_tree_reserved_bytes_are_rejected() {
        for index in 153..156 {
            let mut bytes = boosting_fixture()
                .to_artifact(limits())
                .unwrap()
                .into_bytes();

            bytes[index] = 1;

            reseal(&mut bytes);

            assert!(matches!(
                deserialize_model(&bytes, limits()),
                Err(InferenceError::InvalidArtifactMetadata {
                    field: ArtifactField::TreeLayout,
                })
            ));
        }
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn malformed_tree_child_is_rejected_by_native_validation() {
        let mut bytes = boosting_fixture()
            .to_artifact(limits())
            .unwrap()
            .into_bytes();

        bytes[160..164].copy_from_slice(&999_u32.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::InvalidChildIndex { .. })
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn leaf_cannot_contain_hidden_topology() {
        let mut bytes = boosting_fixture()
            .to_artifact(limits())
            .unwrap()
            .into_bytes();

        // First leaf begins at byte 176.
        // Its left-child field begins at byte 184.

        bytes[184..188].copy_from_slice(&1_u32.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::InvalidArtifactMetadata {
                field: ArtifactField::TreeLayout,
            })
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn nonfinite_tree_threshold_is_rejected() {
        let mut bytes = boosting_fixture()
            .to_artifact(limits())
            .unwrap()
            .into_bytes();

        bytes[168..176].copy_from_slice(&f64::NAN.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::NonFiniteParameter { .. })
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn invalid_boosting_learning_rate_is_rejected() {
        let mut bytes = boosting_fixture()
            .to_artifact(limits())
            .unwrap()
            .into_bytes();

        bytes[136..144].copy_from_slice(&0.0_f64.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::InvalidLearningRate)
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn mismatched_boosting_parameter_count_is_rejected() {
        for count in [5_u32, 7_u32] {
            let mut bytes = boosting_fixture()
                .to_artifact(limits())
                .unwrap()
                .into_bytes();

            bytes[28..32].copy_from_slice(&count.to_le_bytes());

            reseal(&mut bytes);

            assert!(matches!(
                deserialize_model(&bytes, limits()),
                Err(InferenceError::InvalidArtifactMetadata {
                    field: ArtifactField::ParameterCount,
                })
            ));
        }
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn stricter_tree_depth_policy_is_enforced() {
        let artifact = boosting_fixture().to_artifact(limits()).unwrap();

        let policy = ArtifactLimits {
            max_tree_depth: 0,
            ..limits()
        };

        assert!(matches!(
            artifact.decode(policy),
            Err(InferenceError::TreeDepthExceeded { .. })
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn stricter_total_node_limit_is_enforced() {
        let artifact = boosting_fixture().to_artifact(limits()).unwrap();

        let policy = ArtifactLimits {
            max_total_nodes: 3,
            ..limits()
        };

        assert!(matches!(
            artifact.decode(policy),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::EnsembleNodeCount,
                ..
            })
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn serialization_rejects_excessive_ensemble_resources() {
        let model = boosting_fixture();

        let policy = ArtifactLimits {
            max_trees: 1,
            ..limits()
        };

        assert!(matches!(
            serialize_model(&model, policy),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::TreeCount,
                ..
            })
        ));
    }

    #[cfg(feature = "boosting")]
    #[test]
    fn maximum_research_ensemble_round_trips() {
        use crate::boosting::{
            BoostingLimits, TreeNode, lexical_gradient_boosting,
        };

        let full_tree: Vec<_> = (0..31)
            .map(|index| {
                if index < 15 {
                    TreeNode::split(0, 0.5, index * 2 + 1, index * 2 + 2)
                } else {
                    TreeNode::leaf(1.0)
                }
            })
            .collect();

        let native = lexical_gradient_boosting(
            vec![full_tree; 128],
            0.0,
            0.125,
            0.5,
            BoostingLimits::default(),
        )
        .unwrap();

        let model = crate::model::InferenceModel::from(native);

        let artifact = model.to_artifact(limits()).unwrap();

        assert_eq!(artifact.len(), 95_924);

        let decoded = artifact.decode(limits()).unwrap();

        assert_eq!(decoded, model);

        let output = decoded
            .forward_features(RepresentationKind::Lexical, &[0.0; 11])
            .unwrap();

        assert_eq!(output.logit(), 16.0);
    }

    // ============================================================
    // Multilayer Perceptron Reconstruction
    // ============================================================

    #[cfg(feature = "mlp")]
    #[test]
    fn mlp_round_trip_preserves_every_parameter_group() {
        use crate::mlp::{MlpParameterArrays, lexical_mlp};

        let mut arrays = MlpParameterArrays::<11>::zeros();

        arrays.first_weights[0][0] = 0.125;
        arrays.first_biases[0] = 0.25;

        arrays.second_weights[0][0] = 0.5;
        arrays.second_biases[0] = 0.125;

        arrays.output_weights[0][0] = 2.0;
        arrays.output_biases[0] = -0.25;

        let native = lexical_mlp(arrays, 0.625).unwrap();

        let model = crate::model::InferenceModel::from(native);

        let artifact = model.to_artifact(limits()).unwrap();

        let decoded = artifact.decode(limits()).unwrap();

        assert_eq!(decoded, model);

        let header = artifact.view(limits()).unwrap().header();

        assert_eq!(header.payload_length(), 1348);
        assert_eq!(artifact.len(), 1508);

        let input = [0.5; 11];

        assert_eq!(
            decoded
                .forward_features(RepresentationKind::Lexical, &input,)
                .unwrap(),
            model
                .forward_features(RepresentationKind::Lexical, &input,)
                .unwrap(),
        );
    }

    #[cfg(feature = "mlp")]
    #[test]
    fn mlp_threshold_retains_double_precision() {
        let threshold = f64::from_bits(0.5_f64.to_bits() + 1);

        let native = crate::mlp::lexical_mlp(
            crate::mlp::MlpParameterArrays::zeros(),
            threshold,
        )
        .unwrap();

        let model = crate::model::InferenceModel::from(native);

        let decoded = model
            .to_artifact(limits())
            .unwrap()
            .decode(limits())
            .unwrap();

        assert_eq!(decoded.threshold_value().to_bits(), threshold.to_bits(),);

        assert!(
            decoded
                .forward_features(RepresentationKind::Lexical, &[0.0; 11],)
                .unwrap()
                .is_negative()
        );
    }

    #[cfg(feature = "mlp")]
    #[test]
    fn mlp_nonfinite_weight_is_rejected() {
        let native = crate::mlp::lexical_mlp(
            crate::mlp::MlpParameterArrays::zeros(),
            0.5,
        )
        .unwrap();

        let model = crate::model::InferenceModel::from(native);

        let mut bytes = model.to_artifact(limits()).unwrap().into_bytes();

        bytes[128..132].copy_from_slice(&f32::NAN.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::NonFiniteParameter { .. })
        ));
    }

    #[cfg(feature = "mlp")]
    #[test]
    fn hybrid_mlp_uses_canonical_artifact_size() {
        let native = crate::mlp::hybrid_mlp(
            crate::mlp::MlpParameterArrays::zeros(),
            0.5,
        )
        .unwrap();

        let model = crate::model::InferenceModel::from(native);

        let artifact = model.to_artifact(limits()).unwrap();

        let header = artifact.view(limits()).unwrap().header();

        assert_eq!(header.parameter_count(), 513);

        assert_eq!(header.payload_length(), 2052);

        assert_eq!(artifact.len(), 2212);

        assert_eq!(artifact.decode(limits()).unwrap(), model,);
    }

    // ============================================================
    // Siamese CNN Reconstruction
    // ============================================================

    #[cfg(feature = "cnn")]
    fn cnn_fixture(
        vocabulary: &aivora_representation::vocabulary::Vocabulary,
    ) -> crate::model::InferenceModel {
        let mut arrays = crate::cnn::CnnParameterArrays::zeros();

        arrays.embedding[1][0] = 2.0;

        arrays.convolution_weights[0][0] = [0.25, 0.5, 1.0];

        arrays.convolution_biases[0] = 0.125;

        arrays.head_weights[0] = 0.5;

        arrays.head_bias = -0.25;

        let native =
            crate::cnn::SiameseCnn::try_new(arrays, *vocabulary.digest(), 0.5)
                .unwrap();

        crate::model::InferenceModel::from(native)
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_round_trip_preserves_every_parameter_group() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let model = cnn_fixture(&vocabulary);

        let artifact = model.to_artifact(limits()).unwrap();

        let decoded = artifact.decode(limits()).unwrap();

        assert_eq!(decoded, model);

        assert_eq!(artifact.len(), 14_756);

        assert_eq!(decoded.vocabulary_digest(), Some(vocabulary.digest()),);
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_payload_matches_canonical_parameter_size() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let artifact = cnn_fixture(&vocabulary).to_artifact(limits()).unwrap();

        let header = artifact.view(limits()).unwrap().header();

        assert_eq!(header.parameter_count(), 3649);

        assert_eq!(header.payload_length(), 14_596);

        assert_eq!(header.feature_count(), None);

        assert!(header.requires_vocabulary());
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_round_trip_preserves_inference() {
        use aivora_representation::{
            sequence::EncodedPair, vocabulary::Vocabulary,
        };

        let vocabulary = Vocabulary::empty();

        let model = cnn_fixture(&vocabulary);

        let pair = EncodedPair::empty(&vocabulary);

        let decoded = model
            .to_artifact(limits())
            .unwrap()
            .decode(limits())
            .unwrap();

        assert_eq!(
            decoded.forward_sequence(&pair).unwrap(),
            model.forward_sequence(&pair).unwrap(),
        );
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_external_vocabulary_validation_rejects_mismatch() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let artifact = cnn_fixture(&vocabulary).to_artifact(limits()).unwrap();

        let view = artifact.view(limits()).unwrap();

        let mut incorrect = *vocabulary.digest();

        incorrect[0] ^= 1;

        assert!(matches!(
            view.validate_vocabulary(&incorrect),
            Err(InferenceError::VocabularyMismatch)
        ));

        assert!(view.validate_vocabulary(vocabulary.digest(),).is_ok());
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_nonzero_padding_embedding_is_rejected() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let mut bytes = cnn_fixture(&vocabulary)
            .to_artifact(limits())
            .unwrap()
            .into_bytes();

        bytes[128..132].copy_from_slice(&1.0_f32.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::InvalidPaddingEmbedding { .. })
        ));
    }

    #[cfg(feature = "cnn")]
    #[test]
    fn cnn_nonfinite_embedding_parameter_is_rejected() {
        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        let mut bytes = cnn_fixture(&vocabulary)
            .to_artifact(limits())
            .unwrap()
            .into_bytes();

        // Second embedding row starts after sixteen f32
        // channels belonging to the padding row.

        bytes[192..196].copy_from_slice(&f32::NAN.to_le_bytes());

        reseal(&mut bytes);

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::NonFiniteParameter { .. })
        ));
    }

    // ============================================================
    // Disabled Model Handling
    // ============================================================

    #[cfg(all(
        not(feature = "logistic"),
        any(feature = "boosting", feature = "mlp", feature = "cnn",),
    ))]
    #[test]
    fn disabled_logistic_model_can_be_inspected_but_not_loaded() {
        let bytes = logistic_fixture();

        assert!(inspect_artifact(&bytes, limits()).is_ok());

        assert!(matches!(
            deserialize_model(&bytes, limits()),
            Err(InferenceError::DisabledModel {
                model: ModelFamily::LogisticRegression,
            })
        ));
    }

    // ============================================================
    // Complete Experimental Round Trips
    // ============================================================

    #[cfg(all(
        feature = "logistic",
        feature = "boosting",
        feature = "mlp",
        feature = "cnn",
    ))]
    #[test]
    fn all_ten_experiments_round_trip_bytewise() {
        use crate::boosting::{BoostingLimits, GradientBoosting, TreeNode};

        use crate::logistic::LogisticRegression;

        use crate::mlp::{MlpParameterArrays, MultilayerPerceptron};

        use crate::model::InferenceModel;

        use aivora_representation::vocabulary::Vocabulary;

        let vocabulary = Vocabulary::empty();

        for experiment in ExperimentId::ALL {
            let model = match experiment {
                ExperimentId::E01 | ExperimentId::E04 => InferenceModel::from(
                    LogisticRegression::<11>::try_new(
                        experiment,
                        [0.125; 11],
                        -0.25,
                        0.625,
                    )
                    .unwrap(),
                ),

                ExperimentId::E07 => InferenceModel::from(
                    LogisticRegression::<22>::try_new(
                        experiment,
                        [0.125; 22],
                        -0.25,
                        0.625,
                    )
                    .unwrap(),
                ),

                ExperimentId::E02 | ExperimentId::E05 => InferenceModel::from(
                    GradientBoosting::<11>::try_new(
                        experiment,
                        vec![vec![TreeNode::leaf(0.25)]],
                        0.0,
                        0.125,
                        0.625,
                        BoostingLimits::default(),
                    )
                    .unwrap(),
                ),

                ExperimentId::E08 => InferenceModel::from(
                    GradientBoosting::<22>::try_new(
                        experiment,
                        vec![vec![TreeNode::leaf(0.25)]],
                        0.0,
                        0.125,
                        0.625,
                        BoostingLimits::default(),
                    )
                    .unwrap(),
                ),

                ExperimentId::E03 | ExperimentId::E06 => InferenceModel::from(
                    MultilayerPerceptron::<11>::try_new(
                        experiment,
                        MlpParameterArrays::zeros(),
                        0.625,
                    )
                    .unwrap(),
                ),

                ExperimentId::E09 => InferenceModel::from(
                    MultilayerPerceptron::<22>::try_new(
                        experiment,
                        MlpParameterArrays::zeros(),
                        0.625,
                    )
                    .unwrap(),
                ),

                ExperimentId::E10 => cnn_fixture(&vocabulary),
            };

            let artifact = model.to_artifact(limits()).unwrap();

            let decoded = artifact.decode(limits()).unwrap();

            assert_eq!(decoded.experiment(), experiment);

            assert_eq!(decoded, model);

            let serialized_again = decoded.to_artifact(limits()).unwrap();

            assert_eq!(serialized_again.as_bytes(), artifact.as_bytes(),);
        }
    }

    // ============================================================
    // Thread Safety
    // ============================================================

    #[test]
    fn artifact_types_support_thread_safe_ownership() {
        fn assert_type<T: Send + Sync>() {}

        assert_type::<ArtifactLimits>();
        assert_type::<ArtifactHeader>();
        assert_type::<ArtifactView<'static>>();
        assert_type::<ModelArtifact>();
    }
}
