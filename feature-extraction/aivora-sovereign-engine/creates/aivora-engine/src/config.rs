//! Validated native engine configuration.
//!
//! This module defines the configuration boundary between application
//! interfaces and the native execution engine.
//!
//! Configuration establishes the expected experimental identity,
//! trusted artifact digest, vocabulary location, and resource policy.
//! It does not load files, construct representations, execute models,
//! or modify learned parameters.
//!
//! All configuration validation is independent of filesystem state.
//! Artifact loading and integrity verification are performed during
//! engine initialization.
//!
//! # Security
//!
//! An expected artifact digest must originate from a trusted manifest
//! or another independently established source of integrity metadata.
//!
//! Computing a digest from an untrusted artifact and immediately
//! accepting that digest does not establish artifact authenticity.
//!
//! # Resource Policy
//!
//! The canonical research artifact limits establish the maximum
//! permitted configuration. Applications may introduce stricter
//! limits but cannot silently expand the canonical resource envelope.
//!
//! Resource limits constrain serialized artifacts and logical model
//! dimensions. They do not represent a process-wide memory budget.

use std::error::Error;
use std::fmt;
use std::path::{Path, PathBuf};

use aivora_inference::{
    ARTIFACT_MIN_BYTES, ArtifactDigest, ArtifactLimits, ExperimentId,
    is_experiment_enabled,
};

// ================================================================
// Canonical Configuration Constants
// ================================================================

/// Number of hexadecimal characters in a SHA-256 digest.
pub const SHA256_HEX_LENGTH: usize = 64;

/// Number of bytes in a SHA-256 digest.
pub const SHA256_DIGEST_LENGTH: usize = 32;

/// Default maximum vocabulary artifact size in bytes.
///
/// The limit applies to the complete serialized vocabulary document,
/// including metadata and integrity information.
///
/// Vocabulary loading must enforce this limit before deserialization.
pub const DEFAULT_MAX_VOCABULARY_BYTES: usize = 1024 * 1024;

// ================================================================
// Configuration Result
// ================================================================

/// Result of a configuration construction or validation operation.
pub type ConfigResult<T> = Result<T, ConfigError>;

// ================================================================
// Configuration Errors
// ================================================================

/// Identifies an invalid engine configuration.
///
/// Configuration errors describe invalid initialization policies
/// rather than failures that occur during predictive execution.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConfigError {
    /// The model artifact path is empty.
    EmptyArtifactPath,

    /// The vocabulary artifact path is empty.
    EmptyVocabularyPath,

    /// The supplied SHA-256 digest has an invalid hexadecimal length.
    InvalidDigestLength {
        /// Expected number of hexadecimal characters.
        expected: usize,

        /// Actual number of bytes supplied.
        actual: usize,
    },

    /// The supplied SHA-256 digest contains an invalid character.
    InvalidDigestCharacter {
        /// Zero-based byte position of the invalid character.
        index: usize,
    },

    /// The requested experiment is unavailable in the current build.
    ExperimentDisabled {
        /// Requested experimental configuration.
        experiment: ExperimentId,
    },

    /// The requested experiment requires a vocabulary.
    MissingVocabulary {
        /// Requested experimental configuration.
        experiment: ExperimentId,
    },

    /// A vocabulary was provided for an experiment that does not use it.
    UnexpectedVocabulary {
        /// Requested experimental configuration.
        experiment: ExperimentId,
    },

    /// A configured resource limit exceeds its canonical maximum.
    ResourceLimitExceeded {
        /// Canonical resource identifier.
        resource: &'static str,

        /// Requested resource limit.
        requested: usize,

        /// Maximum permitted resource limit.
        maximum: usize,
    },

    /// A configured resource limit is below its required minimum.
    ResourceLimitTooSmall {
        /// Canonical resource identifier.
        resource: &'static str,

        /// Requested resource limit.
        requested: usize,

        /// Minimum permitted resource limit.
        minimum: usize,
    },
}

impl ConfigError {
    /// Returns the stable diagnostic identifier for this error.
    ///
    /// Diagnostic identifiers are independent of human-readable
    /// formatting and may be used by application transport layers.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::EmptyArtifactPath => "ENGINE_CONFIG_EMPTY_ARTIFACT_PATH",
            Self::EmptyVocabularyPath => "ENGINE_CONFIG_EMPTY_VOCABULARY_PATH",
            Self::InvalidDigestLength { .. } => {
                "ENGINE_CONFIG_INVALID_DIGEST_LENGTH"
            }
            Self::InvalidDigestCharacter { .. } => {
                "ENGINE_CONFIG_INVALID_DIGEST_CHARACTER"
            }
            Self::ExperimentDisabled { .. } => {
                "ENGINE_CONFIG_EXPERIMENT_DISABLED"
            }
            Self::MissingVocabulary { .. } => {
                "ENGINE_CONFIG_MISSING_VOCABULARY"
            }
            Self::UnexpectedVocabulary { .. } => {
                "ENGINE_CONFIG_UNEXPECTED_VOCABULARY"
            }
            Self::ResourceLimitExceeded { .. } => {
                "ENGINE_CONFIG_RESOURCE_LIMIT_EXCEEDED"
            }
            Self::ResourceLimitTooSmall { .. } => {
                "ENGINE_CONFIG_RESOURCE_LIMIT_TOO_SMALL"
            }
        }
    }
}

impl fmt::Display for ConfigError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}: ", self.code())?;

        match self {
            Self::EmptyArtifactPath => {
                formatter.write_str("model artifact path is empty")
            }

            Self::EmptyVocabularyPath => {
                formatter.write_str("vocabulary artifact path is empty")
            }

            Self::InvalidDigestLength { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} hexadecimal bytes, \
                     received {actual}"
                )
            }

            Self::InvalidDigestCharacter { index } => {
                write!(
                    formatter,
                    "invalid hexadecimal character at byte {index}"
                )
            }

            Self::ExperimentDisabled { experiment } => {
                write!(formatter, "experiment {experiment:?} is disabled")
            }

            Self::MissingVocabulary { experiment } => {
                write!(
                    formatter,
                    "experiment {experiment:?} requires a vocabulary"
                )
            }

            Self::UnexpectedVocabulary { experiment } => {
                write!(
                    formatter,
                    "experiment {experiment:?} does not use a vocabulary"
                )
            }

            Self::ResourceLimitExceeded {
                resource,
                requested,
                maximum,
            } => {
                write!(
                    formatter,
                    "{resource} limit {requested} exceeds \
                     canonical maximum {maximum}"
                )
            }

            Self::ResourceLimitTooSmall {
                resource,
                requested,
                minimum,
            } => {
                write!(
                    formatter,
                    "{resource} limit {requested} is below \
                     required minimum {minimum}"
                )
            }
        }
    }
}

impl Error for ConfigError {}

// ================================================================
// Digest Encoding
// ================================================================

/// Converts one hexadecimal byte into its numerical value.
///
/// The accepted domain includes ASCII digits and lowercase or
/// uppercase ASCII hexadecimal letters.
fn decode_hex_digit(value: u8, index: usize) -> ConfigResult<u8> {
    match value {
        b'0'..=b'9' => Ok(value - b'0'),
        b'a'..=b'f' => Ok(value - b'a' + 10),
        b'A'..=b'F' => Ok(value - b'A' + 10),

        _ => Err(ConfigError::InvalidDigestCharacter { index }),
    }
}

/// Parses a hexadecimal SHA-256 digest.
///
/// Both lowercase and uppercase ASCII hexadecimal characters are
/// accepted. Mixed-case encodings are also supported.
///
/// The input must contain exactly 64 ASCII hexadecimal characters.
/// Prefixes, separators, surrounding whitespace, and incomplete
/// digests are rejected.
///
/// # Errors
///
/// Returns an invalid-length error when the input does not contain
/// exactly 64 bytes, or an invalid-character error when a byte is
/// outside the accepted hexadecimal domain.
///
/// # Examples
///
/// ```
/// use aivora_engine::config::parse_sha256;
///
/// let digest = parse_sha256(&"00".repeat(32)).unwrap();
///
/// assert_eq!(digest, [0_u8; 32]);
/// ```
pub fn parse_sha256(value: &str) -> ConfigResult<ArtifactDigest> {
    let bytes = value.as_bytes();

    if bytes.len() != SHA256_HEX_LENGTH {
        return Err(ConfigError::InvalidDigestLength {
            expected: SHA256_HEX_LENGTH,
            actual: bytes.len(),
        });
    }

    let mut digest = [0_u8; SHA256_DIGEST_LENGTH];

    for (index, output) in digest.iter_mut().enumerate() {
        let offset = index * 2;

        let high = decode_hex_digit(bytes[offset], offset)?;

        let low = decode_hex_digit(bytes[offset + 1], offset + 1)?;

        *output = (high << 4) | low;
    }

    Ok(digest)
}

/// Formats a SHA-256 digest as lowercase ASCII hexadecimal.
///
/// The returned string contains exactly 64 characters and does not
/// include prefixes, whitespace, or separators.
///
/// # Examples
///
/// ```
/// use aivora_engine::config::format_sha256;
///
/// let digest = [255_u8; 32];
///
/// assert_eq!(format_sha256(&digest), "ff".repeat(32));
/// ```
#[must_use]
pub fn format_sha256(digest: &ArtifactDigest) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";

    let mut output = String::with_capacity(SHA256_HEX_LENGTH);

    for &byte in digest {
        output.push(char::from(HEX[usize::from(byte >> 4)]));

        output.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }

    output
}

// ================================================================
// Artifact Identity
// ================================================================

/// Describes a model artifact and its independently trusted digest.
///
/// Artifact identity does not establish that the referenced file
/// exists or that its contents match the expected digest.
///
/// Those properties are verified by the native artifact loader.
///
/// Paths are preserved exactly as supplied. No filesystem
/// canonicalization, environment expansion, or network resolution
/// is performed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactIdentity {
    path: PathBuf,
    digest: ArtifactDigest,
}

impl ArtifactIdentity {
    /// Constructs an artifact identity.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::EmptyArtifactPath`] when the supplied
    /// filesystem path is empty.
    pub fn new(
        path: impl Into<PathBuf>,
        digest: ArtifactDigest,
    ) -> ConfigResult<Self> {
        let path = path.into();

        if path.as_os_str().is_empty() {
            return Err(ConfigError::EmptyArtifactPath);
        }

        Ok(Self { path, digest })
    }

    /// Constructs an artifact identity from a hexadecimal digest.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when the digest encoding or
    /// artifact path is invalid.
    pub fn from_hex(
        path: impl Into<PathBuf>,
        digest: &str,
    ) -> ConfigResult<Self> {
        Self::new(path, parse_sha256(digest)?)
    }

    /// Returns the configured model artifact path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Returns the independently trusted artifact digest.
    #[must_use]
    pub const fn digest(&self) -> &ArtifactDigest {
        &self.digest
    }

    /// Returns the artifact digest in canonical hexadecimal form.
    #[must_use]
    pub fn digest_hex(&self) -> String {
        format_sha256(&self.digest)
    }

    /// Consumes the identity and returns its owned components.
    #[must_use]
    pub fn into_parts(self) -> (PathBuf, ArtifactDigest) {
        (self.path, self.digest)
    }
}

// ================================================================
// Resource Policy Validation
// ================================================================

/// Validates an inclusive upper resource boundary.
fn validate_maximum(
    resource: &'static str,
    requested: usize,
    maximum: usize,
) -> ConfigResult<()> {
    if requested > maximum {
        return Err(ConfigError::ResourceLimitExceeded {
            resource,
            requested,
            maximum,
        });
    }

    Ok(())
}

/// Validates an inclusive lower resource boundary.
fn validate_minimum(
    resource: &'static str,
    requested: usize,
    minimum: usize,
) -> ConfigResult<()> {
    if requested < minimum {
        return Err(ConfigError::ResourceLimitTooSmall {
            resource,
            requested,
            minimum,
        });
    }

    Ok(())
}

/// Validates artifact limits against the canonical research policy.
///
/// Limits may be reduced but cannot exceed the resource envelope
/// established by the native inference library.
///
/// Zero-valued tree limits are permitted. Such limits prevent the
/// loading of incompatible boosting models while remaining valid
/// for configurations that do not contain regression trees.
///
/// A valid resource policy does not guarantee that an arbitrary
/// model artifact satisfies that policy.
///
/// # Errors
///
/// Returns a configuration error when any limit exceeds its
/// canonical maximum or falls below its required minimum.
pub fn validate_artifact_limits(limits: ArtifactLimits) -> ConfigResult<()> {
    let canonical = ArtifactLimits::RESEARCH;

    validate_minimum(
        "artifact_bytes",
        limits.max_artifact_bytes,
        ARTIFACT_MIN_BYTES,
    )?;

    validate_minimum("parameters", limits.max_parameters, 1)?;

    for (resource, requested, maximum) in [
        (
            "artifact_bytes",
            limits.max_artifact_bytes,
            canonical.max_artifact_bytes,
        ),
        (
            "parameters",
            limits.max_parameters,
            canonical.max_parameters,
        ),
        ("trees", limits.max_trees, canonical.max_trees),
        (
            "nodes_per_tree",
            limits.max_nodes_per_tree,
            canonical.max_nodes_per_tree,
        ),
        (
            "total_nodes",
            limits.max_total_nodes,
            canonical.max_total_nodes,
        ),
        (
            "tree_depth",
            limits.max_tree_depth,
            canonical.max_tree_depth,
        ),
    ] {
        validate_maximum(resource, requested, maximum)?;
    }

    Ok(())
}

/// Validates the maximum serialized vocabulary size.
///
/// # Errors
///
/// Returns a configuration error when the requested limit is zero
/// or exceeds the canonical vocabulary artifact resource envelope.
pub fn validate_vocabulary_limit(maximum_bytes: usize) -> ConfigResult<()> {
    validate_minimum("vocabulary_bytes", maximum_bytes, 1)?;

    validate_maximum(
        "vocabulary_bytes",
        maximum_bytes,
        DEFAULT_MAX_VOCABULARY_BYTES,
    )
}

// ================================================================
// Engine Configuration
// ================================================================

/// Immutable configuration for a native engine instance.
///
/// The configuration identifies one expected experimental
/// configuration and one trusted model artifact.
///
/// It also establishes the vocabulary requirements and artifact
/// resource policies applied during engine initialization.
///
/// Configuration construction performs no filesystem operations.
///
/// # Classification Threshold
///
/// The classification threshold belongs to the verified model
/// artifact. This configuration intentionally provides no threshold
/// override.
///
/// # Conditional Compilation
///
/// Experiment availability is determined by the canonical inference
/// library and the active Cargo feature configuration.
///
/// A configured experiment must be available in the current build.
///
/// # Vocabulary
///
/// E10 requires a vocabulary artifact. All handcrafted numerical
/// experiments reject vocabulary configuration.
///
/// Vocabulary content and digest compatibility are verified during
/// engine initialization, after loading the trusted model artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineConfig {
    experiment: ExperimentId,
    artifact: ArtifactIdentity,
    vocabulary_path: Option<PathBuf>,
    artifact_limits: ArtifactLimits,
    max_vocabulary_bytes: usize,
}

impl EngineConfig {
    /// Constructs a validated engine configuration.
    ///
    /// The configuration uses the canonical research artifact
    /// limits and the default maximum vocabulary artifact size.
    ///
    /// No model or vocabulary file is opened by this operation.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when:
    ///
    /// - The requested experiment is disabled.
    /// - A required vocabulary path is missing.
    /// - An unexpected vocabulary path is supplied.
    /// - The supplied vocabulary path is empty.
    pub fn new(
        experiment: ExperimentId,
        artifact: ArtifactIdentity,
        vocabulary_path: Option<PathBuf>,
    ) -> ConfigResult<Self> {
        let config = Self {
            experiment,
            artifact,
            vocabulary_path,
            artifact_limits: ArtifactLimits::RESEARCH,
            max_vocabulary_bytes: DEFAULT_MAX_VOCABULARY_BYTES,
        };

        config.validate()?;

        Ok(config)
    }

    /// Constructs a configuration from an artifact path and a
    /// hexadecimal SHA-256 digest.
    ///
    /// This convenience constructor is intended for application
    /// interfaces receiving trusted manifest metadata as text.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when the artifact identity,
    /// digest encoding, experiment, or vocabulary policy is invalid.
    pub fn from_hex(
        experiment: ExperimentId,
        artifact_path: impl Into<PathBuf>,
        artifact_digest: &str,
        vocabulary_path: Option<PathBuf>,
    ) -> ConfigResult<Self> {
        let artifact =
            ArtifactIdentity::from_hex(artifact_path, artifact_digest)?;

        Self::new(experiment, artifact, vocabulary_path)
    }

    /// Returns the expected canonical experiment.
    #[must_use]
    pub const fn experiment(&self) -> ExperimentId {
        self.experiment
    }

    /// Returns the trusted model artifact identity.
    #[must_use]
    pub const fn artifact(&self) -> &ArtifactIdentity {
        &self.artifact
    }

    /// Returns the configured model artifact path.
    #[must_use]
    pub fn artifact_path(&self) -> &Path {
        self.artifact.path()
    }

    /// Returns the independently trusted model artifact digest.
    #[must_use]
    pub const fn artifact_digest(&self) -> &ArtifactDigest {
        self.artifact.digest()
    }

    /// Returns the vocabulary artifact path, when configured.
    #[must_use]
    pub fn vocabulary_path(&self) -> Option<&Path> {
        self.vocabulary_path.as_deref()
    }

    /// Returns whether the configured experiment requires a
    /// vocabulary artifact.
    #[must_use]
    pub fn requires_vocabulary(&self) -> bool {
        requires_vocabulary(self.experiment)
    }

    /// Returns the configured native artifact resource limits.
    #[must_use]
    pub const fn artifact_limits(&self) -> ArtifactLimits {
        self.artifact_limits
    }

    /// Returns the maximum serialized vocabulary size in bytes.
    #[must_use]
    pub const fn max_vocabulary_bytes(&self) -> usize {
        self.max_vocabulary_bytes
    }

    /// Replaces the artifact resource policy.
    ///
    /// The configuration is consumed and returned with the validated
    /// replacement policy. The experiment, artifact identity, and
    /// vocabulary location remain unchanged.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when the replacement limits
    /// violate the canonical resource policy.
    pub fn with_artifact_limits(
        mut self,
        limits: ArtifactLimits,
    ) -> ConfigResult<Self> {
        validate_artifact_limits(limits)?;

        self.artifact_limits = limits;

        Ok(self)
    }

    /// Replaces the maximum vocabulary artifact size.
    ///
    /// The replacement may be smaller than the canonical maximum.
    /// This operation does not load or inspect the vocabulary file.
    ///
    /// # Errors
    ///
    /// Returns a configuration error when the replacement limit is
    /// zero or exceeds the canonical maximum.
    pub fn with_vocabulary_limit(
        mut self,
        maximum_bytes: usize,
    ) -> ConfigResult<Self> {
        validate_vocabulary_limit(maximum_bytes)?;

        self.max_vocabulary_bytes = maximum_bytes;

        Ok(self)
    }

    /// Revalidates the complete engine configuration.
    ///
    /// This operation does not perform filesystem access or artifact
    /// integrity verification.
    ///
    /// # Errors
    ///
    /// Returns a typed configuration error when the experiment,
    /// vocabulary requirements, or resource limits are invalid.
    pub fn validate(&self) -> ConfigResult<()> {
        validate_experiment(self.experiment)?;

        validate_vocabulary_path(self.experiment, self.vocabulary_path())?;

        validate_artifact_limits(self.artifact_limits)?;

        validate_vocabulary_limit(self.max_vocabulary_bytes)?;

        Ok(())
    }
}

// ================================================================
// Experiment Configuration
// ================================================================

/// Returns whether an experiment requires an encoded vocabulary.
///
/// The canonical inference schema determines vocabulary
/// requirements rather than application configuration.
#[must_use]
pub fn requires_vocabulary(experiment: ExperimentId) -> bool {
    aivora_inference::requires_vocabulary(experiment.model_family())
}

/// Returns whether an experiment is supported by the current build.
///
/// This operation describes compile-time configuration only.
/// It does not establish the availability of trained parameters.
#[must_use]
pub fn experiment_available(experiment: ExperimentId) -> bool {
    is_experiment_enabled(experiment)
}

/// Iterates over experiments supported by the current build.
///
/// Iteration preserves canonical experimental order.
pub fn available_experiments() -> impl DoubleEndedIterator<Item = ExperimentId>
{
    ExperimentId::ALL
        .into_iter()
        .filter(|experiment| experiment_available(*experiment))
}

/// Validates experiment availability.
///
/// # Errors
///
/// Returns [`ConfigError::ExperimentDisabled`] when the requested
/// experiment is unavailable in the current build.
pub fn validate_experiment(experiment: ExperimentId) -> ConfigResult<()> {
    if !experiment_available(experiment) {
        return Err(ConfigError::ExperimentDisabled { experiment });
    }

    Ok(())
}

/// Validates vocabulary presence for an experimental configuration.
///
/// Vocabulary requirements are checked independently of experiment
/// availability and filesystem state.
///
/// # Errors
///
/// Returns a configuration error for a missing, unexpected, or
/// empty vocabulary path.
pub fn validate_vocabulary_path(
    experiment: ExperimentId,
    path: Option<&Path>,
) -> ConfigResult<()> {
    match (requires_vocabulary(experiment), path) {
        (true, None) => Err(ConfigError::MissingVocabulary { experiment }),

        (false, Some(_)) => {
            Err(ConfigError::UnexpectedVocabulary { experiment })
        }

        (true, Some(path)) if path.as_os_str().is_empty() => {
            Err(ConfigError::EmptyVocabularyPath)
        }

        _ => Ok(()),
    }
}

// ================================================================
// Configuration Regression Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn artifact() -> ArtifactIdentity {
        ArtifactIdentity::new(
            "fixtures/model.bin",
            [42_u8; SHA256_DIGEST_LENGTH],
        )
        .unwrap()
    }

    fn vocabulary_for(experiment: ExperimentId) -> Option<PathBuf> {
        requires_vocabulary(experiment)
            .then(|| PathBuf::from("fixtures/vocabulary.json"))
    }

    fn configuration(experiment: ExperimentId) -> EngineConfig {
        EngineConfig::new(experiment, artifact(), vocabulary_for(experiment))
            .unwrap()
    }

    // ============================================================
    // Digest Parsing
    // ============================================================

    #[test]
    fn digest_constants_match_sha256() {
        assert_eq!(SHA256_HEX_LENGTH, 64);
        assert_eq!(SHA256_DIGEST_LENGTH, 32);
    }

    #[test]
    fn parses_zero_digest() {
        assert_eq!(parse_sha256(&"00".repeat(32)).unwrap(), [0_u8; 32],);
    }

    #[test]
    fn parses_maximum_digest() {
        assert_eq!(parse_sha256(&"ff".repeat(32)).unwrap(), [255_u8; 32],);
    }

    #[test]
    fn parses_uppercase_digest() {
        assert_eq!(parse_sha256(&"AB".repeat(32)).unwrap(), [0xab_u8; 32],);
    }

    #[test]
    fn parses_mixed_case_digest() {
        assert_eq!(parse_sha256(&"aB".repeat(32)).unwrap(), [0xab_u8; 32],);
    }

    #[test]
    fn digest_preserves_byte_order() {
        let expected: ArtifactDigest = std::array::from_fn(|index| index as u8);

        let encoded = concat!(
            "000102030405060708090a0b0c0d0e0f",
            "101112131415161718191a1b1c1d1e1f",
        );

        assert_eq!(parse_sha256(encoded).unwrap(), expected);
    }

    #[test]
    fn empty_digest_is_rejected() {
        assert_eq!(
            parse_sha256(""),
            Err(ConfigError::InvalidDigestLength {
                expected: 64,
                actual: 0,
            }),
        );
    }

    #[test]
    fn every_short_digest_length_is_rejected() {
        for length in 0..SHA256_HEX_LENGTH {
            assert_eq!(
                parse_sha256(&"0".repeat(length)),
                Err(ConfigError::InvalidDigestLength {
                    expected: SHA256_HEX_LENGTH,
                    actual: length,
                }),
            );
        }
    }

    #[test]
    fn excessive_digest_lengths_are_rejected() {
        for length in 65..=128 {
            assert_eq!(
                parse_sha256(&"0".repeat(length)),
                Err(ConfigError::InvalidDigestLength {
                    expected: SHA256_HEX_LENGTH,
                    actual: length,
                }),
            );
        }
    }

    #[test]
    fn hexadecimal_prefix_is_rejected() {
        let value = format!("0x{}", "ab".repeat(32));

        assert!(matches!(
            parse_sha256(&value),
            Err(ConfigError::InvalidDigestLength { .. }),
        ));
    }

    #[test]
    fn whitespace_is_not_trimmed() {
        let value = format!(" {}", "0".repeat(63));

        assert_eq!(
            parse_sha256(&value),
            Err(ConfigError::InvalidDigestCharacter { index: 0 }),
        );
    }

    #[test]
    fn invalid_character_position_is_preserved() {
        for index in 0..SHA256_HEX_LENGTH {
            let mut bytes = vec![b'0'; SHA256_HEX_LENGTH];

            bytes[index] = b'g';

            let value = String::from_utf8(bytes).unwrap();

            assert_eq!(
                parse_sha256(&value),
                Err(ConfigError::InvalidDigestCharacter { index }),
            );
        }
    }

    #[test]
    fn non_ascii_digest_is_rejected() {
        let value = format!("{}é", "0".repeat(62));

        assert_eq!(
            parse_sha256(&value),
            Err(ConfigError::InvalidDigestCharacter { index: 62 }),
        );
    }

    #[test]
    fn digest_formatter_uses_lowercase() {
        assert_eq!(format_sha256(&[0xab_u8; 32]), "ab".repeat(32),);
    }

    #[test]
    fn every_byte_value_round_trips() {
        for value in u8::MIN..=u8::MAX {
            let digest = [value; SHA256_DIGEST_LENGTH];

            assert_eq!(parse_sha256(&format_sha256(&digest)).unwrap(), digest,);
        }
    }

    #[test]
    fn digest_formatter_preserves_exact_length() {
        assert_eq!(format_sha256(&[42_u8; 32]).len(), SHA256_HEX_LENGTH,);
    }

    // ============================================================
    // Artifact Identity
    // ============================================================

    #[test]
    fn artifact_identity_preserves_path() {
        assert_eq!(artifact().path(), Path::new("fixtures/model.bin"),);
    }

    #[test]
    fn artifact_identity_preserves_digest() {
        assert_eq!(artifact().digest(), &[42_u8; SHA256_DIGEST_LENGTH],);
    }

    #[test]
    fn empty_artifact_path_is_rejected() {
        assert_eq!(
            ArtifactIdentity::new("", [0_u8; 32]),
            Err(ConfigError::EmptyArtifactPath),
        );
    }

    #[test]
    fn zero_digest_is_valid_configuration_metadata() {
        let identity = ArtifactIdentity::new("model.bin", [0_u8; 32]).unwrap();

        assert_eq!(identity.digest(), &[0_u8; 32]);
    }

    #[test]
    fn identity_does_not_require_existing_file() {
        let identity =
            ArtifactIdentity::new("nonexistent/model.bin", [1_u8; 32]);

        assert!(identity.is_ok());
    }

    #[test]
    fn artifact_hex_constructor_preserves_digest() {
        let identity =
            ArtifactIdentity::from_hex("model.bin", &"ab".repeat(32)).unwrap();

        assert_eq!(identity.digest(), &[0xab_u8; 32]);
    }

    #[test]
    fn artifact_components_round_trip() {
        let original = artifact();

        let (path, digest) = original.clone().into_parts();

        assert_eq!(ArtifactIdentity::new(path, digest).unwrap(), original,);
    }

    #[test]
    fn artifact_digest_hex_is_canonical() {
        assert_eq!(artifact().digest_hex(), "2a".repeat(32),);
    }

    // ============================================================
    // Experiment Availability
    // ============================================================

    #[test]
    fn experiment_availability_matches_inference() {
        for experiment in ExperimentId::ALL {
            assert_eq!(
                experiment_available(experiment),
                is_experiment_enabled(experiment),
            );
        }
    }

    #[test]
    fn available_experiments_preserve_canonical_order() {
        let expected: Vec<_> = ExperimentId::ALL
            .into_iter()
            .filter(|experiment| is_experiment_enabled(*experiment))
            .collect();

        assert_eq!(available_experiments().collect::<Vec<_>>(), expected,);
    }

    #[test]
    fn every_enabled_experiment_accepts_configuration() {
        for experiment in available_experiments() {
            assert!(configuration(experiment).validate().is_ok());
        }
    }

    #[test]
    fn every_disabled_experiment_is_rejected() {
        for experiment in ExperimentId::ALL {
            if !experiment_available(experiment) {
                assert_eq!(
                    EngineConfig::new(
                        experiment,
                        artifact(),
                        vocabulary_for(experiment),
                    ),
                    Err(ConfigError::ExperimentDisabled { experiment }),
                );
            }
        }
    }

    #[cfg(feature = "all")]
    #[test]
    fn complete_build_enables_all_ten_experiments() {
        assert_eq!(available_experiments().count(), 10);
    }

    // ============================================================
    // Vocabulary Configuration
    // ============================================================

    #[test]
    fn only_e10_requires_vocabulary() {
        for experiment in ExperimentId::ALL {
            assert_eq!(
                requires_vocabulary(experiment),
                experiment == ExperimentId::E10,
            );
        }
    }

    #[test]
    fn sequence_experiment_rejects_missing_vocabulary() {
        assert_eq!(
            validate_vocabulary_path(ExperimentId::E10, None),
            Err(ConfigError::MissingVocabulary {
                experiment: ExperimentId::E10,
            }),
        );
    }

    #[test]
    fn sequence_experiment_rejects_empty_vocabulary_path() {
        assert_eq!(
            validate_vocabulary_path(ExperimentId::E10, Some(Path::new("")),),
            Err(ConfigError::EmptyVocabularyPath),
        );
    }

    #[test]
    fn sequence_experiment_accepts_vocabulary_path() {
        assert!(
            validate_vocabulary_path(
                ExperimentId::E10,
                Some(Path::new("vocabulary.json")),
            )
            .is_ok()
        );
    }

    #[test]
    fn numerical_experiments_reject_vocabulary() {
        for experiment in ExperimentId::ALL {
            if experiment != ExperimentId::E10 {
                assert_eq!(
                    validate_vocabulary_path(
                        experiment,
                        Some(Path::new("vocabulary.json")),
                    ),
                    Err(ConfigError::UnexpectedVocabulary { experiment }),
                );
            }
        }
    }

    #[test]
    fn numerical_experiments_accept_missing_vocabulary() {
        for experiment in ExperimentId::ALL {
            if experiment != ExperimentId::E10 {
                assert!(validate_vocabulary_path(experiment, None).is_ok());
            }
        }
    }

    // ============================================================
    // Artifact Resource Limits
    // ============================================================

    #[test]
    fn canonical_artifact_limits_are_valid() {
        assert!(validate_artifact_limits(ArtifactLimits::RESEARCH).is_ok());
    }

    #[test]
    fn stricter_artifact_limits_are_valid() {
        let limits = ArtifactLimits {
            max_artifact_bytes: 64 * 1024,
            max_parameters: 8192,
            max_trees: 64,
            max_nodes_per_tree: 15,
            max_total_nodes: 960,
            max_tree_depth: 3,
        };

        assert!(validate_artifact_limits(limits).is_ok());
    }

    #[test]
    fn zero_artifact_size_limit_is_rejected() {
        let limits = ArtifactLimits {
            max_artifact_bytes: 0,
            ..ArtifactLimits::RESEARCH
        };

        assert_eq!(
            validate_artifact_limits(limits),
            Err(ConfigError::ResourceLimitTooSmall {
                resource: "artifact_bytes",
                requested: 0,
                minimum: ARTIFACT_MIN_BYTES,
            }),
        );
    }

    #[test]
    fn minimum_artifact_envelope_is_accepted() {
        let limits = ArtifactLimits {
            max_artifact_bytes: ARTIFACT_MIN_BYTES,
            ..ArtifactLimits::RESEARCH
        };

        assert!(validate_artifact_limits(limits).is_ok());
    }

    #[test]
    fn zero_parameter_limit_is_rejected() {
        let limits = ArtifactLimits {
            max_parameters: 0,
            ..ArtifactLimits::RESEARCH
        };

        assert_eq!(
            validate_artifact_limits(limits),
            Err(ConfigError::ResourceLimitTooSmall {
                resource: "parameters",
                requested: 0,
                minimum: 1,
            }),
        );
    }

    #[test]
    fn zero_tree_limits_are_permitted() {
        let limits = ArtifactLimits {
            max_trees: 0,
            max_nodes_per_tree: 0,
            max_total_nodes: 0,
            max_tree_depth: 0,
            ..ArtifactLimits::RESEARCH
        };

        assert!(validate_artifact_limits(limits).is_ok());
    }

    #[test]
    fn excessive_artifact_size_limit_is_rejected() {
        let canonical = ArtifactLimits::RESEARCH;

        let limits = ArtifactLimits {
            max_artifact_bytes: canonical.max_artifact_bytes + 1,
            ..canonical
        };

        assert_eq!(
            validate_artifact_limits(limits),
            Err(ConfigError::ResourceLimitExceeded {
                resource: "artifact_bytes",
                requested: canonical.max_artifact_bytes + 1,
                maximum: canonical.max_artifact_bytes,
            }),
        );
    }

    #[test]
    fn excessive_parameter_limit_is_rejected() {
        let canonical = ArtifactLimits::RESEARCH;

        let limits = ArtifactLimits {
            max_parameters: canonical.max_parameters + 1,
            ..canonical
        };

        assert!(matches!(
            validate_artifact_limits(limits),
            Err(ConfigError::ResourceLimitExceeded {
                resource: "parameters",
                ..
            }),
        ));
    }

    #[test]
    fn excessive_tree_limit_is_rejected() {
        let canonical = ArtifactLimits::RESEARCH;

        let limits = ArtifactLimits {
            max_trees: canonical.max_trees + 1,
            ..canonical
        };

        assert!(matches!(
            validate_artifact_limits(limits),
            Err(ConfigError::ResourceLimitExceeded {
                resource: "trees",
                ..
            }),
        ));
    }

    #[test]
    fn excessive_node_limit_is_rejected() {
        let canonical = ArtifactLimits::RESEARCH;

        let limits = ArtifactLimits {
            max_nodes_per_tree: canonical.max_nodes_per_tree + 1,
            ..canonical
        };

        assert!(matches!(
            validate_artifact_limits(limits),
            Err(ConfigError::ResourceLimitExceeded {
                resource: "nodes_per_tree",
                ..
            }),
        ));
    }

    #[test]
    fn excessive_total_node_limit_is_rejected() {
        let canonical = ArtifactLimits::RESEARCH;

        let limits = ArtifactLimits {
            max_total_nodes: canonical.max_total_nodes + 1,
            ..canonical
        };

        assert!(matches!(
            validate_artifact_limits(limits),
            Err(ConfigError::ResourceLimitExceeded {
                resource: "total_nodes",
                ..
            }),
        ));
    }

    #[test]
    fn excessive_tree_depth_is_rejected() {
        let canonical = ArtifactLimits::RESEARCH;

        let limits = ArtifactLimits {
            max_tree_depth: canonical.max_tree_depth + 1,
            ..canonical
        };

        assert!(matches!(
            validate_artifact_limits(limits),
            Err(ConfigError::ResourceLimitExceeded {
                resource: "tree_depth",
                ..
            }),
        ));
    }

    #[test]
    fn maximum_integer_resource_limit_is_rejected() {
        let limits = ArtifactLimits {
            max_artifact_bytes: usize::MAX,
            ..ArtifactLimits::RESEARCH
        };

        assert!(matches!(
            validate_artifact_limits(limits),
            Err(ConfigError::ResourceLimitExceeded { .. }),
        ));
    }

    // ============================================================
    // Vocabulary Resource Limits
    // ============================================================

    #[test]
    fn canonical_vocabulary_limit_is_one_mebibyte() {
        assert_eq!(DEFAULT_MAX_VOCABULARY_BYTES, 1_048_576,);
    }

    #[test]
    fn canonical_vocabulary_limit_is_valid() {
        assert!(
            validate_vocabulary_limit(DEFAULT_MAX_VOCABULARY_BYTES,).is_ok()
        );
    }

    #[test]
    fn stricter_vocabulary_limit_is_valid() {
        assert!(validate_vocabulary_limit(16 * 1024).is_ok());
    }

    #[test]
    fn zero_vocabulary_limit_is_rejected() {
        assert_eq!(
            validate_vocabulary_limit(0),
            Err(ConfigError::ResourceLimitTooSmall {
                resource: "vocabulary_bytes",
                requested: 0,
                minimum: 1,
            }),
        );
    }

    #[test]
    fn excessive_vocabulary_limit_is_rejected() {
        let requested = DEFAULT_MAX_VOCABULARY_BYTES + 1;

        assert_eq!(
            validate_vocabulary_limit(requested),
            Err(ConfigError::ResourceLimitExceeded {
                resource: "vocabulary_bytes",
                requested,
                maximum: DEFAULT_MAX_VOCABULARY_BYTES,
            }),
        );
    }

    // ============================================================
    // Complete Engine Configuration
    // ============================================================

    #[test]
    fn configuration_preserves_experiment_identity() {
        for experiment in available_experiments() {
            assert_eq!(configuration(experiment).experiment(), experiment,);
        }
    }

    #[test]
    fn configuration_preserves_artifact_identity() {
        for experiment in available_experiments() {
            assert_eq!(configuration(experiment).artifact(), &artifact(),);
        }
    }

    #[test]
    fn configuration_uses_canonical_artifact_policy() {
        for experiment in available_experiments() {
            assert_eq!(
                configuration(experiment).artifact_limits(),
                ArtifactLimits::RESEARCH,
            );
        }
    }

    #[test]
    fn configuration_uses_default_vocabulary_limit() {
        for experiment in available_experiments() {
            assert_eq!(
                configuration(experiment).max_vocabulary_bytes(),
                DEFAULT_MAX_VOCABULARY_BYTES,
            );
        }
    }

    #[test]
    fn configuration_preserves_artifact_path() {
        for experiment in available_experiments() {
            assert_eq!(
                configuration(experiment).artifact_path(),
                Path::new("fixtures/model.bin"),
            );
        }
    }

    #[test]
    fn configuration_preserves_artifact_digest() {
        for experiment in available_experiments() {
            assert_eq!(
                configuration(experiment).artifact_digest(),
                &[42_u8; 32],
            );
        }
    }

    #[test]
    fn configuration_preserves_vocabulary_policy() {
        for experiment in available_experiments() {
            let config = configuration(experiment);

            assert_eq!(
                config.requires_vocabulary(),
                requires_vocabulary(experiment),
            );

            assert_eq!(
                config.vocabulary_path(),
                vocabulary_for(experiment).as_deref(),
            );
        }
    }

    #[test]
    fn hexadecimal_configuration_matches_typed_constructor() {
        for experiment in available_experiments() {
            let expected = configuration(experiment);

            let actual = EngineConfig::from_hex(
                experiment,
                "fixtures/model.bin",
                &"2a".repeat(32),
                vocabulary_for(experiment),
            )
            .unwrap();

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn replacement_artifact_limits_preserve_identity() {
        for experiment in available_experiments() {
            let original = configuration(experiment);

            let limits = ArtifactLimits {
                max_artifact_bytes: 64 * 1024,
                ..ArtifactLimits::RESEARCH
            };

            let updated =
                original.clone().with_artifact_limits(limits).unwrap();

            assert_eq!(updated.artifact_limits(), limits);

            assert_eq!(updated.experiment(), original.experiment(),);

            assert_eq!(updated.artifact(), original.artifact(),);

            assert_eq!(updated.vocabulary_path(), original.vocabulary_path(),);

            assert!(updated.validate().is_ok());
        }
    }

    #[test]
    fn replacement_vocabulary_limit_preserves_identity() {
        for experiment in available_experiments() {
            let original = configuration(experiment);

            let updated = original.clone().with_vocabulary_limit(8192).unwrap();

            assert_eq!(updated.max_vocabulary_bytes(), 8192);

            assert_eq!(updated.artifact(), original.artifact(),);

            assert_eq!(updated.artifact_limits(), original.artifact_limits(),);

            assert_eq!(updated.experiment(), original.experiment(),);
        }
    }

    #[test]
    fn invalid_replacement_resource_policy_is_rejected() {
        for experiment in available_experiments() {
            let limits = ArtifactLimits {
                max_artifact_bytes: usize::MAX,
                ..ArtifactLimits::RESEARCH
            };

            assert!(
                configuration(experiment)
                    .with_artifact_limits(limits)
                    .is_err()
            );
        }
    }

    #[test]
    fn invalid_replacement_vocabulary_policy_is_rejected() {
        for experiment in available_experiments() {
            assert!(
                configuration(experiment).with_vocabulary_limit(0).is_err()
            );
        }
    }

    #[test]
    fn cloned_configuration_is_independent() {
        for experiment in available_experiments() {
            let original = configuration(experiment);

            let modified =
                original.clone().with_vocabulary_limit(4096).unwrap();

            assert_ne!(original, modified);

            assert_eq!(
                original.max_vocabulary_bytes(),
                DEFAULT_MAX_VOCABULARY_BYTES,
            );
        }
    }

    // ============================================================
    // Diagnostics
    // ============================================================

    #[test]
    fn error_implements_standard_error() {
        fn assert_error<T: Error>() {}

        assert_error::<ConfigError>();
    }

    #[test]
    fn configuration_errors_support_thread_safe_transfer() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<ConfigError>();
    }

    #[test]
    fn configuration_supports_thread_safe_ownership() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<EngineConfig>();
        assert_send_sync::<ArtifactIdentity>();
    }

    #[test]
    fn display_preserves_stable_error_code() {
        let error = ConfigError::EmptyArtifactPath;

        assert!(error.to_string().contains(error.code()));
    }

    #[test]
    fn invalid_digest_does_not_expose_original_input() {
        let value = "private-diagnostic-fixture";

        let error = parse_sha256(value).unwrap_err();

        assert!(!error.to_string().contains(value));
    }

    #[test]
    fn local_configuration_errors_have_no_upstream_source() {
        let error = ConfigError::EmptyArtifactPath;

        assert!(error.source().is_none());
    }

    #[test]
    fn diagnostic_codes_are_unique() {
        let errors = [
            ConfigError::EmptyArtifactPath,
            ConfigError::EmptyVocabularyPath,
            ConfigError::InvalidDigestLength {
                expected: 64,
                actual: 0,
            },
            ConfigError::InvalidDigestCharacter { index: 0 },
            ConfigError::ExperimentDisabled {
                experiment: ExperimentId::E01,
            },
            ConfigError::MissingVocabulary {
                experiment: ExperimentId::E10,
            },
            ConfigError::UnexpectedVocabulary {
                experiment: ExperimentId::E01,
            },
            ConfigError::ResourceLimitExceeded {
                resource: "artifact_bytes",
                requested: 2,
                maximum: 1,
            },
            ConfigError::ResourceLimitTooSmall {
                resource: "artifact_bytes",
                requested: 0,
                minimum: 1,
            },
        ];

        let mut codes = std::collections::BTreeSet::new();

        for error in errors {
            assert!(codes.insert(error.code()));

            assert!(error.code().starts_with("ENGINE_CONFIG_"));

            assert!(error.to_string().contains(error.code()));
        }
    }
}
