//! Canonical frozen token vocabularies for neural representations.
//!
//! This module implements deterministic token identifier assignment,
//! immutable vocabulary lookup, artifact serialization and integrity
//! verification for the Siamese CNN representation pipeline.
//!
//! # Experimental Scope
//!
//! The vocabulary is consumed by experiment E10.
//!
//! It maps canonical normalized lexical tokens to fixed-dimensional
//! neural embedding identifiers.
//!
//! # Identifier Contract
//!
//! | Identifier | Meaning                    |
//! |------------|----------------------------|
//! | 0          | Artificial padding         |
//! | 1          | Unknown real token         |
//! | 2..=127    | Learned vocabulary entries |
//!
//! Unassigned learned identifiers remain reserved.
//!
//! # Token Identity
//!
//! Tokens are represented as exact byte sequences.
//!
//! No Unicode normalization, case folding, whitespace trimming,
//! lossy decoding or textual reinterpretation is performed.
//!
//! Artifact serialization uses lowercase hexadecimal encoding.
//!
//! Special identifiers are not represented as ordinary learned
//! token byte sequences.
//!
//! Consequently, a real lexical token containing the bytes `PAD`
//! does not automatically resolve to the padding identifier.
//!
//! # Deterministic Ranking
//!
//! Learned vocabulary entries are ranked according to:
//!
//! 1. Descending observed training frequency.
//! 2. Ascending lexicographic token bytes for equal frequencies.
//!
//! Identifiers are assigned consecutively beginning at identifier 2.
//!
//! The number of learned entries cannot exceed 126.
//!
//! # Dataset Isolation
//!
//! Vocabulary fitting must use the eligible training partition only.
//!
//! This module does not read datasets or discover dataset partitions.
//! It accepts precomputed token frequencies supplied by the caller.
//!
//! The caller is responsible for ensuring that these observations
//! originate exclusively from the eligible training partition.
//!
//! Validation and test observations must never influence fitting.
//!
//! # Artifact Integrity
//!
//! Vocabulary identity is represented by SHA-256 over a canonical
//! binary encoding of the vocabulary contents.
//!
//! JSON formatting, indentation and object field ordering do not
//! affect the canonical vocabulary digest.
//!
//! Digest verification detects accidental or unauthorized changes
//! relative to a trusted expected digest.
//!
//! A digest stored inside an artifact does not independently
//! establish authenticity or trustworthy dataset provenance.
//!
//! # Runtime Characteristics
//!
//! Vocabulary lookup does not allocate memory.
//!
//! Lookup uses an immutable byte-sorted secondary index and binary
//! search rather than a dynamically growing inference-time map.
//!
//! Artifact construction and loading may allocate memory.
//!
//! No machine learning framework, Python interpreter, network
//! service or external inference runtime is required.
//!
//! # Resource Boundaries
//!
//! Artifact loading enforces a maximum serialized byte size.
//!
//! Individual learned tokens are bounded by the canonical maximum
//! source size.
//!
//! The JSON parser and collection allocations remain subject to the
//! resource behavior of the underlying Rust allocator.
//!
//! # Thread Safety
//!
//! Constructed vocabularies contain owned immutable data and may be
//! shared between independent inference operations.

use core::fmt;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::schema::{
    FIRST_LEARNED_TOKEN_ID, MAX_LEARNED_TOKENS, PAD_TOKEN_ID, TokenId,
    UNK_TOKEN_ID, VOCABULARY_SIZE,
};

// ================================================================
// Canonical vocabulary constants
// ================================================================

/// Current vocabulary artifact schema version.
pub const VOCABULARY_SCHEMA_VERSION: u32 = 1;

/// Domain separator used by canonical vocabulary hashing.
pub const VOCABULARY_HASH_DOMAIN: &[u8] = b"AIVORA-VOCAB-01\0";

/// Canonical lexical specification associated with the vocabulary.
pub const VOCABULARY_LEXICAL_SPEC: &str = aivora_lexer::LEXICAL_SPEC_ID;

/// Maximum supported learned token size in bytes.
pub const MAX_VOCABULARY_TOKEN_BYTES: usize = 65_536;

/// Maximum accepted serialized vocabulary artifact size.
///
/// This permits the worst-case hexadecimal representation of all
/// learned token entries, including artifact metadata.
pub const MAX_VOCABULARY_ARTIFACT_BYTES: usize = 32 * 1024 * 1024;

/// Number of bytes in a SHA-256 vocabulary digest.
pub const VOCABULARY_DIGEST_BYTES: usize = 32;

/// Number of hexadecimal characters in a vocabulary digest.
pub const VOCABULARY_DIGEST_HEX_LENGTH: usize = 64;

/// Fixed-size canonical vocabulary digest.
pub type VocabularyDigest = [u8; VOCABULARY_DIGEST_BYTES];

/// Result type for vocabulary operations.
pub type VocabularyResult<T> = Result<T, VocabularyError>;

// ================================================================
// Vocabulary error contract
// ================================================================

/// Recoverable vocabulary construction and artifact failures.
///
/// Error diagnostics intentionally avoid exposing arbitrary token
/// bytes or serialized artifact contents.
#[derive(Debug)]
#[non_exhaustive]
pub enum VocabularyError {
    /// A learned token contains no bytes.
    EmptyToken {
        /// Position of the invalid entry.
        index: usize,
    },

    /// A learned token exceeds the maximum supported byte size.
    TokenTooLarge {
        /// Position of the invalid entry.
        index: usize,

        /// Observed token size.
        actual: usize,
    },

    /// A learned token has zero observed frequency.
    ZeroFrequency {
        /// Position of the invalid entry.
        index: usize,
    },

    /// A vocabulary exceeds its learned identifier capacity.
    CapacityExceeded {
        /// Observed number of learned entries.
        actual: usize,
    },

    /// A learned token occurs more than once.
    DuplicateToken {
        /// Position of the first occurrence.
        first: usize,

        /// Position of the duplicate occurrence.
        second: usize,
    },

    /// A learned identifier is outside its canonical domain.
    InvalidIdentifier {
        /// Observed identifier.
        id: TokenId,
    },

    /// A learned identifier occurs more than once.
    DuplicateIdentifier {
        /// Repeated identifier.
        id: TokenId,
    },

    /// Learned identifiers are not assigned consecutively.
    InvalidIdentifierOrder {
        /// Expected identifier.
        expected: TokenId,

        /// Observed identifier.
        actual: TokenId,
    },

    /// Entries violate canonical frequency ranking.
    InvalidRanking {
        /// Position of the first incorrectly ranked entry.
        index: usize,
    },

    /// Frequency aggregation exceeds the supported integer domain.
    FrequencyOverflow,

    /// An artifact declares an unsupported schema version.
    InvalidSchemaVersion {
        /// Observed schema version.
        actual: u32,
    },

    /// An artifact declares an incompatible lexical specification.
    InvalidLexicalSpecification,

    /// An artifact declares an incompatible vocabulary capacity.
    InvalidVocabularySize {
        /// Observed vocabulary capacity.
        actual: usize,
    },

    /// An artifact declares incompatible special identifiers.
    InvalidSpecialIdentifiers,

    /// A token or digest contains invalid hexadecimal encoding.
    InvalidHexadecimal,

    /// A supplied digest has an invalid encoded length.
    InvalidDigestLength,

    /// The canonical vocabulary digest does not match.
    IntegrityMismatch,

    /// The serialized artifact exceeds its permitted byte size.
    ArtifactTooLarge {
        /// Observed artifact size or lower bound.
        actual: usize,
    },

    /// An artifact is malformed or violates its JSON schema.
    InvalidArtifact,

    /// A requested memory allocation could not be completed.
    AllocationFailed(std::collections::TryReserveError),

    /// An artifact input or output operation failed.
    Io(std::io::Error),
}

impl VocabularyError {
    /// Returns a stable machine-readable error identifier.
    #[must_use]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::EmptyToken { .. } => "empty_vocabulary_token",

            Self::TokenTooLarge { .. } => "vocabulary_token_too_large",

            Self::ZeroFrequency { .. } => "zero_vocabulary_frequency",

            Self::CapacityExceeded { .. } => "vocabulary_capacity",

            Self::DuplicateToken { .. } => "duplicate_vocabulary_token",

            Self::InvalidIdentifier { .. } => "invalid_vocabulary_id",

            Self::DuplicateIdentifier { .. } => "duplicate_vocabulary_id",

            Self::InvalidIdentifierOrder { .. } => "invalid_vocabulary_order",

            Self::InvalidRanking { .. } => "invalid_vocabulary_ranking",

            Self::FrequencyOverflow => "vocabulary_frequency_overflow",

            Self::InvalidSchemaVersion { .. } => {
                "invalid_vocabulary_schema_version"
            }

            Self::InvalidLexicalSpecification => "specification_mismatch",

            Self::InvalidVocabularySize { .. } => "invalid_vocabulary_size",

            Self::InvalidSpecialIdentifiers => "invalid_special_identifiers",

            Self::InvalidHexadecimal => "invalid_vocabulary_hexadecimal",

            Self::InvalidDigestLength => "invalid_vocabulary_digest_length",

            Self::IntegrityMismatch => "integrity_mismatch",

            Self::ArtifactTooLarge { .. } => "vocabulary_artifact_too_large",

            Self::InvalidArtifact => "invalid_artifact",

            Self::AllocationFailed(_) => "allocation_failed",

            Self::Io(_) => "artifact_io",
        }
    }
}

impl fmt::Display for VocabularyError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyToken { index } => {
                write!(formatter, "empty vocabulary token at index {index}",)
            }

            Self::TokenTooLarge { index, actual } => {
                write!(
                    formatter,
                    "token at index {index} has {actual} bytes; \
                     maximum is {MAX_VOCABULARY_TOKEN_BYTES}",
                )
            }

            Self::ZeroFrequency { index } => {
                write!(formatter, "zero token frequency at index {index}",)
            }

            Self::CapacityExceeded { actual } => {
                write!(
                    formatter,
                    "vocabulary contains {actual} learned entries; \
                     maximum is {MAX_LEARNED_TOKENS}",
                )
            }

            Self::DuplicateToken { first, second } => {
                write!(
                    formatter,
                    "duplicate token at indices {first} and {second}",
                )
            }

            Self::InvalidIdentifier { id } => {
                write!(formatter, "invalid learned token identifier {id}",)
            }

            Self::DuplicateIdentifier { id } => {
                write!(formatter, "duplicate learned token identifier {id}",)
            }

            Self::InvalidIdentifierOrder { expected, actual } => {
                write!(
                    formatter,
                    "expected learned identifier {expected}, \
                     received {actual}",
                )
            }

            Self::InvalidRanking { index } => {
                write!(formatter, "invalid vocabulary ranking at index {index}",)
            }

            Self::FrequencyOverflow => {
                formatter.write_str("vocabulary frequency overflow")
            }

            Self::InvalidSchemaVersion { actual } => {
                write!(
                    formatter,
                    "unsupported vocabulary schema version {actual}",
                )
            }

            Self::InvalidLexicalSpecification => {
                formatter.write_str("incompatible lexical specification")
            }

            Self::InvalidVocabularySize { actual } => {
                write!(formatter, "invalid vocabulary size {actual}",)
            }

            Self::InvalidSpecialIdentifiers => {
                formatter.write_str("invalid vocabulary special identifiers")
            }

            Self::InvalidHexadecimal => {
                formatter.write_str("invalid canonical hexadecimal encoding")
            }

            Self::InvalidDigestLength => {
                formatter.write_str("invalid vocabulary digest length")
            }

            Self::IntegrityMismatch => {
                formatter.write_str("vocabulary integrity verification failed")
            }

            Self::ArtifactTooLarge { actual } => {
                write!(
                    formatter,
                    "vocabulary artifact exceeds permitted size: \
                     {actual} bytes",
                )
            }

            Self::InvalidArtifact => {
                formatter.write_str("invalid vocabulary artifact")
            }

            Self::AllocationFailed(_) => {
                formatter.write_str("vocabulary allocation failed")
            }

            Self::Io(error) => {
                write!(
                    formatter,
                    "vocabulary artifact I/O failure: {:?}",
                    error.kind(),
                )
            }
        }
    }
}

impl std::error::Error for VocabularyError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::AllocationFailed(error) => Some(error),
            Self::Io(error) => Some(error),
            _ => None,
        }
    }
}

impl From<std::collections::TryReserveError> for VocabularyError {
    fn from(error: std::collections::TryReserveError) -> Self {
        Self::AllocationFailed(error)
    }
}

impl From<std::io::Error> for VocabularyError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

// ================================================================
// Canonical learned vocabulary entries
// ================================================================

/// Immutable learned token entry.
///
/// Every entry associates one exact token byte sequence with its
/// canonical numerical identifier and observed training frequency.
///
/// Entries do not independently establish vocabulary-wide ordering
/// or uniqueness. Those invariants are enforced by [`Vocabulary`].
#[derive(Clone, PartialEq, Eq)]
pub struct VocabularyEntry {
    id: TokenId,
    token: Vec<u8>,
    frequency: u64,
}

impl VocabularyEntry {
    /// Constructs an individually validated learned token entry.
    ///
    /// # Errors
    ///
    /// Returns an error if the identifier, token bytes or frequency
    /// violate the canonical vocabulary contract.
    pub fn try_new(
        id: TokenId,
        token: Vec<u8>,
        frequency: u64,
    ) -> VocabularyResult<Self> {
        validate_learned_identifier(id)?;

        validate_observation(0, &token, frequency)?;

        Ok(Self {
            id,
            token,
            frequency,
        })
    }

    /// Returns the learned numerical identifier.
    #[must_use]
    pub const fn id(&self) -> TokenId {
        self.id
    }

    /// Returns the exact normalized token bytes.
    #[must_use]
    pub fn token(&self) -> &[u8] {
        &self.token
    }

    /// Returns the observed training frequency.
    #[must_use]
    pub const fn frequency(&self) -> u64 {
        self.frequency
    }

    /// Returns the token size in bytes.
    #[must_use]
    pub fn byte_len(&self) -> usize {
        self.token.len()
    }

    /// Returns the canonical lowercase hexadecimal token encoding.
    #[must_use]
    pub fn token_hex(&self) -> String {
        encode_hex(&self.token)
    }
}

impl fmt::Debug for VocabularyEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("VocabularyEntry")
            .field("id", &self.id)
            .field("byte_len", &self.token.len())
            .field("frequency", &self.frequency)
            .finish()
    }
}

// ================================================================
// Training frequency observations
// ================================================================

/// Owned token frequency observation supplied during fitting.
///
/// The observation must originate from canonical normalized
/// training tokens.
///
/// Multiple observations for the same token may be aggregated
/// during vocabulary construction.
#[derive(Clone, PartialEq, Eq)]
pub struct TokenFrequency {
    token: Vec<u8>,
    frequency: u64,
}

impl TokenFrequency {
    /// Constructs a validated token frequency observation.
    ///
    /// # Errors
    ///
    /// Returns an error for an empty token, oversized token or
    /// zero observed frequency.
    pub fn try_new(token: Vec<u8>, frequency: u64) -> VocabularyResult<Self> {
        validate_observation(0, &token, frequency)?;

        Ok(Self { token, frequency })
    }

    /// Returns the observed token bytes.
    #[must_use]
    pub fn token(&self) -> &[u8] {
        &self.token
    }

    /// Returns the observed frequency.
    #[must_use]
    pub const fn frequency(&self) -> u64 {
        self.frequency
    }
}

impl fmt::Debug for TokenFrequency {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TokenFrequency")
            .field("byte_len", &self.token.len())
            .field("frequency", &self.frequency)
            .finish()
    }
}

// ================================================================
// Identifier classification
// ================================================================

/// Semantic classification of a numerical vocabulary identifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum VocabularySlot {
    /// Artificial right-padding identifier.
    Padding,

    /// Unknown real-token identifier.
    Unknown,

    /// Identifier assigned to a learned token.
    Learned,

    /// Valid but unassigned learned identifier.
    Unassigned,

    /// Identifier outside the canonical vocabulary domain.
    Invalid,
}

impl VocabularySlot {
    /// Returns whether this identifier represents a real token.
    ///
    /// Unknown tokens are real tokens and must remain eligible for
    /// convolution.
    #[must_use]
    pub const fn is_real(self) -> bool {
        matches!(self, Self::Unknown | Self::Learned,)
    }

    /// Returns whether this identifier is usable in an encoded
    /// numerical sequence.
    #[must_use]
    pub const fn is_usable(self) -> bool {
        matches!(self, Self::Padding | Self::Unknown | Self::Learned,)
    }
}

// ================================================================
// Immutable canonical vocabulary
// ================================================================

/// Frozen canonical vocabulary used by neural token encoding.
///
/// The vocabulary stores entries in canonical identifier order.
///
/// A separate immutable index provides byte-ordered binary search
/// without modifying canonical identifier assignment.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::{
///     TokenFrequency,
///     Vocabulary,
///     UNK_TOKEN_ID,
/// };
///
/// let observations = [
///     TokenFrequency::try_new(
///         b"IDENT".to_vec(),
///         100,
///     ).unwrap(),
///     TokenFrequency::try_new(
///         b"return".to_vec(),
///         20,
///     ).unwrap(),
/// ];
///
/// let vocabulary =
///     Vocabulary::from_frequencies(observations).unwrap();
///
/// assert_eq!(vocabulary.encode_token(b"IDENT"), 2);
/// assert_eq!(vocabulary.encode_token(b"return"), 3);
///
/// assert_eq!(
///     vocabulary.encode_token(b"unseen"),
///     UNK_TOKEN_ID,
/// );
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct Vocabulary {
    entries: Vec<VocabularyEntry>,
    lookup_order: Vec<usize>,
    digest: VocabularyDigest,
}

// ================================================================
// Vocabulary construction
// ================================================================

impl Vocabulary {
    /// Constructs an empty learned vocabulary.
    ///
    /// Padding and unknown identifiers remain available.
    ///
    /// Every ordinary token resolves to the unknown identifier.
    ///
    /// An empty vocabulary is useful for synthetic representation
    /// tests but does not establish experimental suitability.
    #[must_use]
    pub fn empty() -> Self {
        let entries = Vec::new();

        let digest = compute_digest(&entries);

        Self {
            entries,
            lookup_order: Vec::new(),
            digest,
        }
    }

    /// Constructs a vocabulary from canonical learned entries.
    ///
    /// Entry identifiers must be consecutive, beginning at 2.
    ///
    /// Entries must follow descending frequency and ascending
    /// bytewise tie-breaking.
    ///
    /// No identifiers are silently reassigned.
    ///
    /// # Errors
    ///
    /// Returns the first vocabulary-wide invariant violation or
    /// recoverable allocation failure.
    pub fn from_entries(
        entries: Vec<VocabularyEntry>,
    ) -> VocabularyResult<Self> {
        validate_entries(&entries)?;

        let mut lookup_order = Vec::new();

        lookup_order.try_reserve_exact(entries.len())?;

        lookup_order.extend(0..entries.len());

        lookup_order.sort_unstable_by(|left, right| {
            entries[*left].token().cmp(entries[*right].token())
        });

        let digest = compute_digest(&entries);

        Ok(Self {
            entries,
            lookup_order,
            digest,
        })
    }

    /// Constructs a vocabulary from training frequency observations.
    ///
    /// Duplicate observations are aggregated using checked integer
    /// arithmetic.
    ///
    /// The complete frequency table is ranked before selecting
    /// the first 126 learned entries.
    ///
    /// Identifiers are assigned deterministically.
    ///
    /// # Scientific Responsibility
    ///
    /// The caller must supply observations from the eligible
    /// training partition exclusively.
    ///
    /// This function cannot determine dataset partition provenance
    /// from token frequencies alone.
    ///
    /// # Errors
    ///
    /// Returns an error if frequency aggregation overflows or
    /// recoverable vocabulary construction fails.
    ///
    /// Standard BTreeMap growth uses the Rust global allocator
    /// and is not guaranteed to report allocation failures through
    /// this result type.
    pub fn from_frequencies<I>(observations: I) -> VocabularyResult<Self>
    where
        I: IntoIterator<Item = TokenFrequency>,
    {
        let mut counts = BTreeMap::<Vec<u8>, u64>::new();

        for observation in observations {
            let count = counts.entry(observation.token).or_insert(0);

            *count = count
                .checked_add(observation.frequency)
                .ok_or(VocabularyError::FrequencyOverflow)?;
        }

        let mut ranked = Vec::new();

        ranked.try_reserve_exact(counts.len())?;

        ranked.extend(counts);

        ranked.sort_unstable_by(|left, right| {
            right.1.cmp(&left.1).then_with(|| left.0.cmp(&right.0))
        });

        ranked.truncate(MAX_LEARNED_TOKENS);

        let mut entries = Vec::new();

        entries.try_reserve_exact(ranked.len())?;

        for (index, (token, frequency)) in ranked.into_iter().enumerate() {
            let id = FIRST_LEARNED_TOKEN_ID + index as TokenId;

            entries.push(VocabularyEntry {
                id,
                token,
                frequency,
            });
        }

        Self::from_entries(entries)
    }
}

// ================================================================
// Vocabulary metadata
// ================================================================

impl Vocabulary {
    /// Returns the fixed neural vocabulary capacity.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        VOCABULARY_SIZE
    }

    /// Returns the number of assigned learned token entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns whether the learned vocabulary is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns whether all learned identifiers are assigned.
    #[must_use]
    pub fn is_full(&self) -> bool {
        self.len() == MAX_LEARNED_TOKENS
    }

    /// Returns the number of unassigned learned identifiers.
    #[must_use]
    pub fn unassigned_count(&self) -> usize {
        MAX_LEARNED_TOKENS - self.len()
    }

    /// Returns the number of assigned identifiers, including
    /// padding and unknown identifiers.
    #[must_use]
    pub fn assigned_count(&self) -> usize {
        self.len() + 2
    }

    /// Returns the canonical vocabulary schema version.
    #[must_use]
    pub const fn schema_version(&self) -> u32 {
        VOCABULARY_SCHEMA_VERSION
    }

    /// Returns the lexical specification identifier.
    #[must_use]
    pub const fn lexical_specification(&self) -> &'static str {
        VOCABULARY_LEXICAL_SPEC
    }

    /// Returns the canonical padding identifier.
    #[must_use]
    pub const fn padding_id(&self) -> TokenId {
        PAD_TOKEN_ID
    }

    /// Returns the canonical unknown-token identifier.
    #[must_use]
    pub const fn unknown_id(&self) -> TokenId {
        UNK_TOKEN_ID
    }

    /// Returns the sum of frequencies of selected learned tokens.
    ///
    /// Returns `None` if the sum exceeds the unsigned 64-bit domain.
    ///
    /// This sum does not include observations discarded during
    /// vocabulary selection.
    #[must_use]
    pub fn selected_frequency(&self) -> Option<u64> {
        self.entries
            .iter()
            .try_fold(0_u64, |sum, entry| sum.checked_add(entry.frequency()))
    }

    /// Returns the total number of retained learned token bytes.
    ///
    /// This excludes collection metadata, reserved capacity,
    /// lookup indices and digest storage.
    #[must_use]
    pub fn token_payload_bytes(&self) -> usize {
        self.entries.iter().map(VocabularyEntry::byte_len).sum()
    }
}

// ================================================================
// Canonical identifier lookup
// ================================================================

impl Vocabulary {
    /// Returns immutable entries in canonical identifier order.
    #[must_use]
    pub fn entries(&self) -> &[VocabularyEntry] {
        &self.entries
    }

    /// Iterates over entries in canonical identifier order.
    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = &VocabularyEntry> + DoubleEndedIterator + '_
    {
        self.entries.iter()
    }

    /// Returns an assigned learned entry by numerical identifier.
    ///
    /// Padding, unknown, unassigned and invalid identifiers return
    /// `None`.
    #[must_use]
    pub fn entry(&self, id: TokenId) -> Option<&VocabularyEntry> {
        let index =
            usize::from(id).checked_sub(usize::from(FIRST_LEARNED_TOKEN_ID))?;

        self.entries.get(index)
    }

    /// Returns the exact learned token bytes for an identifier.
    #[must_use]
    pub fn token(&self, id: TokenId) -> Option<&[u8]> {
        self.entry(id).map(VocabularyEntry::token)
    }

    /// Returns the learned frequency for an assigned identifier.
    #[must_use]
    pub fn frequency(&self, id: TokenId) -> Option<u64> {
        self.entry(id).map(VocabularyEntry::frequency)
    }

    /// Classifies an identifier using this frozen vocabulary.
    #[must_use]
    pub fn classify(&self, id: TokenId) -> VocabularySlot {
        if id == PAD_TOKEN_ID {
            return VocabularySlot::Padding;
        }

        if id == UNK_TOKEN_ID {
            return VocabularySlot::Unknown;
        }

        if usize::from(id) >= VOCABULARY_SIZE {
            return VocabularySlot::Invalid;
        }

        if self.entry(id).is_some() {
            VocabularySlot::Learned
        } else {
            VocabularySlot::Unassigned
        }
    }

    /// Returns whether an identifier is assigned and usable.
    #[must_use]
    pub fn is_assigned(&self, id: TokenId) -> bool {
        self.classify(id).is_usable()
    }

    /// Returns whether an identifier represents a real token.
    #[must_use]
    pub fn is_real_token(&self, id: TokenId) -> bool {
        self.classify(id).is_real()
    }
}

// ================================================================
// Byte-oriented token lookup
// ================================================================

impl Vocabulary {
    /// Finds an assigned learned entry using exact token bytes.
    ///
    /// Lookup does not allocate or modify vocabulary state.
    ///
    /// Unrecognized tokens return `None`.
    #[must_use]
    pub fn find(&self, token: &[u8]) -> Option<&VocabularyEntry> {
        let position = self
            .lookup_order
            .binary_search_by(|index| self.entries[*index].token().cmp(token))
            .ok()?;

        let entry_index = self.lookup_order[position];

        self.entries.get(entry_index)
    }

    /// Returns whether the exact token bytes are learned.
    #[must_use]
    pub fn contains_token(&self, token: &[u8]) -> bool {
        self.find(token).is_some()
    }

    /// Encodes one exact normalized token.
    ///
    /// Unrecognized tokens resolve to the canonical unknown
    /// identifier.
    ///
    /// This method never emits the padding identifier.
    ///
    /// Padding is exclusively introduced by sequence encoding.
    #[must_use]
    pub fn encode_token(&self, token: &[u8]) -> TokenId {
        self.find(token).map_or(UNK_TOKEN_ID, VocabularyEntry::id)
    }

    /// Lazily encodes a borrowed stream of normalized token bytes.
    ///
    /// No intermediate numerical collection is allocated by
    /// this adapter.
    ///
    /// Sequence padding, truncation and masking are not performed.
    pub fn encode_tokens<'a, 'token, I>(
        &'a self,
        tokens: I,
    ) -> impl Iterator<Item = TokenId> + 'a
    where
        I: IntoIterator<Item = &'token [u8]>,
        I::IntoIter: 'a,
        'token: 'a,
    {
        tokens
            .into_iter()
            .map(move |token| self.encode_token(token))
    }
}

// ================================================================
// Vocabulary integrity
// ================================================================

impl Vocabulary {
    /// Returns the canonical SHA-256 digest.
    #[must_use]
    pub const fn digest(&self) -> &VocabularyDigest {
        &self.digest
    }

    /// Returns the canonical lowercase hexadecimal digest.
    #[must_use]
    pub fn digest_hex(&self) -> String {
        encode_hex(&self.digest)
    }

    /// Verifies the vocabulary against a trusted expected digest.
    ///
    /// # Errors
    ///
    /// Returns an integrity mismatch if the digest differs.
    pub fn verify_digest(
        &self,
        expected: &VocabularyDigest,
    ) -> VocabularyResult<()> {
        if &self.digest == expected {
            Ok(())
        } else {
            Err(VocabularyError::IntegrityMismatch)
        }
    }

    /// Verifies the vocabulary against an expected hexadecimal
    /// SHA-256 digest.
    ///
    /// # Errors
    ///
    /// Returns a hexadecimal decoding, digest length or integrity
    /// verification error.
    pub fn verify_digest_hex(&self, expected: &str) -> VocabularyResult<()> {
        let digest = decode_digest(expected)?;

        self.verify_digest(&digest)
    }
}

// ================================================================
// Serialized vocabulary artifact schema
// ================================================================

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SerializedVocabulary {
    schema_version: u32,
    lexical_spec: String,
    vocabulary_size: usize,
    pad_id: TokenId,
    unk_id: TokenId,
    entries: Vec<SerializedEntry>,
    sha256: String,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct SerializedEntry {
    id: TokenId,
    token_hex: String,
    frequency: u64,
}

impl SerializedVocabulary {
    fn from_vocabulary(vocabulary: &Vocabulary) -> VocabularyResult<Self> {
        let mut entries = Vec::new();

        entries.try_reserve_exact(vocabulary.len())?;

        for entry in vocabulary.entries() {
            entries.push(SerializedEntry {
                id: entry.id(),
                token_hex: entry.token_hex(),
                frequency: entry.frequency(),
            });
        }

        Ok(Self {
            schema_version: VOCABULARY_SCHEMA_VERSION,
            lexical_spec: VOCABULARY_LEXICAL_SPEC.to_owned(),
            vocabulary_size: VOCABULARY_SIZE,
            pad_id: PAD_TOKEN_ID,
            unk_id: UNK_TOKEN_ID,
            entries,
            sha256: vocabulary.digest_hex(),
        })
    }

    fn into_vocabulary(self) -> VocabularyResult<Vocabulary> {
        if self.schema_version != VOCABULARY_SCHEMA_VERSION {
            return Err(VocabularyError::InvalidSchemaVersion {
                actual: self.schema_version,
            });
        }

        if self.lexical_spec != VOCABULARY_LEXICAL_SPEC {
            return Err(VocabularyError::InvalidLexicalSpecification);
        }

        if self.vocabulary_size != VOCABULARY_SIZE {
            return Err(VocabularyError::InvalidVocabularySize {
                actual: self.vocabulary_size,
            });
        }

        if self.pad_id != PAD_TOKEN_ID || self.unk_id != UNK_TOKEN_ID {
            return Err(VocabularyError::InvalidSpecialIdentifiers);
        }

        validate_capacity(self.entries.len())?;

        let expected_digest = decode_digest(&self.sha256)?;

        let mut entries = Vec::new();

        entries.try_reserve_exact(self.entries.len())?;

        for (index, entry) in self.entries.into_iter().enumerate() {
            if entry.token_hex.len() > MAX_VOCABULARY_TOKEN_BYTES * 2 {
                return Err(VocabularyError::TokenTooLarge {
                    index,
                    actual: entry.token_hex.len().div_ceil(2),
                });
            }

            let token = decode_hex(&entry.token_hex)?;

            validate_observation(index, &token, entry.frequency)?;

            entries.push(VocabularyEntry {
                id: entry.id,
                token,
                frequency: entry.frequency,
            });
        }

        let vocabulary = Vocabulary::from_entries(entries)?;

        vocabulary.verify_digest(&expected_digest)?;

        Ok(vocabulary)
    }
}

// ================================================================
// Artifact serialization
// ================================================================

impl Vocabulary {
    /// Serializes the frozen vocabulary to compact JSON bytes.
    ///
    /// The JSON representation contains the canonical digest.
    ///
    /// # Errors
    ///
    /// Returns a serialization or recoverable allocation error.
    pub fn to_json_bytes(&self) -> VocabularyResult<Vec<u8>> {
        let artifact = SerializedVocabulary::from_vocabulary(self)?;

        serde_json::to_vec(&artifact)
            .map_err(|_| VocabularyError::InvalidArtifact)
    }

    /// Serializes the vocabulary as human-readable JSON.
    ///
    /// Formatting does not affect canonical vocabulary identity.
    ///
    /// # Errors
    ///
    /// Returns a serialization or recoverable allocation error.
    pub fn to_json_pretty(&self) -> VocabularyResult<String> {
        let artifact = SerializedVocabulary::from_vocabulary(self)?;

        serde_json::to_string_pretty(&artifact)
            .map_err(|_| VocabularyError::InvalidArtifact)
    }

    /// Writes a serialized vocabulary to an existing writer.
    ///
    /// This method does not flush the writer or guarantee atomic
    /// filesystem publication.
    ///
    /// # Errors
    ///
    /// Returns serialization or I/O failures.
    pub fn write_json<W>(&self, mut writer: W) -> VocabularyResult<()>
    where
        W: Write,
    {
        let bytes = self.to_json_bytes()?;

        writer.write_all(&bytes)?;

        Ok(())
    }
}

// ================================================================
// Artifact loading
// ================================================================

impl Vocabulary {
    /// Loads and validates a serialized vocabulary artifact.
    ///
    /// Validation includes:
    ///
    /// - Serialized artifact size.
    /// - Strict JSON schema.
    /// - Lexical specification compatibility.
    /// - Canonical vocabulary capacity.
    /// - Special identifier consistency.
    /// - Learned entry validity and ordering.
    /// - SHA-256 integrity.
    ///
    /// # Errors
    ///
    /// Returns the first detected artifact or vocabulary failure.
    pub fn from_json_bytes(bytes: &[u8]) -> VocabularyResult<Self> {
        validate_artifact_size(bytes.len())?;

        let artifact: SerializedVocabulary = serde_json::from_slice(bytes)
            .map_err(|_| VocabularyError::InvalidArtifact)?;

        artifact.into_vocabulary()
    }

    /// Loads a serialized vocabulary from a UTF-8 JSON string.
    ///
    /// # Errors
    ///
    /// Returns any artifact validation or integrity failure.
    pub fn from_json(json: &str) -> VocabularyResult<Self> {
        Self::from_json_bytes(json.as_bytes())
    }

    /// Loads a vocabulary and checks its independently supplied
    /// expected digest.
    ///
    /// The internal artifact digest and external expected digest
    /// must both match.
    ///
    /// # Errors
    ///
    /// Returns artifact validation or integrity failures.
    pub fn from_verified_json_bytes(
        bytes: &[u8],
        expected: &VocabularyDigest,
    ) -> VocabularyResult<Self> {
        let vocabulary = Self::from_json_bytes(bytes)?;

        vocabulary.verify_digest(expected)?;

        Ok(vocabulary)
    }

    /// Loads a vocabulary from a bounded reader.
    ///
    /// At most one byte beyond the permitted artifact size is
    /// consumed to detect oversized inputs.
    ///
    /// # Errors
    ///
    /// Returns reader, artifact size, validation or integrity
    /// failures.
    pub fn read_json<R>(reader: R) -> VocabularyResult<Self>
    where
        R: Read,
    {
        let limit = MAX_VOCABULARY_ARTIFACT_BYTES as u64 + 1;

        let mut bounded = reader.take(limit);

        let mut bytes = Vec::new();

        bounded.read_to_end(&mut bytes)?;

        validate_artifact_size(bytes.len())?;

        Self::from_json_bytes(&bytes)
    }

    /// Loads a frozen vocabulary from a filesystem path.
    ///
    /// The file is opened read-only.
    ///
    /// No filesystem modifications are performed.
    ///
    /// # Errors
    ///
    /// Returns filesystem, artifact validation or integrity
    /// failures.
    pub fn load<P>(path: P) -> VocabularyResult<Self>
    where
        P: AsRef<Path>,
    {
        let file = File::open(path)?;

        Self::read_json(file)
    }

    /// Loads a vocabulary from a filesystem path and verifies
    /// its independently supplied expected digest.
    ///
    /// # Errors
    ///
    /// Returns filesystem, artifact validation or integrity
    /// failures.
    pub fn load_verified<P>(
        path: P,
        expected: &VocabularyDigest,
    ) -> VocabularyResult<Self>
    where
        P: AsRef<Path>,
    {
        let vocabulary = Self::load(path)?;

        vocabulary.verify_digest(expected)?;

        Ok(vocabulary)
    }
}

// ================================================================
// Standard trait integration
// ================================================================

impl Default for Vocabulary {
    fn default() -> Self {
        Self::empty()
    }
}

impl AsRef<[VocabularyEntry]> for Vocabulary {
    fn as_ref(&self) -> &[VocabularyEntry] {
        self.entries()
    }
}

impl TryFrom<Vec<VocabularyEntry>> for Vocabulary {
    type Error = VocabularyError;

    fn try_from(entries: Vec<VocabularyEntry>) -> Result<Self, Self::Error> {
        Self::from_entries(entries)
    }
}

impl<'a> IntoIterator for &'a Vocabulary {
    type Item = &'a VocabularyEntry;

    type IntoIter = core::slice::Iter<'a, VocabularyEntry>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}

impl fmt::Debug for Vocabulary {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Vocabulary")
            .field("schema_version", &VOCABULARY_SCHEMA_VERSION)
            .field("lexical_specification", &VOCABULARY_LEXICAL_SPEC)
            .field("capacity", &VOCABULARY_SIZE)
            .field("learned_entries", &self.len())
            .field("unassigned_entries", &self.unassigned_count())
            .field("token_payload_bytes", &self.token_payload_bytes())
            .field("sha256", &self.digest_hex())
            .finish()
    }
}

// ================================================================
// Internal validation
// ================================================================

fn validate_capacity(count: usize) -> VocabularyResult<()> {
    if count > MAX_LEARNED_TOKENS {
        return Err(VocabularyError::CapacityExceeded { actual: count });
    }

    Ok(())
}

fn validate_learned_identifier(id: TokenId) -> VocabularyResult<()> {
    if id < FIRST_LEARNED_TOKEN_ID || usize::from(id) >= VOCABULARY_SIZE {
        return Err(VocabularyError::InvalidIdentifier { id });
    }

    Ok(())
}

fn validate_observation(
    index: usize,
    token: &[u8],
    frequency: u64,
) -> VocabularyResult<()> {
    if token.is_empty() {
        return Err(VocabularyError::EmptyToken { index });
    }

    if token.len() > MAX_VOCABULARY_TOKEN_BYTES {
        return Err(VocabularyError::TokenTooLarge {
            index,
            actual: token.len(),
        });
    }

    if frequency == 0 {
        return Err(VocabularyError::ZeroFrequency { index });
    }

    Ok(())
}

fn validate_entries(entries: &[VocabularyEntry]) -> VocabularyResult<()> {
    validate_capacity(entries.len())?;

    let mut identifiers = [false; VOCABULARY_SIZE];

    for (index, entry) in entries.iter().enumerate() {
        validate_learned_identifier(entry.id)?;

        validate_observation(index, entry.token(), entry.frequency())?;

        let id_index = usize::from(entry.id);

        if identifiers[id_index] {
            return Err(VocabularyError::DuplicateIdentifier { id: entry.id });
        }

        identifiers[id_index] = true;
    }

    for (index, entry) in entries.iter().enumerate() {
        let expected = FIRST_LEARNED_TOKEN_ID + index as TokenId;

        if entry.id != expected {
            return Err(VocabularyError::InvalidIdentifierOrder {
                expected,
                actual: entry.id,
            });
        }

        // Vocabulary cardinality is bounded by 126, so a direct
        // duplicate check is inexpensive and avoids allocating
        // an additional validation-only lookup structure.

        for (previous_index, previous) in entries[..index].iter().enumerate() {
            if previous.token() == entry.token() {
                return Err(VocabularyError::DuplicateToken {
                    first: previous_index,
                    second: index,
                });
            }
        }
    }

    for (index, pair) in entries.windows(2).enumerate() {
        let previous = &pair[0];

        let current = &pair[1];

        let incorrect_frequency = previous.frequency() < current.frequency();

        let incorrect_tie = previous.frequency() == current.frequency()
            && previous.token() > current.token();

        if incorrect_frequency || incorrect_tie {
            return Err(VocabularyError::InvalidRanking { index: index + 1 });
        }
    }

    Ok(())
}

fn validate_artifact_size(size: usize) -> VocabularyResult<()> {
    if size > MAX_VOCABULARY_ARTIFACT_BYTES {
        return Err(VocabularyError::ArtifactTooLarge { actual: size });
    }

    Ok(())
}

// ================================================================
// Canonical hexadecimal encoding
// ================================================================

const HEX_DIGITS: &[u8; 16] = b"0123456789abcdef";

/// Encodes bytes as lowercase hexadecimal.
///
/// Each input byte produces exactly two ASCII characters.
#[must_use]
pub fn encode_hex(bytes: &[u8]) -> String {
    let mut output = String::new();

    for &byte in bytes {
        let high = usize::from(byte >> 4);

        let low = usize::from(byte & 0x0F);

        output.push(char::from(HEX_DIGITS[high]));
        output.push(char::from(HEX_DIGITS[low]));
    }

    output
}

fn decode_nibble(value: u8) -> VocabularyResult<u8> {
    match value {
        b'0'..=b'9' => Ok(value - b'0'),

        b'a'..=b'f' => Ok(value - b'a' + 10),

        _ => Err(VocabularyError::InvalidHexadecimal),
    }
}
/// Decodes canonical lowercase hexadecimal bytes.
///
/// Uppercase hexadecimal, whitespace, separators and odd-length
/// representations are rejected.
///
/// Fixed-size byte pairs are used to preserve the canonical
/// two-character hexadecimal decoding contract.
///
/// # Errors
///
/// Returns an invalid hexadecimal or recoverable allocation error.
pub fn decode_hex(value: &str) -> VocabularyResult<Vec<u8>> {
    let bytes = value.as_bytes();

    let (pairs, remainder) = bytes.as_chunks::<2>();

    if !remainder.is_empty() {
        return Err(VocabularyError::InvalidHexadecimal);
    }

    let mut output = Vec::new();

    output.try_reserve_exact(pairs.len())?;

    for &[high, low] in pairs {
        let high = decode_nibble(high)?;

        let low = decode_nibble(low)?;

        output.push((high << 4) | low);
    }

    Ok(output)
}

/// Decodes a canonical hexadecimal SHA-256 digest.
///
/// # Errors
///
/// Returns an error for incorrect length or invalid hexadecimal
/// characters.
pub fn decode_digest(value: &str) -> VocabularyResult<VocabularyDigest> {
    if value.len() != VOCABULARY_DIGEST_HEX_LENGTH {
        return Err(VocabularyError::InvalidDigestLength);
    }

    let decoded = decode_hex(value)?;

    let mut digest = [0_u8; VOCABULARY_DIGEST_BYTES];

    digest.copy_from_slice(&decoded);

    Ok(digest)
}

// ================================================================
// Canonical binary vocabulary hashing
// ================================================================
//
// SHA-256 input layout:
//
//   hash_domain                 fixed bytes, including final NUL
//   schema_version              u32 little-endian
//   lexical_spec_length         u32 little-endian
//   lexical_spec                exact UTF-8 bytes
//   vocabulary_size             u32 little-endian
//   padding_id                  u8
//   unknown_id                  u8
//   learned_entry_count         u32 little-endian
//
//   Repeated for each entry, in identifier order:
//
//       identifier              u8
//       frequency               u64 little-endian
//       token_length            u32 little-endian
//       token                   exact token bytes
//
// No JSON serialization bytes participate in the digest.
//
// ================================================================

fn compute_digest(entries: &[VocabularyEntry]) -> VocabularyDigest {
    let mut hasher = Sha256::new();

    hasher.update(VOCABULARY_HASH_DOMAIN);

    hasher.update(VOCABULARY_SCHEMA_VERSION.to_le_bytes());

    let specification = VOCABULARY_LEXICAL_SPEC.as_bytes();

    hasher.update((specification.len() as u32).to_le_bytes());

    hasher.update(specification);

    hasher.update((VOCABULARY_SIZE as u32).to_le_bytes());

    hasher.update([PAD_TOKEN_ID]);

    hasher.update([UNK_TOKEN_ID]);

    hasher.update((entries.len() as u32).to_le_bytes());

    for entry in entries {
        hasher.update([entry.id()]);

        hasher.update(entry.frequency().to_le_bytes());

        hasher.update((entry.byte_len() as u32).to_le_bytes());

        hasher.update(entry.token());
    }

    hasher.finalize().into()
}

// ================================================================
// Compile-time invariants
// ================================================================

const _: () = {
    assert!(VOCABULARY_SIZE == 128);

    assert!(MAX_LEARNED_TOKENS == 126);

    assert!(PAD_TOKEN_ID == 0);

    assert!(UNK_TOKEN_ID == 1);

    assert!(FIRST_LEARNED_TOKEN_ID == 2);

    assert!(MAX_LEARNED_TOKENS + 2 == VOCABULARY_SIZE);

    assert!(core::mem::size_of::<TokenId>() == 1);

    assert!(VOCABULARY_DIGEST_BYTES == 32);

    assert!(VOCABULARY_DIGEST_HEX_LENGTH == VOCABULARY_DIGEST_BYTES * 2);

    assert!(
        MAX_VOCABULARY_ARTIFACT_BYTES
            > MAX_LEARNED_TOKENS * MAX_VOCABULARY_TOKEN_BYTES * 2
    );
};

// ================================================================
// Unit tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::Cursor;

    use serde_json::{Value, json};

    // ------------------------------------------------------------
    // Independent synthetic fixtures
    // ------------------------------------------------------------

    fn observation(token: &[u8], frequency: u64) -> TokenFrequency {
        TokenFrequency::try_new(token.to_vec(), frequency).unwrap()
    }

    fn entry(id: TokenId, token: &[u8], frequency: u64) -> VocabularyEntry {
        VocabularyEntry::try_new(id, token.to_vec(), frequency).unwrap()
    }

    fn reference_vocabulary() -> Vocabulary {
        Vocabulary::from_frequencies([
            observation(b"return", 10),
            observation(b"IDENT", 100),
            observation(b"*", 20),
            observation(b"=", 20),
            observation(b"NUMBER", 40),
            observation(b"STRING", 30),
        ])
        .unwrap()
    }

    fn reference_artifact() -> Value {
        let vocabulary = reference_vocabulary();

        serde_json::from_slice(&vocabulary.to_json_bytes().unwrap()).unwrap()
    }

    fn load_value(value: &Value) -> VocabularyResult<Vocabulary> {
        Vocabulary::from_json_bytes(&serde_json::to_vec(value).unwrap())
    }

    // ------------------------------------------------------------
    // Entry validation
    // ------------------------------------------------------------

    #[test]
    fn valid_entry_preserves_identifier() {
        let value = entry(2, b"IDENT", 100);

        assert_eq!(value.id(), 2);
    }

    #[test]
    fn valid_entry_preserves_exact_bytes() {
        let value = entry(2, b"IDENT", 100);

        assert_eq!(value.token(), b"IDENT");
    }

    #[test]
    fn valid_entry_preserves_frequency() {
        let value = entry(2, b"IDENT", 100);

        assert_eq!(value.frequency(), 100);
    }

    #[test]
    fn empty_token_is_rejected() {
        let result = VocabularyEntry::try_new(2, Vec::new(), 10);

        assert!(matches!(result, Err(VocabularyError::EmptyToken { .. }),));
    }

    #[test]
    fn zero_frequency_is_rejected() {
        let result = VocabularyEntry::try_new(2, b"IDENT".to_vec(), 0);

        assert!(matches!(result, Err(VocabularyError::ZeroFrequency { .. }),));
    }

    #[test]
    fn learned_identifier_domain_is_exhaustive() {
        for id in u8::MIN..=u8::MAX {
            let result = VocabularyEntry::try_new(id, b"x".to_vec(), 1);

            assert_eq!(result.is_ok(), (2..=127).contains(&id),);
        }
    }

    #[test]
    fn arbitrary_token_bytes_are_preserved() {
        let bytes = [0x00, 0xFF, 0x80, 0x01];

        let value = entry(2, &bytes, 1);

        assert_eq!(value.token(), &bytes);
    }

    #[test]
    fn maximum_token_size_is_inclusive() {
        let token = vec![b'x'; MAX_VOCABULARY_TOKEN_BYTES];

        assert!(VocabularyEntry::try_new(2, token, 1).is_ok());
    }

    #[test]
    fn oversized_token_is_rejected() {
        let token = vec![b'x'; MAX_VOCABULARY_TOKEN_BYTES + 1];

        let result = VocabularyEntry::try_new(2, token, 1);

        assert!(matches!(result, Err(VocabularyError::TokenTooLarge { .. }),));
    }

    #[test]
    fn maximum_frequency_is_supported() {
        let value = entry(2, b"IDENT", u64::MAX);

        assert_eq!(value.frequency(), u64::MAX,);
    }

    // ------------------------------------------------------------
    // Observation validation
    // ------------------------------------------------------------

    #[test]
    fn observation_rejects_empty_bytes() {
        assert!(TokenFrequency::try_new(Vec::new(), 1,).is_err());
    }

    #[test]
    fn observation_rejects_zero_frequency() {
        assert!(TokenFrequency::try_new(b"IDENT".to_vec(), 0,).is_err());
    }

    #[test]
    fn observation_preserves_arbitrary_bytes() {
        let value = observation(&[0xFF, 0x00], 20);

        assert_eq!(value.token(), &[0xFF, 0x00],);

        assert_eq!(value.frequency(), 20);
    }

    // ------------------------------------------------------------
    // Empty vocabulary
    // ------------------------------------------------------------

    #[test]
    fn empty_vocabulary_contains_no_learned_tokens() {
        let vocabulary = Vocabulary::empty();

        assert!(vocabulary.is_empty());
        assert_eq!(vocabulary.len(), 0);
    }

    #[test]
    fn default_vocabulary_matches_empty_vocabulary() {
        assert_eq!(Vocabulary::default(), Vocabulary::empty(),);
    }

    #[test]
    fn empty_frequency_table_matches_empty_vocabulary() {
        let vocabulary =
            Vocabulary::from_frequencies(Vec::<TokenFrequency>::new()).unwrap();

        assert_eq!(vocabulary, Vocabulary::empty(),);
    }

    #[test]
    fn empty_entry_table_matches_empty_vocabulary() {
        let vocabulary = Vocabulary::from_entries(Vec::new()).unwrap();

        assert_eq!(vocabulary, Vocabulary::empty(),);
    }

    #[test]
    fn empty_vocabulary_preserves_special_identifiers() {
        let vocabulary = Vocabulary::empty();

        assert_eq!(vocabulary.assigned_count(), 2);

        assert_eq!(vocabulary.classify(0), VocabularySlot::Padding,);

        assert_eq!(vocabulary.classify(1), VocabularySlot::Unknown,);
    }

    #[test]
    fn empty_vocabulary_maps_tokens_to_unknown() {
        let vocabulary = Vocabulary::empty();

        for token in [
            b"IDENT".as_slice(),
            b"NUMBER".as_slice(),
            b"return".as_slice(),
            b"".as_slice(),
        ] {
            assert_eq!(vocabulary.encode_token(token), UNK_TOKEN_ID,);
        }
    }

    // ------------------------------------------------------------
    // Deterministic frequency ranking
    // ------------------------------------------------------------

    #[test]
    fn highest_frequency_receives_first_identifier() {
        let vocabulary = reference_vocabulary();

        assert_eq!(vocabulary.encode_token(b"IDENT"), 2,);
    }

    #[test]
    fn descending_frequency_order_is_preserved() {
        let vocabulary = reference_vocabulary();

        let frequencies: Vec<u64> =
            vocabulary.iter().map(VocabularyEntry::frequency).collect();

        assert_eq!(frequencies, vec![100, 40, 30, 20, 20, 10],);
    }

    #[test]
    fn equal_frequencies_use_ascending_bytes() {
        let vocabulary = reference_vocabulary();

        assert_eq!(vocabulary.encode_token(b"*"), 5,);

        assert_eq!(vocabulary.encode_token(b"="), 6,);
    }

    #[test]
    fn complete_ranking_matches_independent_fixture() {
        let vocabulary = reference_vocabulary();

        let actual: Vec<_> = vocabulary
            .iter()
            .map(|entry| (entry.id(), entry.token(), entry.frequency()))
            .collect();

        let expected = [
            (2, b"IDENT".as_slice(), 100),
            (3, b"NUMBER".as_slice(), 40),
            (4, b"STRING".as_slice(), 30),
            (5, b"*".as_slice(), 20),
            (6, b"=".as_slice(), 20),
            (7, b"return".as_slice(), 10),
        ];

        assert_eq!(actual, expected);
    }

    #[test]
    fn observation_order_does_not_affect_vocabulary() {
        let observations = [
            observation(b"a", 10),
            observation(b"b", 20),
            observation(b"c", 20),
        ];

        let forward =
            Vocabulary::from_frequencies(observations.clone()).unwrap();

        let reverse =
            Vocabulary::from_frequencies(observations.into_iter().rev())
                .unwrap();

        assert_eq!(forward, reverse);
    }

    #[test]
    fn duplicate_observations_are_aggregated() {
        let vocabulary = Vocabulary::from_frequencies([
            observation(b"a", 10),
            observation(b"a", 20),
            observation(b"b", 25),
        ])
        .unwrap();

        assert_eq!(vocabulary.len(), 2);

        assert_eq!(vocabulary.encode_token(b"a"), 2,);

        assert_eq!(vocabulary.frequency(2), Some(30),);
    }

    #[test]
    fn aggregated_and_preaggregated_inputs_agree() {
        let first = Vocabulary::from_frequencies([
            observation(b"a", 5),
            observation(b"a", 10),
            observation(b"b", 20),
        ])
        .unwrap();

        let second = Vocabulary::from_frequencies([
            observation(b"a", 15),
            observation(b"b", 20),
        ])
        .unwrap();

        assert_eq!(first, second);
    }

    #[test]
    fn duplicate_frequency_overflow_is_rejected() {
        let result = Vocabulary::from_frequencies([
            observation(b"a", u64::MAX),
            observation(b"a", 1),
        ]);

        assert!(matches!(result, Err(VocabularyError::FrequencyOverflow),));
    }

    #[test]
    fn tie_breaking_uses_unsigned_byte_order() {
        let vocabulary = Vocabulary::from_frequencies([
            observation(&[0xFF], 10),
            observation(&[0x80], 10),
            observation(&[0x00], 10),
            observation(&[0x7F], 10),
        ])
        .unwrap();

        assert_eq!(vocabulary.encode_token(&[0x00]), 2,);

        assert_eq!(vocabulary.encode_token(&[0x7F]), 3,);

        assert_eq!(vocabulary.encode_token(&[0x80]), 4,);

        assert_eq!(vocabulary.encode_token(&[0xFF]), 5,);
    }

    #[test]
    fn byte_prefix_tie_breaking_is_lexicographic() {
        let vocabulary = Vocabulary::from_frequencies([
            observation(b"abc", 1),
            observation(b"a", 1),
            observation(b"ab", 1),
        ])
        .unwrap();

        assert_eq!(vocabulary.encode_token(b"a"), 2,);

        assert_eq!(vocabulary.encode_token(b"ab"), 3,);

        assert_eq!(vocabulary.encode_token(b"abc"), 4,);
    }

    // ------------------------------------------------------------
    // Vocabulary capacity
    // ------------------------------------------------------------

    #[test]
    fn capacity_remains_fixed_for_partial_vocabularies() {
        let vocabulary = reference_vocabulary();

        assert_eq!(vocabulary.capacity(), 128);
        assert_eq!(vocabulary.len(), 6);
        assert_eq!(vocabulary.assigned_count(), 8);
        assert_eq!(vocabulary.unassigned_count(), 120);
    }

    #[test]
    fn exactly_full_vocabulary_is_supported() {
        let observations = (0..126_u8).map(|value| observation(&[value], 1));

        let vocabulary = Vocabulary::from_frequencies(observations).unwrap();

        assert!(vocabulary.is_full());
        assert_eq!(vocabulary.len(), 126);
        assert_eq!(vocabulary.assigned_count(), 128);
        assert_eq!(vocabulary.unassigned_count(), 0);
    }

    #[test]
    fn fitting_retains_only_highest_ranked_tokens() {
        let observations = (0..=255_u8)
            .map(|value| observation(&[value], u64::from(value) + 1));

        let vocabulary = Vocabulary::from_frequencies(observations).unwrap();

        assert_eq!(vocabulary.len(), 126);

        assert_eq!(vocabulary.encode_token(&[255]), 2,);

        assert_eq!(vocabulary.encode_token(&[130]), 127,);

        assert_eq!(vocabulary.encode_token(&[129]), UNK_TOKEN_ID,);
    }

    #[test]
    fn capacity_ties_use_exact_byte_order() {
        let observations =
            (0..=255_u8).rev().map(|value| observation(&[value], 10));

        let vocabulary = Vocabulary::from_frequencies(observations).unwrap();

        for value in 0..=255_u8 {
            let expected = if value < 126 { value + 2 } else { UNK_TOKEN_ID };

            assert_eq!(vocabulary.encode_token(&[value]), expected,);
        }
    }

    #[test]
    fn explicit_oversized_entry_table_is_rejected() {
        let entries = vec![entry(2, b"a", 1); 127];

        let result = Vocabulary::from_entries(entries);

        assert!(matches!(
            result,
            Err(VocabularyError::CapacityExceeded { actual: 127 }),
        ));
    }

    // ------------------------------------------------------------
    // Explicit artifact ordering
    // ------------------------------------------------------------

    #[test]
    fn valid_explicit_entries_are_preserved() {
        let vocabulary = Vocabulary::from_entries(vec![
            entry(2, b"b", 20),
            entry(3, b"a", 10),
        ])
        .unwrap();

        assert_eq!(vocabulary.encode_token(b"b"), 2,);

        assert_eq!(vocabulary.encode_token(b"a"), 3,);
    }

    #[test]
    fn duplicate_identifiers_are_rejected() {
        let result = Vocabulary::from_entries(vec![
            entry(2, b"a", 20),
            entry(2, b"b", 10),
        ]);

        assert!(matches!(
            result,
            Err(VocabularyError::DuplicateIdentifier { id: 2 }),
        ));
    }

    #[test]
    fn duplicate_token_bytes_are_rejected() {
        let result = Vocabulary::from_entries(vec![
            entry(2, b"a", 20),
            entry(3, b"a", 10),
        ]);

        assert!(matches!(
            result,
            Err(VocabularyError::DuplicateToken {
                first: 0,
                second: 1,
            }),
        ));
    }

    #[test]
    fn learned_identifier_gaps_are_rejected() {
        let result = Vocabulary::from_entries(vec![
            entry(2, b"a", 20),
            entry(4, b"b", 10),
        ]);

        assert!(matches!(
            result,
            Err(VocabularyError::InvalidIdentifierOrder {
                expected: 3,
                actual: 4,
            }),
        ));
    }

    #[test]
    fn first_learned_identifier_must_be_two() {
        let result = Vocabulary::from_entries(vec![entry(3, b"a", 20)]);

        assert!(matches!(
            result,
            Err(VocabularyError::InvalidIdentifierOrder {
                expected: 2,
                actual: 3,
            }),
        ));
    }

    #[test]
    fn increasing_frequency_is_rejected() {
        let result = Vocabulary::from_entries(vec![
            entry(2, b"a", 10),
            entry(3, b"b", 20),
        ]);

        assert!(matches!(
            result,
            Err(VocabularyError::InvalidRanking { index: 1 }),
        ));
    }

    #[test]
    fn incorrectly_ranked_ties_are_rejected() {
        let result = Vocabulary::from_entries(vec![
            entry(2, b"z", 10),
            entry(3, b"a", 10),
        ]);

        assert!(matches!(
            result,
            Err(VocabularyError::InvalidRanking { index: 1 }),
        ));
    }

    // ------------------------------------------------------------
    // Exact byte lookup
    // ------------------------------------------------------------

    #[test]
    fn every_learned_token_round_trips() {
        let vocabulary = reference_vocabulary();

        for entry in vocabulary.entries() {
            let id = vocabulary.encode_token(entry.token());

            assert_eq!(id, entry.id());

            assert_eq!(vocabulary.token(id), Some(entry.token()),);

            assert_eq!(vocabulary.frequency(id), Some(entry.frequency()),);
        }
    }

    #[test]
    fn unknown_token_maps_to_unknown_identifier() {
        assert_eq!(
            reference_vocabulary().encode_token(b"unseen"),
            UNK_TOKEN_ID,
        );
    }

    #[test]
    fn empty_token_lookup_returns_unknown() {
        assert_eq!(reference_vocabulary().encode_token(b""), UNK_TOKEN_ID,);
    }

    #[test]
    fn token_lookup_is_case_sensitive() {
        let vocabulary = reference_vocabulary();

        assert_eq!(vocabulary.encode_token(b"ident"), UNK_TOKEN_ID,);

        assert_eq!(vocabulary.encode_token(b"IDENT"), 2,);
    }

    #[test]
    fn token_lookup_does_not_trim_whitespace() {
        let vocabulary = reference_vocabulary();

        assert_eq!(vocabulary.encode_token(b" IDENT"), UNK_TOKEN_ID,);

        assert_eq!(vocabulary.encode_token(b"IDENT "), UNK_TOKEN_ID,);
    }

    #[test]
    fn token_lookup_does_not_normalize_unicode() {
        let composed = "é".as_bytes();

        let decomposed = "e\u{0301}".as_bytes();

        let vocabulary =
            Vocabulary::from_frequencies([observation(composed, 10)]).unwrap();

        assert_eq!(vocabulary.encode_token(composed), 2,);

        assert_eq!(vocabulary.encode_token(decomposed), UNK_TOKEN_ID,);
    }

    #[test]
    fn padding_spelling_is_not_a_special_identifier() {
        let vocabulary =
            Vocabulary::from_frequencies([observation(b"PAD", 10)]).unwrap();

        assert_eq!(vocabulary.encode_token(b"PAD"), 2,);
    }

    #[test]
    fn unknown_spelling_is_not_a_special_identifier() {
        let vocabulary =
            Vocabulary::from_frequencies([observation(b"UNK", 10)]).unwrap();

        assert_eq!(vocabulary.encode_token(b"UNK"), 2,);
    }

    #[test]
    fn encoding_never_emits_padding() {
        let vocabulary = reference_vocabulary();

        for value in 0..=255_u8 {
            assert_ne!(vocabulary.encode_token(&[value]), PAD_TOKEN_ID,);
        }
    }

    #[test]
    fn lookup_matches_independent_linear_reference() {
        let vocabulary = reference_vocabulary();

        for byte in 0..=255_u8 {
            let token = [byte];

            let expected = vocabulary
                .entries()
                .iter()
                .find(|entry| entry.token() == token)
                .map_or(UNK_TOKEN_ID, VocabularyEntry::id);

            assert_eq!(vocabulary.encode_token(&token), expected,);
        }
    }

    #[test]
    fn lazy_token_encoding_preserves_stream_order() {
        let vocabulary = reference_vocabulary();

        let tokens = [
            b"return".as_slice(),
            b"IDENT".as_slice(),
            b"*".as_slice(),
            b"IDENT".as_slice(),
            b"unseen".as_slice(),
        ];

        let encoded: Vec<TokenId> = vocabulary.encode_tokens(tokens).collect();

        assert_eq!(encoded, vec![7, 2, 5, 2, 1],);
    }

    #[test]
    fn encoding_an_empty_stream_produces_no_identifiers() {
        let vocabulary = reference_vocabulary();

        let encoded: Vec<TokenId> = vocabulary
            .encode_tokens(core::iter::empty::<&[u8]>())
            .collect();

        assert!(encoded.is_empty());
    }

    // ------------------------------------------------------------
    // Identifier classification
    // ------------------------------------------------------------

    #[test]
    fn every_possible_identifier_is_classified() {
        let vocabulary = reference_vocabulary();

        for id in u8::MIN..=u8::MAX {
            let expected = match id {
                0 => VocabularySlot::Padding,
                1 => VocabularySlot::Unknown,
                2..=7 => VocabularySlot::Learned,
                8..=127 => VocabularySlot::Unassigned,
                _ => VocabularySlot::Invalid,
            };

            assert_eq!(vocabulary.classify(id), expected,);
        }
    }

    #[test]
    fn padding_is_not_a_real_token() {
        assert!(!reference_vocabulary().is_real_token(PAD_TOKEN_ID));
    }

    #[test]
    fn unknown_is_a_real_token() {
        assert!(reference_vocabulary().is_real_token(UNK_TOKEN_ID));
    }

    #[test]
    fn learned_tokens_are_real_tokens() {
        let vocabulary = reference_vocabulary();

        for id in 2..=7 {
            assert!(vocabulary.is_real_token(id));
        }
    }

    #[test]
    fn reserved_unassigned_slots_are_not_real_tokens() {
        let vocabulary = reference_vocabulary();

        for id in 8..=127 {
            assert!(!vocabulary.is_real_token(id));
            assert!(!vocabulary.is_assigned(id));
        }
    }

    #[test]
    fn invalid_identifiers_are_not_usable() {
        let vocabulary = reference_vocabulary();

        for id in 128..=255 {
            assert!(!vocabulary.is_assigned(id));
        }
    }

    #[test]
    fn special_identifiers_have_no_learned_token_bytes() {
        let vocabulary = reference_vocabulary();

        assert_eq!(vocabulary.token(0), None);
        assert_eq!(vocabulary.token(1), None);
    }

    #[test]
    fn unassigned_identifiers_have_no_token_bytes() {
        let vocabulary = reference_vocabulary();

        for id in 8..=127 {
            assert_eq!(vocabulary.token(id), None);
        }
    }

    // ------------------------------------------------------------
    // Hexadecimal encoding
    // ------------------------------------------------------------

    #[test]
    fn hexadecimal_encoding_matches_known_fixture() {
        assert_eq!(encode_hex(b"IDENT"), "4944454e54",);
    }

    #[test]
    fn hexadecimal_decoding_matches_known_fixture() {
        assert_eq!(decode_hex("4944454e54").unwrap(), b"IDENT",);
    }

    #[test]
    fn all_byte_values_round_trip_through_hexadecimal() {
        let bytes: Vec<u8> = (0..=255).collect();

        let encoded = encode_hex(&bytes);

        let decoded = decode_hex(&encoded).unwrap();

        assert_eq!(bytes, decoded);
    }

    #[test]
    fn zero_bytes_preserve_leading_hexadecimal_zeroes() {
        assert_eq!(encode_hex(&[0, 1, 15]), "00010f",);
    }

    #[test]
    fn odd_length_hexadecimal_is_rejected() {
        assert!(decode_hex("abc").is_err());
    }

    #[test]
    fn uppercase_hexadecimal_is_rejected() {
        assert!(decode_hex("FF").is_err());
    }

    #[test]
    fn invalid_hexadecimal_characters_are_rejected() {
        for input in ["gg", "0x", "--", " 0", "0 ", "\n0", "é"] {
            assert!(
                decode_hex(input).is_err(),
                "unexpectedly accepted {input:?}",
            );
        }
    }

    #[test]
    fn empty_hexadecimal_is_a_valid_byte_encoding() {
        assert_eq!(encode_hex(&[]), "");

        assert!(decode_hex("").unwrap().is_empty());
    }

    #[test]
    fn digest_hexadecimal_length_is_exact() {
        assert_eq!(reference_vocabulary().digest_hex().len(), 64,);
    }

    #[test]
    fn every_incorrect_digest_length_is_rejected() {
        for length in 0..=128 {
            let value = "0".repeat(length);

            assert_eq!(decode_digest(&value).is_ok(), length == 64,);
        }
    }

    // ------------------------------------------------------------
    // Canonical SHA-256 integrity
    // ------------------------------------------------------------

    #[test]
    fn repeated_construction_produces_identical_digests() {
        let first = reference_vocabulary();

        let second = reference_vocabulary();

        assert_eq!(first.digest(), second.digest(),);
    }

    #[test]
    fn digest_round_trips_through_hexadecimal() {
        let vocabulary = reference_vocabulary();

        assert_eq!(
            decode_digest(&vocabulary.digest_hex(),).unwrap(),
            *vocabulary.digest(),
        );
    }

    #[test]
    fn matching_digest_is_accepted() {
        let vocabulary = reference_vocabulary();

        assert!(vocabulary.verify_digest(vocabulary.digest()).is_ok());
    }

    #[test]
    fn changed_digest_is_rejected() {
        let vocabulary = reference_vocabulary();

        let mut digest = *vocabulary.digest();

        digest[0] ^= 0x01;

        assert!(matches!(
            vocabulary.verify_digest(&digest),
            Err(VocabularyError::IntegrityMismatch),
        ));
    }

    #[test]
    fn every_single_bit_digest_mutation_is_rejected() {
        let vocabulary = reference_vocabulary();

        for index in 0..32 {
            for bit in 0..8 {
                let mut digest = *vocabulary.digest();

                digest[index] ^= 1_u8 << bit;

                assert!(vocabulary.verify_digest(&digest).is_err());
            }
        }
    }

    #[test]
    fn changed_token_bytes_change_digest() {
        let first =
            Vocabulary::from_frequencies([observation(b"a", 10)]).unwrap();

        let second =
            Vocabulary::from_frequencies([observation(b"b", 10)]).unwrap();

        assert_ne!(first.digest(), second.digest(),);
    }

    #[test]
    fn changed_frequency_changes_digest() {
        let first =
            Vocabulary::from_frequencies([observation(b"a", 10)]).unwrap();

        let second =
            Vocabulary::from_frequencies([observation(b"a", 11)]).unwrap();

        assert_ne!(first.digest(), second.digest(),);
    }

    #[test]
    fn changed_vocabulary_cardinality_changes_digest() {
        let first = Vocabulary::empty();

        let second =
            Vocabulary::from_frequencies([observation(b"a", 10)]).unwrap();

        assert_ne!(first.digest(), second.digest(),);
    }

    #[test]
    fn canonical_hash_matches_independent_binary_layout() {
        let vocabulary =
            Vocabulary::from_frequencies([observation(b"a", 10)]).unwrap();

        let specification = VOCABULARY_LEXICAL_SPEC.as_bytes();

        let mut bytes = b"AIVORA-VOCAB-01\0".to_vec();

        bytes.extend_from_slice(&[1, 0, 0, 0]);

        bytes.extend_from_slice(&(specification.len() as u32).to_le_bytes());

        bytes.extend_from_slice(specification);

        bytes.extend_from_slice(&[128, 0, 0, 0]);

        bytes.extend_from_slice(&[0, 1]);

        bytes.extend_from_slice(&[1, 0, 0, 0]);

        bytes.push(2);

        bytes.extend_from_slice(&[10, 0, 0, 0, 0, 0, 0, 0]);

        bytes.extend_from_slice(&[1, 0, 0, 0]);

        bytes.push(b'a');

        let expected: VocabularyDigest = Sha256::digest(&bytes).into();

        assert_eq!(vocabulary.digest(), &expected,);
    }

    // ------------------------------------------------------------
    // Artifact serialization and round-trip
    // ------------------------------------------------------------

    #[test]
    fn compact_json_round_trip_is_lossless() {
        let vocabulary = reference_vocabulary();

        let bytes = vocabulary.to_json_bytes().unwrap();

        let recovered = Vocabulary::from_json_bytes(&bytes).unwrap();

        assert_eq!(recovered, vocabulary);
    }

    #[test]
    fn pretty_json_round_trip_is_lossless() {
        let vocabulary = reference_vocabulary();

        let json = vocabulary.to_json_pretty().unwrap();

        let recovered = Vocabulary::from_json(&json).unwrap();

        assert_eq!(recovered, vocabulary);
    }

    #[test]
    fn empty_vocabulary_round_trip_is_lossless() {
        let vocabulary = Vocabulary::empty();

        let bytes = vocabulary.to_json_bytes().unwrap();

        assert_eq!(Vocabulary::from_json_bytes(&bytes).unwrap(), vocabulary,);
    }

    #[test]
    fn full_vocabulary_round_trip_is_lossless() {
        let vocabulary = Vocabulary::from_frequencies(
            (0..126_u8).map(|value| observation(&[value], 1)),
        )
        .unwrap();

        let bytes = vocabulary.to_json_bytes().unwrap();

        assert_eq!(Vocabulary::from_json_bytes(&bytes).unwrap(), vocabulary,);
    }

    #[test]
    fn arbitrary_token_bytes_survive_json_round_trip() {
        let vocabulary = Vocabulary::from_frequencies([observation(
            &[0x00, 0xFF, 0x80],
            100,
        )])
        .unwrap();

        let bytes = vocabulary.to_json_bytes().unwrap();

        let recovered = Vocabulary::from_json_bytes(&bytes).unwrap();

        assert_eq!(recovered.token(2), Some([0x00, 0xFF, 0x80].as_slice(),),);
    }

    #[test]
    fn maximum_integer_frequency_survives_round_trip() {
        let vocabulary =
            Vocabulary::from_frequencies([observation(b"a", u64::MAX)])
                .unwrap();

        let bytes = vocabulary.to_json_bytes().unwrap();

        let recovered = Vocabulary::from_json_bytes(&bytes).unwrap();

        assert_eq!(recovered.frequency(2), Some(u64::MAX),);
    }

    #[test]
    fn repeated_serialization_is_bytewise_deterministic() {
        let vocabulary = reference_vocabulary();

        let expected = vocabulary.to_json_bytes().unwrap();

        for _ in 0..16 {
            assert_eq!(vocabulary.to_json_bytes().unwrap(), expected,);
        }
    }

    #[test]
    fn json_formatting_does_not_change_digest() {
        let vocabulary = reference_vocabulary();

        let compact = vocabulary.to_json_bytes().unwrap();

        let pretty = vocabulary.to_json_pretty().unwrap();

        let first = Vocabulary::from_json_bytes(&compact).unwrap();

        let second = Vocabulary::from_json(&pretty).unwrap();

        assert_eq!(first.digest(), second.digest(),);
    }

    #[test]
    fn artifact_metadata_matches_canonical_contract() {
        let value = reference_artifact();

        assert_eq!(value["schema_version"], json!(1),);

        assert_eq!(value["vocabulary_size"], json!(128),);

        assert_eq!(value["pad_id"], json!(0));

        assert_eq!(value["unk_id"], json!(1));

        assert_eq!(value["lexical_spec"], json!(VOCABULARY_LEXICAL_SPEC),);
    }

    #[test]
    fn artifact_contains_only_assigned_learned_entries() {
        let value = reference_artifact();

        let entries = value["entries"].as_array().unwrap();

        assert_eq!(entries.len(), 6);

        assert_eq!(entries[0]["id"], json!(2),);

        assert_eq!(entries[5]["id"], json!(7),);
    }

    // ------------------------------------------------------------
    // Malformed artifact rejection
    // ------------------------------------------------------------

    #[test]
    fn empty_json_is_rejected() {
        assert!(matches!(
            Vocabulary::from_json(""),
            Err(VocabularyError::InvalidArtifact),
        ));
    }

    #[test]
    fn invalid_json_is_rejected() {
        for input in ["{", "[]", "null", "{}", "{invalid}"] {
            assert!(Vocabulary::from_json(input).is_err());
        }
    }

    #[test]
    fn invalid_utf8_json_is_rejected() {
        assert!(Vocabulary::from_json_bytes(&[0xFF]).is_err());
    }

    #[test]
    fn trailing_non_json_content_is_rejected() {
        let mut bytes = reference_vocabulary().to_json_bytes().unwrap();

        bytes.extend_from_slice(b"invalid");

        assert!(Vocabulary::from_json_bytes(&bytes).is_err());
    }

    #[test]
    fn unknown_artifact_fields_are_rejected() {
        let mut value = reference_artifact();

        value["unexpected"] = json!(true);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidArtifact),
        ));
    }

    #[test]
    fn unknown_entry_fields_are_rejected() {
        let mut value = reference_artifact();

        value["entries"][0]["unexpected"] = json!(true);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidArtifact),
        ));
    }

    #[test]
    fn duplicate_json_fields_are_rejected() {
        let original = reference_vocabulary().to_json_pretty().unwrap();

        let duplicate = original.replacen(
            "\"schema_version\": 1",
            "\"schema_version\": 1, \
             \"schema_version\": 1",
            1,
        );

        assert_ne!(original, duplicate);

        assert!(Vocabulary::from_json(&duplicate).is_err());
    }

    #[test]
    fn every_required_artifact_field_is_enforced() {
        for key in [
            "schema_version",
            "lexical_spec",
            "vocabulary_size",
            "pad_id",
            "unk_id",
            "entries",
            "sha256",
        ] {
            let mut value = reference_artifact();

            value.as_object_mut().unwrap().remove(key);

            assert!(
                load_value(&value).is_err(),
                "missing field {key} was accepted",
            );
        }
    }

    #[test]
    fn every_required_entry_field_is_enforced() {
        for key in ["id", "token_hex", "frequency"] {
            let mut value = reference_artifact();

            value["entries"][0].as_object_mut().unwrap().remove(key);

            assert!(
                load_value(&value).is_err(),
                "missing entry field {key} was accepted",
            );
        }
    }

    #[test]
    fn incompatible_schema_version_is_rejected() {
        let mut value = reference_artifact();

        value["schema_version"] = json!(2);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidSchemaVersion { actual: 2 }),
        ));
    }

    #[test]
    fn incompatible_lexical_specification_is_rejected() {
        let mut value = reference_artifact();

        value["lexical_spec"] = json!("incompatible");

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidLexicalSpecification),
        ));
    }

    #[test]
    fn incorrect_embedding_capacity_is_rejected() {
        let mut value = reference_artifact();

        value["vocabulary_size"] = json!(64);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidVocabularySize { actual: 64 }),
        ));
    }

    #[test]
    fn incorrect_padding_identifier_is_rejected() {
        let mut value = reference_artifact();

        value["pad_id"] = json!(1);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidSpecialIdentifiers),
        ));
    }

    #[test]
    fn incorrect_unknown_identifier_is_rejected() {
        let mut value = reference_artifact();

        value["unk_id"] = json!(0);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidSpecialIdentifiers),
        ));
    }

    #[test]
    fn special_identifier_cannot_be_a_learned_entry() {
        let mut value = reference_artifact();

        value["entries"][0]["id"] = json!(0);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidIdentifier { id: 0 }),
        ));
    }

    #[test]
    fn negative_token_identifier_is_rejected() {
        let mut value = reference_artifact();

        value["entries"][0]["id"] = json!(-1);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidArtifact),
        ));
    }

    #[test]
    fn overflowing_token_identifier_is_rejected() {
        let mut value = reference_artifact();

        value["entries"][0]["id"] = json!(256);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidArtifact),
        ));
    }

    #[test]
    fn fractional_frequency_is_rejected() {
        let mut value = reference_artifact();

        value["entries"][0]["frequency"] = json!(10.5);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidArtifact),
        ));
    }

    #[test]
    fn malformed_token_hexadecimal_is_rejected() {
        let mut value = reference_artifact();

        value["entries"][0]["token_hex"] = json!("zz");

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::InvalidHexadecimal),
        ));
    }

    #[test]
    fn empty_serialized_token_is_rejected() {
        let mut value = reference_artifact();

        value["entries"][0]["token_hex"] = json!("");

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::EmptyToken { .. }),
        ));
    }

    #[test]
    fn serialized_zero_frequency_is_rejected() {
        let mut value = reference_artifact();

        value["entries"][0]["frequency"] = json!(0);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::ZeroFrequency { .. }),
        ));
    }

    #[test]
    fn tampered_frequency_fails_integrity_verification() {
        let mut value = reference_artifact();

        value["entries"][0]["frequency"] = json!(101);

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::IntegrityMismatch),
        ));
    }

    #[test]
    fn tampered_token_fails_integrity_verification() {
        let mut value = reference_artifact();

        value["entries"][0]["token_hex"] = json!("61");

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::IntegrityMismatch),
        ));
    }

    #[test]
    fn tampered_digest_is_rejected() {
        let mut value = reference_artifact();

        let mut digest = *reference_vocabulary().digest();

        digest[0] ^= 1;

        value["sha256"] = json!(encode_hex(&digest));

        assert!(matches!(
            load_value(&value),
            Err(VocabularyError::IntegrityMismatch),
        ));
    }

    #[test]
    fn external_digest_rejects_another_valid_vocabulary() {
        let expected = reference_vocabulary();

        let alternate = Vocabulary::empty();

        let bytes = alternate.to_json_bytes().unwrap();

        let result =
            Vocabulary::from_verified_json_bytes(&bytes, expected.digest());

        assert!(matches!(result, Err(VocabularyError::IntegrityMismatch),));
    }

    #[test]
    fn external_matching_digest_is_accepted() {
        let vocabulary = reference_vocabulary();

        let bytes = vocabulary.to_json_bytes().unwrap();

        let recovered =
            Vocabulary::from_verified_json_bytes(&bytes, vocabulary.digest())
                .unwrap();

        assert_eq!(recovered, vocabulary);
    }

    // ------------------------------------------------------------
    // Resource limits
    // ------------------------------------------------------------

    #[test]
    fn artifact_size_boundary_is_inclusive() {
        assert!(validate_artifact_size(MAX_VOCABULARY_ARTIFACT_BYTES,).is_ok());
    }

    #[test]
    fn oversized_artifact_is_rejected_before_json_parsing() {
        let bytes = vec![b'x'; MAX_VOCABULARY_ARTIFACT_BYTES + 1];

        assert!(matches!(
            Vocabulary::from_json_bytes(&bytes),
            Err(VocabularyError::ArtifactTooLarge { .. }),
        ));
    }

    #[test]
    fn maximum_unsigned_artifact_size_is_rejected() {
        assert!(validate_artifact_size(usize::MAX).is_err());
    }

    // ------------------------------------------------------------
    // Reader and writer integration
    // ------------------------------------------------------------

    #[test]
    fn reader_round_trip_is_lossless() {
        let vocabulary = reference_vocabulary();

        let bytes = vocabulary.to_json_bytes().unwrap();

        let reader = Cursor::new(bytes);

        let recovered = Vocabulary::read_json(reader).unwrap();

        assert_eq!(recovered, vocabulary);
    }

    #[test]
    fn writer_output_matches_compact_serialization() {
        let vocabulary = reference_vocabulary();

        let mut bytes = Vec::new();

        vocabulary.write_json(&mut bytes).unwrap();

        assert_eq!(bytes, vocabulary.to_json_bytes().unwrap(),);
    }

    #[test]
    fn reader_writer_round_trip_is_lossless() {
        let vocabulary = reference_vocabulary();

        let mut bytes = Vec::new();

        vocabulary.write_json(&mut bytes).unwrap();

        let recovered = Vocabulary::read_json(Cursor::new(bytes)).unwrap();

        assert_eq!(recovered, vocabulary);
    }

    #[test]
    fn oversized_reader_is_bounded() {
        let reader = std::io::repeat(b'x');

        assert!(matches!(
            Vocabulary::read_json(reader),
            Err(VocabularyError::ArtifactTooLarge { .. }),
        ));
    }

    struct FailingReader;

    impl Read for FailingReader {
        fn read(&mut self, _buffer: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::PermissionDenied,
                "private reader diagnostic",
            ))
        }
    }

    struct FailingWriter;

    impl Write for FailingWriter {
        fn write(&mut self, _buffer: &[u8]) -> std::io::Result<usize> {
            Err(std::io::Error::new(
                std::io::ErrorKind::BrokenPipe,
                "private writer diagnostic",
            ))
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn reader_failure_preserves_io_error_kind() {
        let error = Vocabulary::read_json(FailingReader).unwrap_err();

        assert!(matches!(
            error,
            VocabularyError::Io(ref io)
                if io.kind()
                    == std::io::ErrorKind::PermissionDenied
        ));
    }

    #[test]
    fn writer_failure_preserves_io_error_kind() {
        let error = reference_vocabulary()
            .write_json(FailingWriter)
            .unwrap_err();

        assert!(matches!(
            error,
            VocabularyError::Io(ref io)
                if io.kind()
                    == std::io::ErrorKind::BrokenPipe
        ));
    }

    #[test]
    fn io_display_does_not_expose_arbitrary_message() {
        let error = Vocabulary::read_json(FailingReader).unwrap_err();

        assert!(!error.to_string().contains("private reader diagnostic",));
    }

    // ------------------------------------------------------------
    // Metadata
    // ------------------------------------------------------------

    #[test]
    fn selected_frequency_matches_independent_sum() {
        assert_eq!(reference_vocabulary().selected_frequency(), Some(220),);
    }

    #[test]
    fn selected_frequency_overflow_is_reported() {
        let vocabulary = Vocabulary::from_frequencies([
            observation(b"a", u64::MAX),
            observation(b"b", 1),
        ])
        .unwrap();

        assert_eq!(vocabulary.selected_frequency(), None,);
    }

    #[test]
    fn token_payload_size_excludes_metadata() {
        assert_eq!(reference_vocabulary().token_payload_bytes(), 25,);
    }

    #[test]
    fn entry_iteration_preserves_identifier_order() {
        let vocabulary = reference_vocabulary();

        let identifiers: Vec<TokenId> =
            vocabulary.iter().map(VocabularyEntry::id).collect();

        assert_eq!(identifiers, vec![2, 3, 4, 5, 6, 7],);
    }

    #[test]
    fn entry_iteration_supports_reverse_traversal() {
        let vocabulary = reference_vocabulary();

        let identifiers: Vec<TokenId> =
            vocabulary.iter().rev().map(VocabularyEntry::id).collect();

        assert_eq!(identifiers, vec![7, 6, 5, 4, 3, 2],);
    }

    #[test]
    fn borrowed_iteration_preserves_entries() {
        let vocabulary = reference_vocabulary();

        assert!((&vocabulary).into_iter().eq(vocabulary.iter()));
    }

    #[test]
    fn as_ref_returns_canonical_entries() {
        let vocabulary = reference_vocabulary();

        assert_eq!(vocabulary.as_ref(), vocabulary.entries(),);
    }

    // ------------------------------------------------------------
    // Ownership and concurrency
    // ------------------------------------------------------------

    #[test]
    fn vocabulary_owns_original_token_bytes() {
        let vocabulary = {
            let source = String::from("IDENT");

            Vocabulary::from_frequencies([observation(source.as_bytes(), 10)])
                .unwrap()
        };

        assert_eq!(vocabulary.encode_token(b"IDENT"), 2,);
    }

    #[test]
    fn cloned_vocabulary_preserves_digest_and_lookup() {
        let original = reference_vocabulary();

        let cloned = original.clone();

        assert_eq!(original, cloned);

        assert_eq!(cloned.encode_token(b"IDENT"), 2,);
    }

    #[test]
    fn vocabulary_supports_thread_safe_sharing() {
        fn assert_traits<T: Send + Sync>() {}

        assert_traits::<Vocabulary>();

        assert_traits::<VocabularyEntry>();

        assert_traits::<VocabularyError>();
    }

    #[test]
    fn independent_threads_share_immutable_lookup() {
        let vocabulary = reference_vocabulary();

        std::thread::scope(|scope| {
            let first = scope.spawn(|| vocabulary.encode_token(b"IDENT"));

            let second = scope.spawn(|| vocabulary.encode_token(b"IDENT"));

            assert_eq!(first.join().unwrap(), second.join().unwrap(),);
        });
    }

    // ------------------------------------------------------------
    // Diagnostic formatting
    // ------------------------------------------------------------

    #[test]
    fn entry_debug_does_not_expose_token_bytes() {
        let value = entry(2, b"private_token_identifier", 10);

        assert!(!format!("{value:?}").contains("private_token_identifier",));
    }

    #[test]
    fn vocabulary_debug_does_not_expose_token_bytes() {
        let vocabulary = Vocabulary::from_frequencies([observation(
            b"private_token_identifier",
            10,
        )])
        .unwrap();

        assert!(
            !format!("{vocabulary:?}").contains("private_token_identifier",)
        );
    }

    #[test]
    fn vocabulary_debug_reports_integrity_digest() {
        let vocabulary = reference_vocabulary();

        assert!(format!("{vocabulary:?}").contains(&vocabulary.digest_hex()));
    }

    #[test]
    fn vocabulary_error_implements_standard_error() {
        fn assert_error<T: std::error::Error>() {}

        assert_error::<VocabularyError>();
    }

    #[test]
    fn integrity_error_has_stable_code() {
        assert_eq!(
            VocabularyError::IntegrityMismatch.code(),
            "integrity_mismatch",
        );
    }

    #[test]
    fn artifact_error_has_stable_code() {
        assert_eq!(VocabularyError::InvalidArtifact.code(), "invalid_artifact",);
    }
}
