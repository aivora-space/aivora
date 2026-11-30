//! Canonical neural sequence encoding.
//!
//! This module implements immutable numerical token sequences
//! and source-code pairs for the Siamese CNN architecture.
//!
//! # Experimental Scope
//!
//! Neural sequence representations are consumed by experiment
//! E10 of the Aivora experimental architecture.
//!
//! Unlike handcrafted representations, neural sequences preserve
//! normalized lexical token ordering and allow the downstream
//! model to learn its own numerical representations.
//!
//! # Encoding Pipeline
//!
//! Source fragments are transformed through the following stages:
//!
//! 1. Canonical lexical tokenization.
//! 2. Normalized token projection.
//! 3. Deterministic prefix-suffix retention.
//! 4. Frozen vocabulary lookup.
//! 5. Artificial right padding.
//! 6. Positional layout construction.
//! 7. Numerical identifier validation.
//!
//! # Sequence Dimensions
//!
//! Every encoded sequence contains exactly 1024 numerical token
//! identifiers.
//!
//! Every numerical identifier occupies one unsigned byte.
//!
//! Sequences shorter than the fixed dimension receive artificial
//! right padding.
//!
//! Sequences exceeding the fixed dimension retain the first
//! 512 and final 512 original tokens.
//!
//! # Special Identifiers
//!
//! Identifier zero represents artificial padding.
//!
//! Identifier one represents an unknown real lexical token.
//!
//! Identifiers two through 127 represent learned vocabulary
//! entries, when assigned by the frozen vocabulary.
//!
//! Unassigned vocabulary identifiers must not appear in encoded
//! sequences.
//!
//! # Unknown Token Accounting
//!
//! Unknown token counts describe retained numerical tokens only.
//!
//! Discarded original tokens do not contribute to retained unknown
//! token counts or vocabulary coverage measurements.
//!
//! # Positional Masking
//!
//! Token validity, source segment membership and convolution
//! window validity are derived through [`SequenceLayout`].
//!
//! Explicit dense masks are not permanently stored.
//!
//! Artificial padding and windows crossing truncation boundaries
//! must not participate in downstream convolution.
//!
//! # Vocabulary Identity
//!
//! Every encoded sequence retains the canonical SHA-256 digest
//! of the frozen vocabulary used during encoding.
//!
//! Encoded pairs require matching vocabulary identities.
//!
//! Downstream model implementations must additionally verify
//! compatibility with the vocabulary identity associated with
//! their trained parameters.
//!
//! # Artifact Reconstruction
//!
//! Externally supplied numerical sequences are validated against
//! the supplied frozen vocabulary and original token count.
//!
//! Validation establishes numerical and positional consistency.
//!
//! It cannot independently prove that externally supplied
//! identifiers were extracted from a particular source fragment.
//!
//! # Allocation Characteristics
//!
//! Numerical sequence encoding uses fixed-size owned arrays.
//!
//! No intermediate vector of numerical token identifiers is
//! required.
//!
//! Direct source encoding inherits the allocation behavior of
//! the canonical lexical tokenizer.
//!
//! Encoding from an existing lexical representation does not
//! require additional heap allocation on successful execution.
//!
//! # Scientific Boundaries
//!
//! This module does not train models, fit vocabularies, execute
//! source code or establish source-code semantic equivalence.
//!
//! Lexical acceptance does not imply Python syntactic validity.
//!
//! Dataset eligibility and common-cohort requirements must be
//! established independently by the research pipeline.
//!
//! # Thread Safety
//!
//! Constructed sequences and pairs own their numerical payloads
//! and may be safely shared across independent inference
//! operations.

use core::fmt;
use core::iter::FusedIterator;
use core::ops::Range;

use aivora_lexer::{LexicalRepresentation, tokenize, tokenize_bytes};

use crate::error::{
    ArtifactKind, RepresentationError, RepresentationResult, SequenceField,
    validate_integrity, validate_sequence_length,
    validate_sequence_metadata_value, validate_token_id,
    validate_vocabulary_token,
};

use crate::mask::{
    BinaryTokenMask, BinaryWindowMask, SegmentMask, SequenceLayout,
    SequenceSegment, TokenMask, WindowMask, WindowStatus,
};

use crate::schema::{
    CNN_KERNEL_WIDTH, PAD_TOKEN_ID, PAIR_TOKEN_PAYLOAD_BYTES,
    RepresentationKind, SEQUENCE_LENGTH, SEQUENCE_TOKEN_PAYLOAD_BYTES, TokenId,
    TokenSequence, UNK_TOKEN_ID,
};

use crate::vocabulary::{
    Vocabulary, VocabularyDigest, VocabularySlot, encode_hex,
};

// ================================================================
// Canonical sequence constants
// ================================================================

/// Number of independently encoded fragments in a source pair.
pub const ENCODED_PAIR_SEQUENCE_COUNT: usize = 2;

/// Number of bytes in one numerical convolution token window.
pub const CONVOLUTION_TOKEN_WINDOW_BYTES: usize = CNN_KERNEL_WIDTH;

/// Fixed-dimensional borrowed convolution token window.
pub type ConvolutionTokenWindow = [TokenId; CNN_KERNEL_WIDTH];

/// Number of bytes occupied by an encoded sequence in native memory.
///
/// Unlike the raw numerical payload size, this measurement includes
/// positional metadata, vocabulary identity and alignment padding.
///
/// The value may depend on the compilation target.
///
/// It is not a portable serialized artifact size.
pub const ENCODED_SEQUENCE_NATIVE_BYTES: usize =
    core::mem::size_of::<EncodedSequence>();

/// Number of bytes occupied by an encoded pair in native memory.
///
/// This value includes both sequences and their associated
/// metadata.
///
/// It is not a portable serialized artifact size.
pub const ENCODED_PAIR_NATIVE_BYTES: usize =
    core::mem::size_of::<EncodedPair>();

// ================================================================
// Source fragment classification
// ================================================================

/// Canonical position of a fragment within an encoded pair.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PairSide {
    /// First source fragment.
    First = 0,

    /// Second source fragment.
    Second = 1,
}

impl PairSide {
    /// All canonical pair positions in their original order.
    pub const ALL: [Self; 2] = [Self::First, Self::Second];

    /// Returns the zero-based fragment index.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Returns the canonical fragment name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::First => "first",
            Self::Second => "second",
        }
    }

    /// Returns the opposite fragment position.
    #[must_use]
    pub const fn opposite(self) -> Self {
        match self {
            Self::First => Self::Second,
            Self::Second => Self::First,
        }
    }

    /// Resolves a zero-based fragment index.
    ///
    /// Out-of-range indices return `None`.
    #[must_use]
    pub const fn from_index(index: usize) -> Option<Self> {
        match index {
            0 => Some(Self::First),
            1 => Some(Self::Second),
            _ => None,
        }
    }
}

impl fmt::Display for PairSide {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl From<PairSide> for usize {
    fn from(side: PairSide) -> Self {
        side.index()
    }
}

// ================================================================
// Immutable encoded sequence
// ================================================================

/// Validated fixed-dimensional neural token sequence.
///
/// The sequence owns its numerical identifiers and associated
/// positional metadata.
///
/// It cannot be modified after construction.
///
/// All retained identifiers are guaranteed to represent real
/// tokens under the vocabulary supplied during construction.
///
/// Every artificial padding position contains the canonical
/// padding identifier.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::{
///     EncodedSequence,
///     TokenFrequency,
///     Vocabulary,
/// };
///
/// let vocabulary = Vocabulary::from_frequencies([
///     TokenFrequency::try_new(
///         b"IDENT".to_vec(),
///         100,
///     ).unwrap(),
///     TokenFrequency::try_new(
///         b"+".to_vec(),
///         10,
///     ).unwrap(),
/// ]).unwrap();
///
/// let sequence = EncodedSequence::from_source(
///     "x + y",
///     &vocabulary,
/// ).unwrap();
///
/// assert_eq!(sequence.retained_ids(), &[2, 3, 2]);
/// assert_eq!(sequence.original_count(), 3);
/// assert_eq!(sequence.padding_count(), 1021);
/// assert_eq!(sequence.valid_window_count(), 1);
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct EncodedSequence {
    ids: TokenSequence,
    layout: SequenceLayout,
    unknown_count: usize,
    vocabulary_digest: VocabularyDigest,
}

// ================================================================
// Validated numerical construction
// ================================================================

impl EncodedSequence {
    /// Constructs a sequence from externally supplied identifiers.
    ///
    /// The original token count determines the canonical padding
    /// and truncation layout.
    ///
    /// Every identifier is validated against the vocabulary and
    /// its positional classification.
    ///
    /// Unknown token counts are derived from the supplied
    /// retained identifiers.
    ///
    /// # Errors
    ///
    /// Returns an error for an invalid identifier, an unassigned
    /// learned identifier or inconsistent padding.
    pub fn try_new(
        ids: TokenSequence,
        original_count: usize,
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<Self> {
        let layout = SequenceLayout::new(original_count);

        let unknown_count = validate_encoded_ids(&ids, &layout, vocabulary)?;

        Ok(Self {
            ids,
            layout,
            unknown_count,
            vocabulary_digest: *vocabulary.digest(),
        })
    }

    /// Constructs a sequence from a borrowed numerical slice.
    ///
    /// The slice must contain exactly 1024 identifiers.
    ///
    /// The sequence owns a copy of the supplied numerical data.
    ///
    /// # Errors
    ///
    /// Returns a dimension, identifier, vocabulary or positional
    /// validation error.
    pub fn try_from_slice(
        ids: &[TokenId],
        original_count: usize,
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<Self> {
        validate_sequence_length(ids.len())?;

        let mut owned = [PAD_TOKEN_ID; SEQUENCE_LENGTH];

        owned.copy_from_slice(ids);

        Self::try_new(owned, original_count, vocabulary)
    }

    /// Reconstructs a sequence using externally supplied metadata.
    ///
    /// The supplied vocabulary digest must match the frozen
    /// vocabulary.
    ///
    /// The declared unknown count must equal the independently
    /// observed retained unknown token count.
    ///
    /// # Errors
    ///
    /// Returns an integrity, dimension, identifier, padding or
    /// metadata validation error.
    pub fn try_from_artifact(
        ids: &[TokenId],
        original_count: usize,
        unknown_count: usize,
        expected_digest: &VocabularyDigest,
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<Self> {
        validate_integrity(
            ArtifactKind::Vocabulary,
            expected_digest,
            vocabulary.digest(),
        )?;

        let sequence = Self::try_from_slice(ids, original_count, vocabulary)?;

        validate_sequence_metadata_value(
            SequenceField::UnknownTokenCount,
            sequence.unknown_count(),
            unknown_count,
        )?;

        Ok(sequence)
    }

    /// Constructs a canonical empty sequence.
    ///
    /// Every encoded position contains artificial padding.
    ///
    /// The empty sequence remains associated with the supplied
    /// frozen vocabulary.
    #[must_use]
    pub fn empty(vocabulary: &Vocabulary) -> Self {
        Self {
            ids: [PAD_TOKEN_ID; SEQUENCE_LENGTH],
            layout: SequenceLayout::empty(),
            unknown_count: 0,
            vocabulary_digest: *vocabulary.digest(),
        }
    }
}

// ================================================================
// Source extraction
// ================================================================

impl EncodedSequence {
    /// Tokenizes and encodes a UTF-8 source fragment.
    ///
    /// The canonical lexer determines normalized lexical tokens.
    ///
    /// Python syntactic validity is not independently checked.
    ///
    /// # Errors
    ///
    /// Returns a canonical lexical input or resource error.
    pub fn from_source(
        source: &str,
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<Self> {
        let representation = tokenize(source)?;

        Ok(Self::from_representation(&representation, vocabulary))
    }

    /// Validates, tokenizes and encodes source bytes.
    ///
    /// Input bytes must satisfy the canonical lexer source-size
    /// and UTF-8 validation requirements.
    ///
    /// # Errors
    ///
    /// Returns a canonical lexical input or resource error.
    pub fn from_source_bytes(
        source: &[u8],
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<Self> {
        let representation = tokenize_bytes(source)?;

        Ok(Self::from_representation(&representation, vocabulary))
    }

    /// Encodes an existing lexical representation.
    ///
    /// Only normalized token bytes are used.
    ///
    /// Previously constructed lexical representations can be
    /// reused without repeating source tokenization.
    ///
    /// The resulting sequence does not borrow the source,
    /// lexical representation or vocabulary.
    ///
    /// This operation requires no intermediate numerical vector.
    #[must_use]
    pub fn from_representation(
        representation: &LexicalRepresentation<'_>,
        vocabulary: &Vocabulary,
    ) -> Self {
        let tokens = representation.tokens();

        Self::encode_indexed(tokens.len(), vocabulary, |index| {
            tokens[index].normalized()
        })
    }

    /// Encodes a previously normalized token collection.
    ///
    /// All supplied tokens must be nonempty byte sequences.
    ///
    /// This method does not independently tokenize or normalize
    /// the supplied byte sequences.
    ///
    /// The caller is responsible for ensuring that tokens
    /// originate from the canonical lexical specification.
    ///
    /// # Errors
    ///
    /// Returns an error if any supplied token is empty.
    pub fn from_normalized_tokens(
        tokens: &[&[u8]],
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<Self> {
        for (index, token) in tokens.iter().enumerate() {
            validate_vocabulary_token(index, token)?;
        }

        Ok(Self::encode_indexed(tokens.len(), vocabulary, |index| {
            tokens[index]
        }))
    }

    // ------------------------------------------------------------
    // Internal allocation-free retained token encoding
    // ------------------------------------------------------------

    fn encode_indexed<'token, F>(
        original_count: usize,
        vocabulary: &Vocabulary,
        mut token_at: F,
    ) -> Self
    where
        F: FnMut(usize) -> &'token [u8],
    {
        let layout = SequenceLayout::new(original_count);

        let mut ids = [PAD_TOKEN_ID; SEQUENCE_LENGTH];

        let mut unknown_count = 0;

        for (position, original_index) in layout.original_indices().enumerate()
        {
            let id = vocabulary.encode_token(token_at(original_index));

            ids[position] = id;

            if id == UNK_TOKEN_ID {
                unknown_count += 1;
            }
        }

        Self {
            ids,
            layout,
            unknown_count,
            vocabulary_digest: *vocabulary.digest(),
        }
    }
}

// ================================================================
// Numerical payload access
// ================================================================

impl EncodedSequence {
    /// Returns the complete fixed-dimensional identifier array.
    #[must_use]
    pub const fn as_array(&self) -> &TokenSequence {
        &self.ids
    }

    /// Returns the complete encoded identifier slice.
    #[must_use]
    pub fn as_slice(&self) -> &[TokenId] {
        &self.ids
    }

    /// Consumes the sequence and returns its numerical payload.
    ///
    /// Positional metadata and vocabulary identity are discarded.
    ///
    /// The returned identifiers are not independently sufficient
    /// to reconstruct truncation metadata.
    #[must_use]
    pub fn into_array(self) -> TokenSequence {
        self.ids
    }

    /// Returns the fixed encoded numerical dimension.
    #[must_use]
    pub const fn len(&self) -> usize {
        SEQUENCE_LENGTH
    }

    /// Returns whether the sequence contains no real tokens.
    ///
    /// The encoded numerical dimension remains 1024.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.layout.is_empty()
    }

    /// Returns an identifier at an encoded position.
    ///
    /// Artificial padding positions return the padding identifier.
    ///
    /// Out-of-range positions return `None`.
    #[must_use]
    pub fn get(&self, position: usize) -> Option<TokenId> {
        self.ids.get(position).copied()
    }

    /// Returns an identifier only when the encoded position
    /// corresponds to a retained real token.
    ///
    /// Padding and out-of-range positions return `None`.
    #[must_use]
    pub fn get_real(&self, position: usize) -> Option<TokenId> {
        if self.layout.is_token_valid(position) {
            self.get(position)
        } else {
            None
        }
    }

    /// Returns the contiguous retained numerical identifier slice.
    ///
    /// For truncated sequences, this slice contains both retained
    /// segments separated by an artificial source boundary.
    #[must_use]
    pub fn retained_ids(&self) -> &[TokenId] {
        &self.ids[self.layout.retained_range()]
    }

    /// Returns the artificial right-padding identifier slice.
    #[must_use]
    pub fn padding_ids(&self) -> &[TokenId] {
        &self.ids[self.layout.padding_range()]
    }

    /// Returns the first retained contiguous source segment.
    #[must_use]
    pub fn first_segment_ids(&self) -> &[TokenId] {
        &self.ids[self.layout.first_segment_range()]
    }

    /// Returns the retained suffix of a truncated sequence.
    ///
    /// Untruncated sequences return `None`.
    #[must_use]
    pub fn second_segment_ids(&self) -> Option<&[TokenId]> {
        let range = self.layout.second_segment_range()?;

        Some(&self.ids[range])
    }

    /// Returns an encoded identifier using its original source
    /// token index.
    ///
    /// Discarded and out-of-range original indices return `None`.
    #[must_use]
    pub fn get_original(&self, original_index: usize) -> Option<TokenId> {
        let encoded_index = self.layout.encoded_index(original_index)?;

        self.get(encoded_index)
    }

    /// Returns the raw numerical token payload size in bytes.
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        SEQUENCE_TOKEN_PAYLOAD_BYTES
    }

    /// Returns the complete native sequence size in bytes.
    ///
    /// This includes metadata and native alignment padding.
    #[must_use]
    pub const fn native_bytes(&self) -> usize {
        ENCODED_SEQUENCE_NATIVE_BYTES
    }
}

// ================================================================
// Positional metadata
// ================================================================

impl EncodedSequence {
    /// Returns the immutable canonical positional layout.
    #[must_use]
    pub const fn layout(&self) -> &SequenceLayout {
        &self.layout
    }

    /// Returns the original lexical token count.
    #[must_use]
    pub const fn original_count(&self) -> usize {
        self.layout.original_count()
    }

    /// Returns the number of retained real tokens.
    #[must_use]
    pub const fn retained_count(&self) -> usize {
        self.layout.retained_count()
    }

    /// Returns the number of discarded original tokens.
    #[must_use]
    pub const fn discarded_count(&self) -> usize {
        self.layout.discarded_count()
    }

    /// Returns the number of artificial padding positions.
    #[must_use]
    pub const fn padding_count(&self) -> usize {
        self.layout.padding_count()
    }

    /// Returns the number of retained source segments.
    #[must_use]
    pub const fn segment_count(&self) -> usize {
        self.layout.segment_count()
    }

    /// Returns whether prefix-suffix truncation was applied.
    #[must_use]
    pub const fn is_truncated(&self) -> bool {
        self.layout.is_truncated()
    }

    /// Returns whether artificial right padding is present.
    #[must_use]
    pub const fn has_padding(&self) -> bool {
        self.layout.has_padding()
    }

    /// Returns whether every encoded position contains a real
    /// retained token.
    #[must_use]
    pub const fn is_full(&self) -> bool {
        self.layout.is_full()
    }

    /// Returns the artificial truncation boundary, if present.
    #[must_use]
    pub const fn seam_index(&self) -> Option<usize> {
        self.layout.seam_index()
    }

    /// Returns the segment classification at an encoded position.
    #[must_use]
    pub const fn segment(&self, position: usize) -> Option<SequenceSegment> {
        self.layout.segment(position)
    }

    /// Returns the retained original index associated with an
    /// encoded position.
    #[must_use]
    pub const fn original_index(&self, position: usize) -> Option<usize> {
        self.layout.original_index(position)
    }

    /// Returns the encoded position associated with an original
    /// source token index.
    #[must_use]
    pub const fn encoded_index(&self, original_index: usize) -> Option<usize> {
        self.layout.encoded_index(original_index)
    }
}

// ================================================================
// Unknown token metadata
// ================================================================

impl EncodedSequence {
    /// Returns the number of retained unknown real tokens.
    #[must_use]
    pub const fn unknown_count(&self) -> usize {
        self.unknown_count
    }

    /// Returns the number of retained learned tokens.
    ///
    /// Artificial padding and unknown tokens are excluded.
    #[must_use]
    pub const fn known_count(&self) -> usize {
        self.retained_count() - self.unknown_count
    }

    /// Returns whether at least one retained token is unknown.
    #[must_use]
    pub const fn has_unknown_tokens(&self) -> bool {
        self.unknown_count != 0
    }

    /// Returns whether every retained token is learned.
    ///
    /// Empty sequences return true because no retained token
    /// violates this condition.
    #[must_use]
    pub const fn all_retained_tokens_known(&self) -> bool {
        self.unknown_count == 0
    }

    /// Returns whether a nonempty retained sequence contains
    /// exclusively unknown tokens.
    ///
    /// Empty sequences return false.
    #[must_use]
    pub const fn all_retained_tokens_unknown(&self) -> bool {
        !self.is_empty() && self.unknown_count == self.retained_count()
    }

    /// Returns the fraction of retained tokens that are unknown.
    ///
    /// Empty sequences return `None`, since the denominator is
    /// zero and the observed fraction is undefined.
    #[must_use]
    pub fn unknown_fraction(&self) -> Option<f64> {
        let retained = self.retained_count();

        if retained == 0 {
            None
        } else {
            Some(self.unknown_count as f64 / retained as f64)
        }
    }

    /// Returns the fraction of retained tokens represented by
    /// learned vocabulary entries.
    ///
    /// Empty sequences return `None`.
    #[must_use]
    pub fn vocabulary_coverage(&self) -> Option<f64> {
        let retained = self.retained_count();

        if retained == 0 {
            None
        } else {
            Some(self.known_count() as f64 / retained as f64)
        }
    }

    /// Returns the fraction of original tokens retained after
    /// canonical truncation.
    ///
    /// Empty sequences return `None`.
    #[must_use]
    pub fn retention_fraction(&self) -> Option<f64> {
        let original = self.original_count();

        if original == 0 {
            None
        } else {
            Some(self.retained_count() as f64 / original as f64)
        }
    }
}

// ================================================================
// Vocabulary identity and compatibility
// ================================================================

impl EncodedSequence {
    /// Returns the canonical vocabulary identity.
    #[must_use]
    pub const fn vocabulary_digest(&self) -> &VocabularyDigest {
        &self.vocabulary_digest
    }

    /// Returns the canonical lowercase hexadecimal vocabulary
    /// digest.
    #[must_use]
    pub fn vocabulary_digest_hex(&self) -> String {
        encode_hex(&self.vocabulary_digest)
    }

    /// Returns whether this sequence was constructed using a
    /// vocabulary with the supplied canonical identity.
    #[must_use]
    pub fn matches_vocabulary(&self, vocabulary: &Vocabulary) -> bool {
        self.vocabulary_digest() == vocabulary.digest()
    }

    /// Returns whether two encoded sequences share the same
    /// canonical vocabulary identity.
    #[must_use]
    pub fn shares_vocabulary(&self, other: &Self) -> bool {
        self.vocabulary_digest() == other.vocabulary_digest()
    }

    /// Verifies compatibility with an independently supplied
    /// expected vocabulary digest.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary integrity mismatch.
    pub fn verify_vocabulary_digest(
        &self,
        expected: &VocabularyDigest,
    ) -> RepresentationResult<()> {
        validate_integrity(
            ArtifactKind::Vocabulary,
            expected,
            self.vocabulary_digest(),
        )
    }

    /// Verifies vocabulary identity and numerical consistency.
    ///
    /// This method can be used at external artifact boundaries.
    ///
    /// Ordinary inference operations do not need to repeat
    /// positional validation for immutable validated sequences.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary integrity, numerical identifier,
    /// padding or metadata validation failure.
    pub fn validate_against(
        &self,
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<()> {
        self.verify_vocabulary_digest(vocabulary.digest())?;

        let observed =
            validate_encoded_ids(&self.ids, &self.layout, vocabulary)?;

        validate_sequence_metadata_value(
            SequenceField::UnknownTokenCount,
            self.unknown_count,
            observed,
        )
    }
}

// ================================================================
// Numerical token traversal
// ================================================================

impl EncodedSequence {
    /// Iterates over all encoded numerical identifiers.
    pub fn iter(&self) -> core::slice::Iter<'_, TokenId> {
        self.ids.iter()
    }

    /// Iterates over retained numerical identifiers.
    ///
    /// Artificial padding is excluded.
    pub fn retained_iter(&self) -> core::slice::Iter<'_, TokenId> {
        self.retained_ids().iter()
    }

    /// Iterates over retained original indices and their
    /// associated numerical identifiers.
    pub fn original_entries(
        &self,
    ) -> impl ExactSizeIterator<Item = (usize, TokenId)>
    + DoubleEndedIterator
    + FusedIterator
    + '_ {
        self.layout
            .original_indices()
            .zip(self.retained_iter().copied())
    }

    /// Iterates over retained unknown token positions.
    ///
    /// Returned indices belong to the encoded numerical domain.
    pub fn unknown_indices(
        &self,
    ) -> impl DoubleEndedIterator<Item = usize> + FusedIterator + '_ {
        self.retained_iter()
            .copied()
            .enumerate()
            .filter_map(|(index, id)| {
                if id == UNK_TOKEN_ID {
                    Some(index)
                } else {
                    None
                }
            })
    }

    /// Iterates over retained learned token positions.
    pub fn known_indices(
        &self,
    ) -> impl DoubleEndedIterator<Item = usize> + FusedIterator + '_ {
        self.retained_iter()
            .copied()
            .enumerate()
            .filter_map(|(index, id)| {
                if id != UNK_TOKEN_ID {
                    Some(index)
                } else {
                    None
                }
            })
    }
}

// ================================================================
// Convolution window access
// ================================================================

impl EncodedSequence {
    /// Returns the number of valid convolution windows.
    #[must_use]
    pub const fn valid_window_count(&self) -> usize {
        self.layout.valid_window_count()
    }

    /// Returns the number of excluded convolution windows.
    #[must_use]
    pub const fn invalid_window_count(&self) -> usize {
        self.layout.invalid_window_count()
    }

    /// Returns whether the sequence contains at least one valid
    /// convolution window.
    #[must_use]
    pub const fn has_valid_windows(&self) -> bool {
        self.layout.has_valid_windows()
    }

    /// Returns the positional classification of a convolution
    /// window.
    #[must_use]
    pub const fn window_status(&self, start: usize) -> WindowStatus {
        self.layout.window_status(start)
    }

    /// Returns whether the specified convolution window is valid.
    #[must_use]
    pub const fn is_window_valid(&self, start: usize) -> bool {
        self.layout.is_window_valid(start)
    }

    /// Returns a borrowed numerical convolution window.
    ///
    /// Invalid, padded, seam-crossing and out-of-range windows
    /// return `None`.
    ///
    /// The returned fixed-size reference does not require
    /// numerical copying or additional allocation.
    #[must_use]
    pub fn window(&self, start: usize) -> Option<&ConvolutionTokenWindow> {
        self.layout.valid_window_range(start)?;

        self.ids.first_chunk_at(start)
    }

    /// Iterates over valid convolution window start indices.
    pub fn valid_window_indices(
        &self,
    ) -> impl ExactSizeIterator<Item = usize>
    + DoubleEndedIterator
    + FusedIterator
    + '_ {
        self.layout.valid_window_indices()
    }

    /// Iterates over valid numerical convolution windows.
    ///
    /// Artificial padding and truncation seam windows are
    /// excluded directly.
    ///
    /// The returned windows borrow the sequence's numerical
    /// payload.
    pub fn valid_windows(
        &self,
    ) -> impl DoubleEndedIterator<Item = (usize, &ConvolutionTokenWindow)>
    + FusedIterator
    + '_ {
        self.layout.valid_window_indices().filter_map(move |start| {
            self.window(start).map(|window| (start, window))
        })
    }

    /// Returns the original contiguous source range associated
    /// with a valid convolution window.
    #[must_use]
    pub fn original_window_range(&self, start: usize) -> Option<Range<usize>> {
        self.layout.original_window_range(start)
    }
}

// ================================================================
// Explicit mask materialization
// ================================================================

impl EncodedSequence {
    /// Materializes the canonical Boolean token validity mask.
    #[must_use]
    pub fn token_mask(&self) -> TokenMask {
        self.layout.token_mask()
    }

    /// Materializes the canonical binary token validity mask.
    #[must_use]
    pub fn binary_token_mask(&self) -> BinaryTokenMask {
        self.layout.binary_token_mask()
    }

    /// Materializes the canonical Boolean convolution mask.
    #[must_use]
    pub fn window_mask(&self) -> WindowMask {
        self.layout.window_mask()
    }

    /// Materializes the canonical binary convolution mask.
    #[must_use]
    pub fn binary_window_mask(&self) -> BinaryWindowMask {
        self.layout.binary_window_mask()
    }

    /// Materializes the canonical positional segment array.
    #[must_use]
    pub fn segment_mask(&self) -> SegmentMask {
        self.layout.segment_mask()
    }
}

// ================================================================
// Sequence trait integration
// ================================================================

impl AsRef<[TokenId]> for EncodedSequence {
    fn as_ref(&self) -> &[TokenId] {
        self.as_slice()
    }
}

impl<'a> IntoIterator for &'a EncodedSequence {
    type Item = &'a TokenId;

    type IntoIter = core::slice::Iter<'a, TokenId>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl IntoIterator for EncodedSequence {
    type Item = TokenId;

    type IntoIter = core::array::IntoIter<TokenId, SEQUENCE_LENGTH>;

    fn into_iter(self) -> Self::IntoIter {
        self.ids.into_iter()
    }
}

impl fmt::Debug for EncodedSequence {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EncodedSequence")
            .field("layout", &self.layout)
            .field("unknown_count", &self.unknown_count())
            .field("known_count", &self.known_count())
            .field("payload_bytes", &self.payload_bytes())
            .field("vocabulary_digest", &self.vocabulary_digest_hex())
            .finish()
    }
}

// ================================================================
// Immutable encoded source pair
// ================================================================

/// Validated pair of independently encoded source fragments.
///
/// Both fragments must share the same canonical frozen
/// vocabulary identity.
///
/// Fragment ordering is preserved.
///
/// Reversing a pair exchanges its sequences rather than
/// recomputing their numerical representations.
///
/// The downstream Siamese architecture is responsible for
/// producing a symmetric pair prediction.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::{
///     EncodedPair,
///     Vocabulary,
/// };
///
/// let vocabulary = Vocabulary::empty();
///
/// let pair = EncodedPair::from_sources(
///     "x + y",
///     "a + b",
///     &vocabulary,
/// ).unwrap();
///
/// assert_eq!(pair.first().retained_count(), 3);
/// assert_eq!(pair.second().retained_count(), 3);
/// assert_eq!(pair.payload_bytes(), 2048);
///
/// assert_eq!(
///     pair.vocabulary_digest(),
///     vocabulary.digest(),
/// );
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct EncodedPair {
    first: EncodedSequence,
    second: EncodedSequence,
}

// ================================================================
// Pair construction
// ================================================================

impl EncodedPair {
    /// Constructs a pair from independently validated sequences.
    ///
    /// Both sequences must share the same vocabulary identity.
    ///
    /// No source tokenization or numerical encoding is repeated.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary integrity mismatch if the sequences
    /// were encoded using different frozen vocabulary identities.
    pub fn try_new(
        first: EncodedSequence,
        second: EncodedSequence,
    ) -> RepresentationResult<Self> {
        first.verify_vocabulary_digest(second.vocabulary_digest())?;

        Ok(Self { first, second })
    }

    /// Constructs a pair from two UTF-8 source fragments.
    ///
    /// The first fragment is processed before the second.
    ///
    /// Both fragments use the same immutable vocabulary.
    ///
    /// # Errors
    ///
    /// Returns the first detected lexical input or resource error.
    pub fn from_sources(
        first: &str,
        second: &str,
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<Self> {
        let first = EncodedSequence::from_source(first, vocabulary)?;

        let second = EncodedSequence::from_source(second, vocabulary)?;

        Ok(Self { first, second })
    }

    /// Constructs a pair from two source byte slices.
    ///
    /// Both fragments are independently validated and tokenized.
    ///
    /// # Errors
    ///
    /// Returns the first detected lexical input or resource error.
    pub fn from_source_bytes(
        first: &[u8],
        second: &[u8],
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<Self> {
        let first = EncodedSequence::from_source_bytes(first, vocabulary)?;

        let second = EncodedSequence::from_source_bytes(second, vocabulary)?;

        Ok(Self { first, second })
    }

    /// Encodes a pair of existing lexical representations.
    ///
    /// Neither source fragment is tokenized again.
    ///
    /// Both sequences share the supplied vocabulary identity.
    #[must_use]
    pub fn from_representations(
        first: &LexicalRepresentation<'_>,
        second: &LexicalRepresentation<'_>,
        vocabulary: &Vocabulary,
    ) -> Self {
        Self {
            first: EncodedSequence::from_representation(first, vocabulary),

            second: EncodedSequence::from_representation(second, vocabulary),
        }
    }

    /// Encodes two precomputed normalized token collections.
    ///
    /// The supplied tokens are not independently normalized.
    ///
    /// # Errors
    ///
    /// Returns an error if either token collection contains an
    /// empty token byte sequence.
    pub fn from_normalized_tokens(
        first: &[&[u8]],
        second: &[&[u8]],
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<Self> {
        let first = EncodedSequence::from_normalized_tokens(first, vocabulary)?;

        let second =
            EncodedSequence::from_normalized_tokens(second, vocabulary)?;

        Ok(Self { first, second })
    }

    /// Constructs a pair from two numerical identifier arrays.
    ///
    /// Each sequence is validated independently against the
    /// supplied original token count and frozen vocabulary.
    ///
    /// # Errors
    ///
    /// Returns the first detected numerical sequence validation
    /// failure.
    pub fn try_from_arrays(
        first: TokenSequence,
        first_original_count: usize,
        second: TokenSequence,
        second_original_count: usize,
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<Self> {
        let first =
            EncodedSequence::try_new(first, first_original_count, vocabulary)?;

        let second = EncodedSequence::try_new(
            second,
            second_original_count,
            vocabulary,
        )?;

        Ok(Self { first, second })
    }

    /// Constructs a pair containing two empty sequences.
    ///
    /// Both sequences retain the supplied vocabulary identity.
    #[must_use]
    pub fn empty(vocabulary: &Vocabulary) -> Self {
        Self {
            first: EncodedSequence::empty(vocabulary),
            second: EncodedSequence::empty(vocabulary),
        }
    }
}

// ================================================================
// Pair representation access
// ================================================================

impl EncodedPair {
    /// Returns the canonical representation kind.
    #[must_use]
    pub const fn kind(&self) -> RepresentationKind {
        RepresentationKind::SequencePair
    }

    /// Returns the first encoded source fragment.
    #[must_use]
    pub const fn first(&self) -> &EncodedSequence {
        &self.first
    }

    /// Returns the second encoded source fragment.
    #[must_use]
    pub const fn second(&self) -> &EncodedSequence {
        &self.second
    }

    /// Returns a sequence using its semantic pair position.
    #[must_use]
    pub const fn sequence(&self, side: PairSide) -> &EncodedSequence {
        match side {
            PairSide::First => &self.first,
            PairSide::Second => &self.second,
        }
    }

    /// Returns a sequence using its zero-based pair index.
    ///
    /// Out-of-range indices return `None`.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&EncodedSequence> {
        PairSide::from_index(index).map(|side| self.sequence(side))
    }

    /// Returns borrowed references to both sequences.
    #[must_use]
    pub const fn as_sequences(&self) -> [&EncodedSequence; 2] {
        [&self.first, &self.second]
    }

    /// Consumes the pair and returns its independently validated
    /// sequences.
    #[must_use]
    pub fn into_sequences(self) -> (EncodedSequence, EncodedSequence) {
        (self.first, self.second)
    }

    /// Returns references to both fixed-dimensional numerical
    /// identifier arrays.
    #[must_use]
    pub const fn as_arrays(&self) -> [&TokenSequence; 2] {
        [self.first.as_array(), self.second.as_array()]
    }

    /// Consumes the pair and returns both numerical arrays.
    ///
    /// Positional metadata and vocabulary identity are discarded.
    #[must_use]
    pub fn into_arrays(self) -> [TokenSequence; 2] {
        [self.first.into_array(), self.second.into_array()]
    }

    /// Returns the number of encoded source fragments.
    #[must_use]
    pub const fn len(&self) -> usize {
        ENCODED_PAIR_SEQUENCE_COUNT
    }

    /// Returns whether both source fragments contain no real
    /// retained tokens.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.first.is_empty() && self.second.is_empty()
    }

    /// Returns whether either source fragment is empty.
    #[must_use]
    pub const fn has_empty_sequence(&self) -> bool {
        self.first.is_empty() || self.second.is_empty()
    }

    /// Returns the combined raw numerical token payload size.
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        PAIR_TOKEN_PAYLOAD_BYTES
    }

    /// Returns the complete native pair size in bytes.
    #[must_use]
    pub const fn native_bytes(&self) -> usize {
        ENCODED_PAIR_NATIVE_BYTES
    }
}

// ================================================================
// Pair reversal
// ================================================================

impl EncodedPair {
    /// Consumes the pair and reverses its fragment ordering.
    ///
    /// Numerical identifiers, masks and vocabulary identity are
    /// preserved.
    #[must_use]
    pub fn into_reversed(self) -> Self {
        Self {
            first: self.second,
            second: self.first,
        }
    }

    /// Returns an independently owned reversed pair.
    ///
    /// Both numerical sequences are cloned without repeating
    /// lexical extraction or vocabulary lookup.
    #[must_use]
    pub fn reversed(&self) -> Self {
        Self {
            first: self.second.clone(),
            second: self.first.clone(),
        }
    }
}

// ================================================================
// Pair aggregate metadata
// ================================================================

impl EncodedPair {
    /// Returns the original token counts in pair order.
    #[must_use]
    pub const fn original_counts(&self) -> [usize; 2] {
        [self.first.original_count(), self.second.original_count()]
    }

    /// Returns the checked sum of original token counts.
    ///
    /// Returns `None` if externally reconstructed metadata
    /// exceeds the combined native unsigned integer domain.
    #[must_use]
    pub const fn total_original_count(&self) -> Option<usize> {
        self.first
            .original_count()
            .checked_add(self.second.original_count())
    }

    /// Returns the combined number of retained real tokens.
    #[must_use]
    pub const fn total_retained_count(&self) -> usize {
        self.first.retained_count() + self.second.retained_count()
    }

    /// Returns the combined number of artificial padding positions.
    #[must_use]
    pub const fn total_padding_count(&self) -> usize {
        self.first.padding_count() + self.second.padding_count()
    }

    /// Returns the checked combined discarded original count.
    #[must_use]
    pub const fn total_discarded_count(&self) -> Option<usize> {
        self.first
            .discarded_count()
            .checked_add(self.second.discarded_count())
    }

    /// Returns the combined number of retained unknown tokens.
    #[must_use]
    pub const fn total_unknown_count(&self) -> usize {
        self.first.unknown_count() + self.second.unknown_count()
    }

    /// Returns the combined number of retained learned tokens.
    #[must_use]
    pub const fn total_known_count(&self) -> usize {
        self.first.known_count() + self.second.known_count()
    }

    /// Returns the number of truncated fragments.
    ///
    /// The returned value belongs to the inclusive domain zero
    /// through two.
    #[must_use]
    pub const fn truncated_sequence_count(&self) -> usize {
        self.first.is_truncated() as usize + self.second.is_truncated() as usize
    }

    /// Returns whether either fragment required truncation.
    #[must_use]
    pub const fn has_truncation(&self) -> bool {
        self.first.is_truncated() || self.second.is_truncated()
    }

    /// Returns the total number of valid convolution windows
    /// across both independent source fragments.
    #[must_use]
    pub const fn total_valid_window_count(&self) -> usize {
        self.first.valid_window_count() + self.second.valid_window_count()
    }

    /// Returns the total number of excluded convolution windows.
    #[must_use]
    pub const fn total_invalid_window_count(&self) -> usize {
        self.first.invalid_window_count() + self.second.invalid_window_count()
    }

    /// Returns whether both fragments contain valid convolution
    /// windows.
    #[must_use]
    pub const fn both_have_valid_windows(&self) -> bool {
        self.first.has_valid_windows() && self.second.has_valid_windows()
    }

    /// Returns whether either fragment contains valid convolution
    /// windows.
    #[must_use]
    pub const fn has_valid_windows(&self) -> bool {
        self.first.has_valid_windows() || self.second.has_valid_windows()
    }

    /// Returns the fraction of combined retained tokens that
    /// are unknown.
    ///
    /// Empty pairs return `None`.
    #[must_use]
    pub fn unknown_fraction(&self) -> Option<f64> {
        let retained = self.total_retained_count();

        if retained == 0 {
            None
        } else {
            Some(self.total_unknown_count() as f64 / retained as f64)
        }
    }

    /// Returns combined token-weighted vocabulary coverage.
    ///
    /// This measurement is computed from combined token counts
    /// rather than averaging per-fragment coverage fractions.
    ///
    /// Empty pairs return `None`.
    #[must_use]
    pub fn vocabulary_coverage(&self) -> Option<f64> {
        let retained = self.total_retained_count();

        if retained == 0 {
            None
        } else {
            Some(self.total_known_count() as f64 / retained as f64)
        }
    }
}

// ================================================================
// Pair vocabulary compatibility
// ================================================================

impl EncodedPair {
    /// Returns the common canonical vocabulary identity.
    #[must_use]
    pub const fn vocabulary_digest(&self) -> &VocabularyDigest {
        self.first.vocabulary_digest()
    }

    /// Returns the common lowercase hexadecimal vocabulary digest.
    #[must_use]
    pub fn vocabulary_digest_hex(&self) -> String {
        self.first.vocabulary_digest_hex()
    }

    /// Returns whether the pair matches the supplied vocabulary.
    #[must_use]
    pub fn matches_vocabulary(&self, vocabulary: &Vocabulary) -> bool {
        self.first.matches_vocabulary(vocabulary)
    }

    /// Verifies compatibility with an expected vocabulary digest.
    ///
    /// # Errors
    ///
    /// Returns a vocabulary integrity mismatch.
    pub fn verify_vocabulary_digest(
        &self,
        expected: &VocabularyDigest,
    ) -> RepresentationResult<()> {
        self.first.verify_vocabulary_digest(expected)
    }

    /// Independently validates both numerical sequences against
    /// the supplied frozen vocabulary.
    ///
    /// # Errors
    ///
    /// Returns the first detected vocabulary, numerical,
    /// positional or metadata validation failure.
    pub fn validate_against(
        &self,
        vocabulary: &Vocabulary,
    ) -> RepresentationResult<()> {
        self.first.validate_against(vocabulary)?;

        self.second.validate_against(vocabulary)
    }
}

// ================================================================
// Pair traversal and trait integration
// ================================================================

impl EncodedPair {
    /// Iterates over both sequences in canonical pair order.
    pub fn iter(
        &self,
    ) -> impl ExactSizeIterator<Item = &EncodedSequence>
    + DoubleEndedIterator
    + FusedIterator
    + '_ {
        self.as_sequences().into_iter()
    }
}

impl<'a> IntoIterator for &'a EncodedPair {
    type Item = &'a EncodedSequence;

    type IntoIter = core::array::IntoIter<&'a EncodedSequence, 2>;

    fn into_iter(self) -> Self::IntoIter {
        self.as_sequences().into_iter()
    }
}

impl IntoIterator for EncodedPair {
    type Item = EncodedSequence;

    type IntoIter = core::array::IntoIter<EncodedSequence, 2>;

    fn into_iter(self) -> Self::IntoIter {
        [self.first, self.second].into_iter()
    }
}

impl fmt::Debug for EncodedPair {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("EncodedPair")
            .field("first", &self.first)
            .field("second", &self.second)
            .field("total_retained_count", &self.total_retained_count())
            .field("total_unknown_count", &self.total_unknown_count())
            .field("payload_bytes", &self.payload_bytes())
            .finish()
    }
}

// ================================================================
// Public sequence encoding interface
// ================================================================

/// Encodes one UTF-8 source fragment.
///
/// # Errors
///
/// Returns a canonical lexical input or resource error.
pub fn encode_sequence(
    source: &str,
    vocabulary: &Vocabulary,
) -> RepresentationResult<EncodedSequence> {
    EncodedSequence::from_source(source, vocabulary)
}

/// Encodes one source byte slice.
///
/// # Errors
///
/// Returns a canonical lexical input or resource error.
pub fn encode_sequence_bytes(
    source: &[u8],
    vocabulary: &Vocabulary,
) -> RepresentationResult<EncodedSequence> {
    EncodedSequence::from_source_bytes(source, vocabulary)
}

/// Encodes an existing lexical representation.
#[must_use]
pub fn encode_sequence_from_representation(
    representation: &LexicalRepresentation<'_>,
    vocabulary: &Vocabulary,
) -> EncodedSequence {
    EncodedSequence::from_representation(representation, vocabulary)
}

/// Encodes precomputed normalized token bytes.
///
/// # Errors
///
/// Returns an error if any supplied token is empty.
pub fn encode_normalized_tokens(
    tokens: &[&[u8]],
    vocabulary: &Vocabulary,
) -> RepresentationResult<EncodedSequence> {
    EncodedSequence::from_normalized_tokens(tokens, vocabulary)
}

/// Encodes two UTF-8 source fragments.
///
/// # Errors
///
/// Returns the first detected lexical input or resource error.
pub fn represent_sequence_pair(
    first: &str,
    second: &str,
    vocabulary: &Vocabulary,
) -> RepresentationResult<EncodedPair> {
    EncodedPair::from_sources(first, second, vocabulary)
}

/// Encodes two source byte slices.
///
/// # Errors
///
/// Returns the first detected lexical input or resource error.
pub fn represent_sequence_pair_bytes(
    first: &[u8],
    second: &[u8],
    vocabulary: &Vocabulary,
) -> RepresentationResult<EncodedPair> {
    EncodedPair::from_source_bytes(first, second, vocabulary)
}

/// Encodes two existing lexical representations.
#[must_use]
pub fn represent_sequence_pair_from_representations(
    first: &LexicalRepresentation<'_>,
    second: &LexicalRepresentation<'_>,
    vocabulary: &Vocabulary,
) -> EncodedPair {
    EncodedPair::from_representations(first, second, vocabulary)
}

// ================================================================
// Internal fixed-dimensional window access
// ================================================================

trait FixedWindowAccess {
    fn first_chunk_at(&self, start: usize) -> Option<&ConvolutionTokenWindow>;
}

impl FixedWindowAccess for TokenSequence {
    fn first_chunk_at(&self, start: usize) -> Option<&ConvolutionTokenWindow> {
        self.get(start..)?.first_chunk::<CNN_KERNEL_WIDTH>()
    }
}

// ================================================================
// Internal numerical sequence validation
// ================================================================

fn validate_encoded_ids(
    ids: &TokenSequence,
    layout: &SequenceLayout,
    vocabulary: &Vocabulary,
) -> RepresentationResult<usize> {
    let mut unknown_count = 0;

    for (position, &id) in ids.iter().enumerate() {
        validate_token_id(position, id)?;

        if layout.is_padding_position(position) {
            if id != PAD_TOKEN_ID {
                return Err(RepresentationError::MissingPadding {
                    position,
                    id,
                });
            }

            continue;
        }

        match vocabulary.classify(id) {
            VocabularySlot::Padding => {
                return Err(RepresentationError::UnexpectedPadding {
                    position,
                });
            }

            VocabularySlot::Unknown => {
                unknown_count += 1;
            }

            VocabularySlot::Learned => {}

            VocabularySlot::Unassigned => {
                return Err(RepresentationError::UnassignedVocabularyId { id });
            }

            VocabularySlot::Invalid => {
                return Err(RepresentationError::InvalidTokenId {
                    position,
                    id,
                });
            }
        }
    }

    Ok(unknown_count)
}

// ================================================================
// Compile-time representation invariants
// ================================================================

const _: () = {
    assert!(SEQUENCE_LENGTH == 1024);

    assert!(CNN_KERNEL_WIDTH == 3);

    assert!(PAD_TOKEN_ID == 0);

    assert!(UNK_TOKEN_ID == 1);

    assert!(ENCODED_PAIR_SEQUENCE_COUNT == 2);

    assert!(core::mem::size_of::<TokenId>() == 1);

    assert!(
        core::mem::size_of::<TokenSequence>() == SEQUENCE_TOKEN_PAYLOAD_BYTES
    );

    assert!(
        core::mem::size_of::<ConvolutionTokenWindow>()
            == CONVOLUTION_TOKEN_WINDOW_BYTES
    );

    assert!(PAIR_TOKEN_PAYLOAD_BYTES == SEQUENCE_TOKEN_PAYLOAD_BYTES * 2);

    assert!(ENCODED_SEQUENCE_NATIVE_BYTES >= SEQUENCE_TOKEN_PAYLOAD_BYTES);

    assert!(ENCODED_PAIR_NATIVE_BYTES >= PAIR_TOKEN_PAYLOAD_BYTES);

    assert!(core::mem::size_of::<PairSide>() == 1);
};

// ================================================================
// Unit tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use crate::vocabulary::TokenFrequency;

    const BOUNDARY_COUNTS: [usize; 15] = [
        0, 1, 2, 3, 4, 510, 511, 512, 513, 1021, 1022, 1023, 1024, 1025, 2048,
    ];

    // ------------------------------------------------------------
    // Independent synthetic fixtures
    // ------------------------------------------------------------

    fn observation(token: &[u8], frequency: u64) -> TokenFrequency {
        TokenFrequency::try_new(token.to_vec(), frequency).unwrap()
    }

    fn reference_vocabulary() -> Vocabulary {
        Vocabulary::from_frequencies([
            observation(b"IDENT", 100),
            observation(b"NUMBER", 40),
            observation(b"STRING", 30),
            observation(b"*", 20),
            observation(b"=", 20),
            observation(b"return", 10),
        ])
        .unwrap()
    }

    fn repeated_tokens(token: &[u8], count: usize) -> Vec<&[u8]> {
        vec![token; count]
    }

    fn encode_repeated(
        token: &[u8],
        count: usize,
        vocabulary: &Vocabulary,
    ) -> EncodedSequence {
        EncodedSequence::from_normalized_tokens(
            &repeated_tokens(token, count),
            vocabulary,
        )
        .unwrap()
    }

    fn reference_sequence(
        tokens: &[&[u8]],
        vocabulary: &Vocabulary,
    ) -> TokenSequence {
        let mut retained = Vec::new();

        if tokens.len() <= 1024 {
            retained.extend_from_slice(tokens);
        } else {
            retained.extend_from_slice(&tokens[..512]);

            retained.extend_from_slice(&tokens[tokens.len() - 512..]);
        }

        let mut expected = [0; 1024];

        for (position, token) in retained.into_iter().enumerate() {
            expected[position] = vocabulary
                .entries()
                .iter()
                .find(|entry| entry.token() == token)
                .map_or(1, |entry| entry.id());
        }

        expected
    }

    fn reference_tokens(count: usize) -> Vec<&'static [u8]> {
        let alphabet: [&[u8]; 7] = [
            b"IDENT", b"NUMBER", b"STRING", b"*", b"=", b"return", b"unseen",
        ];

        (0..count)
            .map(|index| alphabet[index % alphabet.len()])
            .collect()
    }

    // ------------------------------------------------------------
    // Pair position metadata
    // ------------------------------------------------------------

    #[test]
    fn pair_side_indices_are_canonical() {
        assert_eq!(PairSide::First.index(), 0);
        assert_eq!(PairSide::Second.index(), 1);
    }

    #[test]
    fn pair_side_order_is_canonical() {
        assert_eq!(PairSide::ALL, [PairSide::First, PairSide::Second],);
    }

    #[test]
    fn pair_side_indices_round_trip() {
        for side in PairSide::ALL {
            assert_eq!(PairSide::from_index(side.index()), Some(side),);
        }
    }

    #[test]
    fn invalid_pair_side_indices_are_rejected() {
        for index in [2, 3, 100, usize::MAX] {
            assert_eq!(PairSide::from_index(index), None,);
        }
    }

    #[test]
    fn opposite_pair_positions_round_trip() {
        for side in PairSide::ALL {
            assert_ne!(side, side.opposite());

            assert_eq!(side.opposite().opposite(), side,);
        }
    }

    #[test]
    fn pair_side_display_matches_name() {
        for side in PairSide::ALL {
            assert_eq!(side.to_string(), side.name(),);
        }
    }

    #[test]
    fn pair_side_conversion_preserves_index() {
        let first: usize = PairSide::First.into();
        let second: usize = PairSide::Second.into();

        assert_eq!(first, 0);
        assert_eq!(second, 1);
    }

    // ------------------------------------------------------------
    // Empty sequence construction
    // ------------------------------------------------------------

    #[test]
    fn empty_sequence_contains_only_padding() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        assert_eq!(sequence.as_array(), &[0; 1024]);
        assert!(sequence.is_empty());
    }

    #[test]
    fn empty_sequence_preserves_fixed_dimension() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        assert_eq!(sequence.len(), 1024);
        assert_eq!(sequence.payload_bytes(), 1024);
    }

    #[test]
    fn empty_sequence_has_no_real_tokens() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        assert_eq!(sequence.original_count(), 0);
        assert_eq!(sequence.retained_count(), 0);
        assert_eq!(sequence.known_count(), 0);
        assert_eq!(sequence.unknown_count(), 0);
    }

    #[test]
    fn empty_sequence_has_no_valid_windows() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        assert_eq!(sequence.valid_window_count(), 0);
        assert_eq!(sequence.invalid_window_count(), 1022);

        assert!(!sequence.has_valid_windows());
    }

    #[test]
    fn empty_sequence_coverage_is_undefined() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        assert_eq!(sequence.vocabulary_coverage(), None);
        assert_eq!(sequence.unknown_fraction(), None);
        assert_eq!(sequence.retention_fraction(), None);
    }

    #[test]
    fn empty_sequence_preserves_vocabulary_identity() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        assert_eq!(sequence.vocabulary_digest(), vocabulary.digest(),);
    }

    #[test]
    fn empty_source_matches_explicit_empty_sequence() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("", &vocabulary).unwrap();

        assert_eq!(sequence, EncodedSequence::empty(&vocabulary),);
    }

    #[test]
    fn whitespace_only_source_has_no_real_tokens() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence(" \t\n\r\n ", &vocabulary).unwrap();

        assert!(sequence.is_empty());
    }

    #[test]
    fn comment_only_source_has_no_real_tokens() {
        let vocabulary = reference_vocabulary();

        let sequence =
            encode_sequence("# ignored comment\n", &vocabulary).unwrap();

        assert!(sequence.is_empty());
    }

    // ------------------------------------------------------------
    // Known token encoding
    // ------------------------------------------------------------

    #[test]
    fn identifier_normalization_matches_expected_id() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("variable_name", &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[2]);
    }

    #[test]
    fn numerical_literal_normalization_is_preserved() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("123", &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[3]);
    }

    #[test]
    fn string_literal_normalization_is_preserved() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("'hello'", &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[4]);
    }

    #[test]
    fn operators_preserve_exact_vocabulary_mapping() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x * y", &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[2, 5, 2],);
    }

    #[test]
    fn keywords_preserve_exact_vocabulary_mapping() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("return x", &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[7, 2],);
    }

    #[test]
    fn reference_source_matches_independent_fixture() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("return x * x", &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[7, 2, 5, 2],);

        assert_eq!(sequence.original_count(), 4);
        assert_eq!(sequence.padding_count(), 1020);
        assert_eq!(sequence.valid_window_count(), 2);
    }

    #[test]
    fn identifier_renaming_preserves_neural_sequence() {
        let vocabulary = reference_vocabulary();

        let first = encode_sequence("return x * x", &vocabulary).unwrap();

        let second = encode_sequence("return n * n", &vocabulary).unwrap();

        assert_eq!(first, second);
    }

    #[test]
    fn different_literal_values_preserve_normalization() {
        let vocabulary = reference_vocabulary();

        let first = encode_sequence("x = 100", &vocabulary).unwrap();

        let second = encode_sequence("y = 200", &vocabulary).unwrap();

        assert_eq!(first, second);
    }

    #[test]
    fn token_order_is_not_sorted_by_frequency() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("return x * 123", &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[7, 2, 5, 3],);
    }

    // ------------------------------------------------------------
    // Unknown token semantics
    // ------------------------------------------------------------

    #[test]
    fn unseen_operator_maps_to_unknown() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x + y", &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[2, 1, 2],);
    }

    #[test]
    fn unknown_tokens_remain_real_tokens() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x + y", &vocabulary).unwrap();

        assert_eq!(sequence.retained_count(), 3);
        assert_eq!(sequence.unknown_count(), 1);

        assert_eq!(sequence.get_real(1), Some(1));
    }

    #[test]
    fn unknown_tokens_do_not_invalidate_windows() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x + y", &vocabulary).unwrap();

        assert_eq!(sequence.valid_window_count(), 1);

        assert_eq!(sequence.window(0), Some(&[2, 1, 2]),);
    }

    #[test]
    fn empty_vocabulary_maps_all_real_tokens_to_unknown() {
        let vocabulary = Vocabulary::empty();

        let sequence = encode_sequence("return x * x", &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[1, 1, 1, 1],);

        assert_eq!(sequence.unknown_count(), 4);
        assert_eq!(sequence.known_count(), 0);
    }

    #[test]
    fn known_and_unknown_counts_partition_retained_tokens() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let sequence = EncodedSequence::from_normalized_tokens(
                &reference_tokens(count),
                &vocabulary,
            )
            .unwrap();

            assert_eq!(
                sequence.known_count() + sequence.unknown_count(),
                sequence.retained_count(),
            );
        }
    }

    #[test]
    fn all_known_sequence_reports_full_coverage() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 10, &vocabulary);

        assert_eq!(sequence.vocabulary_coverage(), Some(1.0),);

        assert_eq!(sequence.unknown_fraction(), Some(0.0),);
    }

    #[test]
    fn all_unknown_sequence_reports_zero_coverage() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"unseen", 10, &vocabulary);

        assert_eq!(sequence.vocabulary_coverage(), Some(0.0),);

        assert_eq!(sequence.unknown_fraction(), Some(1.0),);
    }

    #[test]
    fn mixed_sequence_coverage_is_token_weighted() {
        let vocabulary = reference_vocabulary();

        let tokens: [&[u8]; 4] = [b"IDENT", b"unseen", b"NUMBER", b"unseen"];

        let sequence = encode_normalized_tokens(&tokens, &vocabulary).unwrap();

        assert_eq!(sequence.known_count(), 2);
        assert_eq!(sequence.unknown_count(), 2);

        assert_eq!(sequence.vocabulary_coverage(), Some(0.5),);
    }

    #[test]
    fn discarded_unknown_tokens_are_not_counted() {
        let vocabulary = reference_vocabulary();

        let mut tokens = repeated_tokens(b"IDENT", 1025);

        tokens[512] = b"unseen";

        let sequence = encode_normalized_tokens(&tokens, &vocabulary).unwrap();

        assert_eq!(sequence.unknown_count(), 0);
        assert_eq!(sequence.discarded_count(), 1);
    }

    #[test]
    fn retained_suffix_unknown_tokens_are_counted() {
        let vocabulary = reference_vocabulary();

        let mut tokens = repeated_tokens(b"IDENT", 1025);

        tokens[1024] = b"unseen";

        let sequence = encode_normalized_tokens(&tokens, &vocabulary).unwrap();

        assert_eq!(sequence.unknown_count(), 1);

        assert_eq!(sequence.get(1023), Some(UNK_TOKEN_ID),);
    }

    #[test]
    fn empty_sequence_is_not_all_unknown() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        assert!(!sequence.all_retained_tokens_unknown());
        assert!(sequence.all_retained_tokens_known());
    }

    #[test]
    fn unknown_indices_preserve_encoded_positions() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x + y + z", &vocabulary).unwrap();

        assert!(sequence.unknown_indices().eq([1, 3]));

        assert!(sequence.known_indices().eq([0, 2, 4]));
    }

    // ------------------------------------------------------------
    // Normalized token input validation
    // ------------------------------------------------------------

    #[test]
    fn normalized_token_encoding_preserves_exact_bytes() {
        let vocabulary = reference_vocabulary();

        let tokens: [&[u8]; 3] = [b"IDENT", b"ident", b"IDENT "];

        let sequence = encode_normalized_tokens(&tokens, &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[2, 1, 1],);
    }

    #[test]
    fn empty_normalized_tokens_are_rejected() {
        let vocabulary = reference_vocabulary();

        let tokens: [&[u8]; 2] = [b"IDENT", b""];

        assert!(encode_normalized_tokens(&tokens, &vocabulary,).is_err());
    }

    #[test]
    fn empty_discarded_tokens_are_also_rejected() {
        let vocabulary = reference_vocabulary();

        let mut tokens = repeated_tokens(b"IDENT", 1025);

        tokens[512] = b"";

        assert!(encode_normalized_tokens(&tokens, &vocabulary,).is_err());
    }

    #[test]
    fn arbitrary_precomputed_token_bytes_are_supported() {
        let token = [0xFF, 0x80, 0x00];

        let vocabulary =
            Vocabulary::from_frequencies([observation(&token, 10)]).unwrap();

        let tokens = [token.as_slice()];

        let sequence = encode_normalized_tokens(&tokens, &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[2]);
    }

    #[test]
    fn special_token_spelling_does_not_create_padding() {
        let vocabulary =
            Vocabulary::from_frequencies([observation(b"PAD", 10)]).unwrap();

        let tokens = [b"PAD".as_slice()];

        let sequence = encode_normalized_tokens(&tokens, &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[2]);
    }

    // ------------------------------------------------------------
    // Canonical padding
    // ------------------------------------------------------------

    #[test]
    fn one_real_token_is_followed_by_padding() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 1, &vocabulary);

        assert_eq!(sequence.get(0), Some(2));

        assert_eq!(sequence.padding_ids(), &[0; 1023],);
    }

    #[test]
    fn short_sequence_padding_is_right_sided() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 512, &vocabulary);

        assert_eq!(sequence.retained_ids(), &[2; 512],);

        assert_eq!(sequence.padding_ids(), &[0; 512],);
    }

    #[test]
    fn sequence_with_1023_tokens_has_one_padding_id() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 1023, &vocabulary);

        assert_eq!(sequence.padding_count(), 1);

        assert_eq!(sequence.get(1023), Some(0));
    }

    #[test]
    fn exactly_full_sequence_contains_no_padding() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 1024, &vocabulary);

        assert!(sequence.is_full());
        assert!(!sequence.has_padding());
        assert!(!sequence.is_truncated());

        assert_eq!(sequence.as_array(), &[2; 1024],);
    }

    #[test]
    fn every_padding_position_has_canonical_identifier() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let sequence = encode_repeated(b"IDENT", count, &vocabulary);

            assert!(
                sequence.padding_ids().iter().all(|&id| id == PAD_TOKEN_ID)
            );
        }
    }

    #[test]
    fn every_retained_position_is_nonpadding() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let sequence = EncodedSequence::from_normalized_tokens(
                &reference_tokens(count),
                &vocabulary,
            )
            .unwrap();

            assert!(
                sequence.retained_ids().iter().all(|&id| id != PAD_TOKEN_ID)
            );
        }
    }

    // ------------------------------------------------------------
    // Prefix-suffix truncation
    // ------------------------------------------------------------

    #[test]
    fn first_oversized_sequence_discards_one_token() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 1025, &vocabulary);

        assert!(sequence.is_truncated());

        assert_eq!(sequence.original_count(), 1025);
        assert_eq!(sequence.retained_count(), 1024);
        assert_eq!(sequence.discarded_count(), 1);
        assert_eq!(sequence.padding_count(), 0);
    }

    #[test]
    fn truncation_preserves_first_and_last_512_tokens() {
        let vocabulary = reference_vocabulary();

        let mut tokens = Vec::new();

        tokens.extend(repeated_tokens(b"IDENT", 512));

        tokens.extend(repeated_tokens(b"STRING", 100));

        tokens.extend(repeated_tokens(b"NUMBER", 512));

        let sequence = encode_normalized_tokens(&tokens, &vocabulary).unwrap();

        assert_eq!(sequence.first_segment_ids(), &[2; 512],);

        assert_eq!(sequence.second_segment_ids(), Some([3; 512].as_slice()),);

        assert!(!sequence.retained_ids().contains(&4));
    }

    #[test]
    fn discarded_middle_does_not_affect_encoded_identifiers() {
        let vocabulary = reference_vocabulary();

        let first = repeated_tokens(b"IDENT", 2000);

        let mut second = first.clone();

        second[512..1488].fill(b"NUMBER");

        let first = encode_normalized_tokens(&first, &vocabulary).unwrap();

        let second = encode_normalized_tokens(&second, &vocabulary).unwrap();

        assert_eq!(first, second);
    }

    #[test]
    fn truncated_original_indices_preserve_source_provenance() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 2000, &vocabulary);

        assert_eq!(sequence.original_index(511), Some(511),);

        assert_eq!(sequence.original_index(512), Some(1488),);

        assert_eq!(sequence.original_index(1023), Some(1999),);
    }

    #[test]
    fn discarded_original_indices_return_none() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 2000, &vocabulary);

        for index in 512..1488 {
            assert_eq!(sequence.get_original(index), None,);
        }
    }

    #[test]
    fn retained_suffix_can_be_accessed_by_original_index() {
        let vocabulary = reference_vocabulary();

        let mut tokens = repeated_tokens(b"IDENT", 2000);

        tokens[1999] = b"NUMBER";

        let sequence = encode_normalized_tokens(&tokens, &vocabulary).unwrap();

        assert_eq!(sequence.get_original(1999), Some(3),);
    }

    #[test]
    fn truncated_sequence_retention_fraction_is_correct() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 2048, &vocabulary);

        assert_eq!(sequence.retention_fraction(), Some(0.5),);
    }

    #[test]
    fn untruncated_sequence_retains_all_original_tokens() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 100, &vocabulary);

        assert_eq!(sequence.retention_fraction(), Some(1.0),);
    }

    #[test]
    fn every_boundary_matches_independent_reference() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let tokens = reference_tokens(count);

            let actual =
                encode_normalized_tokens(&tokens, &vocabulary).unwrap();

            let expected = reference_sequence(&tokens, &vocabulary);

            assert_eq!(actual.as_array(), &expected, "original count {count}",);
        }
    }

    #[test]
    fn encoding_matches_independent_reference_exhaustively() {
        let vocabulary = reference_vocabulary();

        for count in 0..=2048 {
            let tokens = reference_tokens(count);

            let actual =
                encode_normalized_tokens(&tokens, &vocabulary).unwrap();

            let expected = reference_sequence(&tokens, &vocabulary);

            assert_eq!(actual.as_array(), &expected, "original count {count}",);
        }
    }

    // ------------------------------------------------------------
    // Sequence numerical validation
    // ------------------------------------------------------------

    #[test]
    fn valid_numerical_array_is_preserved() {
        let vocabulary = reference_vocabulary();

        let mut ids = [0; 1024];

        ids[..3].copy_from_slice(&[2, 5, 2]);

        let sequence = EncodedSequence::try_new(ids, 3, &vocabulary).unwrap();

        assert_eq!(sequence.as_array(), &ids);
    }

    #[test]
    fn retained_padding_is_rejected() {
        let vocabulary = reference_vocabulary();

        let result = EncodedSequence::try_new([0; 1024], 1, &vocabulary);

        assert!(matches!(
            result,
            Err(RepresentationError::UnexpectedPadding { position: 0 }),
        ));
    }

    #[test]
    fn nonpadding_in_padding_region_is_rejected() {
        let vocabulary = reference_vocabulary();

        let mut ids = [0; 1024];

        ids[10] = 2;

        let result = EncodedSequence::try_new(ids, 0, &vocabulary);

        assert!(matches!(
            result,
            Err(RepresentationError::MissingPadding {
                position: 10,
                id: 2,
            }),
        ));
    }

    #[test]
    fn unknown_id_is_not_valid_artificial_padding() {
        let vocabulary = reference_vocabulary();

        let mut ids = [0; 1024];

        ids[0] = 1;

        let result = EncodedSequence::try_new(ids, 0, &vocabulary);

        assert!(matches!(
            result,
            Err(RepresentationError::MissingPadding { position: 0, id: 1 }),
        ));
    }

    #[test]
    fn unassigned_learned_identifier_is_rejected() {
        let vocabulary = reference_vocabulary();

        let mut ids = [0; 1024];

        ids[0] = 8;

        let result = EncodedSequence::try_new(ids, 1, &vocabulary);

        assert!(matches!(
            result,
            Err(RepresentationError::UnassignedVocabularyId { id: 8 }),
        ));
    }

    #[test]
    fn out_of_domain_identifier_is_rejected() {
        let vocabulary = reference_vocabulary();

        let mut ids = [0; 1024];

        ids[0] = 128;

        let result = EncodedSequence::try_new(ids, 1, &vocabulary);

        assert!(matches!(
            result,
            Err(RepresentationError::InvalidTokenId {
                position: 0,
                id: 128,
            }),
        ));
    }

    #[test]
    fn all_possible_retained_ids_are_validated() {
        let vocabulary = reference_vocabulary();

        for id in u8::MIN..=u8::MAX {
            let mut ids = [0; 1024];

            ids[0] = id;

            let result = EncodedSequence::try_new(ids, 1, &vocabulary);

            assert_eq!(
                result.is_ok(),
                (1..=7).contains(&id),
                "identifier {id}",
            );
        }
    }

    #[test]
    fn all_possible_padding_ids_are_validated() {
        let vocabulary = reference_vocabulary();

        for id in u8::MIN..=u8::MAX {
            let mut ids = [0; 1024];

            ids[0] = id;

            let result = EncodedSequence::try_new(ids, 0, &vocabulary);

            assert_eq!(result.is_ok(), id == 0,);
        }
    }

    #[test]
    fn full_vocabulary_accepts_every_real_identifier() {
        let vocabulary = Vocabulary::from_frequencies(
            (0..126_u8).map(|value| observation(&[value], 1)),
        )
        .unwrap();

        for id in 1..=127 {
            let mut ids = [0; 1024];

            ids[0] = id;

            assert!(EncodedSequence::try_new(ids, 1, &vocabulary,).is_ok());
        }
    }

    #[test]
    fn empty_vocabulary_rejects_learned_identifiers() {
        let vocabulary = Vocabulary::empty();

        for id in 2..=127 {
            let mut ids = [0; 1024];

            ids[0] = id;

            assert!(EncodedSequence::try_new(ids, 1, &vocabulary,).is_err());
        }
    }

    #[test]
    fn truncated_sequence_cannot_contain_padding() {
        let vocabulary = reference_vocabulary();

        let mut ids = [2; 1024];

        ids[512] = 0;

        assert!(EncodedSequence::try_new(ids, 2000, &vocabulary,).is_err());
    }

    #[test]
    fn every_retained_padding_mutation_is_rejected() {
        let vocabulary = reference_vocabulary();

        let mut ids = [2; 1024];

        for position in 0..1024 {
            ids[position] = 0;

            assert!(EncodedSequence::try_new(ids, 1024, &vocabulary,).is_err());

            ids[position] = 2;
        }
    }

    #[test]
    fn every_artificial_padding_mutation_is_rejected() {
        let vocabulary = reference_vocabulary();

        let mut ids = [0; 1024];

        for position in 0..1024 {
            ids[position] = 1;

            assert!(EncodedSequence::try_new(ids, 0, &vocabulary,).is_err());

            ids[position] = 0;
        }
    }

    #[test]
    fn numerical_validation_reports_first_invalid_position() {
        let vocabulary = reference_vocabulary();

        let mut ids = [2; 1024];

        ids[10] = 0;
        ids[20] = 255;

        let result = EncodedSequence::try_new(ids, 1024, &vocabulary);

        assert!(matches!(
            result,
            Err(RepresentationError::UnexpectedPadding { position: 10 }),
        ));
    }

    #[test]
    fn invalid_identifier_precedes_padding_classification() {
        let vocabulary = reference_vocabulary();

        let mut ids = [0; 1024];

        ids[0] = 255;

        let result = EncodedSequence::try_new(ids, 0, &vocabulary);

        assert!(matches!(
            result,
            Err(RepresentationError::InvalidTokenId {
                position: 0,
                id: 255,
            }),
        ));
    }

    #[test]
    fn maximum_original_count_is_supported_for_external_ids() {
        let vocabulary = reference_vocabulary();

        let sequence =
            EncodedSequence::try_new([2; 1024], usize::MAX, &vocabulary)
                .unwrap();

        assert_eq!(sequence.original_count(), usize::MAX,);

        assert_eq!(sequence.discarded_count(), usize::MAX - 1024,);

        assert_eq!(sequence.original_index(1023), Some(usize::MAX - 1),);
    }

    // ------------------------------------------------------------
    // Numerical slice reconstruction
    // ------------------------------------------------------------

    #[test]
    fn empty_numerical_slice_is_rejected() {
        let vocabulary = reference_vocabulary();

        assert!(EncodedSequence::try_from_slice(&[], 0, &vocabulary,).is_err());
    }

    #[test]
    fn short_numerical_slice_is_rejected() {
        let vocabulary = reference_vocabulary();

        assert!(
            EncodedSequence::try_from_slice(&[0; 1023], 0, &vocabulary,)
                .is_err()
        );
    }

    #[test]
    fn oversized_numerical_slice_is_rejected() {
        let vocabulary = reference_vocabulary();

        assert!(
            EncodedSequence::try_from_slice(&[0; 1025], 0, &vocabulary,)
                .is_err()
        );
    }

    #[test]
    fn sequence_dimensions_are_exhaustively_checked() {
        let vocabulary = reference_vocabulary();

        for length in 0..=2048 {
            let ids = vec![0; length];

            let result = EncodedSequence::try_from_slice(&ids, 0, &vocabulary);

            assert_eq!(result.is_ok(), length == 1024,);
        }
    }

    #[test]
    fn numerical_slice_reconstruction_is_lossless() {
        let vocabulary = reference_vocabulary();

        let original = encode_sequence("return x + y", &vocabulary).unwrap();

        let recovered = EncodedSequence::try_from_slice(
            original.as_slice(),
            original.original_count(),
            &vocabulary,
        )
        .unwrap();

        assert_eq!(original, recovered);
    }

    #[test]
    fn truncated_numerical_reconstruction_is_lossless() {
        let vocabulary = reference_vocabulary();

        let original = EncodedSequence::from_normalized_tokens(
            &reference_tokens(2048),
            &vocabulary,
        )
        .unwrap();

        let recovered = EncodedSequence::try_from_slice(
            original.as_slice(),
            original.original_count(),
            &vocabulary,
        )
        .unwrap();

        assert_eq!(original, recovered);
    }

    #[test]
    fn sequence_outlives_borrowed_numerical_slice() {
        let vocabulary = reference_vocabulary();

        let sequence = {
            let ids = vec![2; 1024];

            EncodedSequence::try_from_slice(&ids, 1024, &vocabulary).unwrap()
        };

        assert_eq!(sequence.get(1023), Some(2));
    }

    // ------------------------------------------------------------
    // Artifact metadata validation
    // ------------------------------------------------------------

    #[test]
    fn correct_artifact_metadata_is_accepted() {
        let vocabulary = reference_vocabulary();

        let original = encode_sequence("x + y", &vocabulary).unwrap();

        let recovered = EncodedSequence::try_from_artifact(
            original.as_slice(),
            original.original_count(),
            original.unknown_count(),
            vocabulary.digest(),
            &vocabulary,
        )
        .unwrap();

        assert_eq!(recovered, original);
    }

    #[test]
    fn incorrect_artifact_unknown_count_is_rejected() {
        let vocabulary = reference_vocabulary();

        let original = encode_sequence("x + y", &vocabulary).unwrap();

        let result = EncodedSequence::try_from_artifact(
            original.as_slice(),
            original.original_count(),
            0,
            vocabulary.digest(),
            &vocabulary,
        );

        assert!(matches!(
            result,
            Err(RepresentationError::InvalidSequenceMetadata {
                field: SequenceField::UnknownTokenCount,
                ..
            }),
        ));
    }

    #[test]
    fn incorrect_artifact_vocabulary_digest_is_rejected() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        let mut digest = *vocabulary.digest();

        digest[0] ^= 1;

        let result = EncodedSequence::try_from_artifact(
            sequence.as_slice(),
            0,
            0,
            &digest,
            &vocabulary,
        );

        assert!(matches!(
            result,
            Err(RepresentationError::IntegrityMismatch {
                artifact: ArtifactKind::Vocabulary,
            }),
        ));
    }

    #[test]
    fn external_unknown_metadata_is_exhaustively_checked() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"unseen", 512, &vocabulary);

        for declared in 0..=1024 {
            let result = EncodedSequence::try_from_artifact(
                sequence.as_slice(),
                512,
                declared,
                vocabulary.digest(),
                &vocabulary,
            );

            assert_eq!(result.is_ok(), declared == 512,);
        }
    }

    #[test]
    fn reconstruction_cannot_invent_padding_metadata() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 100, &vocabulary);

        assert!(
            EncodedSequence::try_from_slice(
                sequence.as_slice(),
                101,
                &vocabulary,
            )
            .is_err()
        );
    }

    #[test]
    fn reconstruction_cannot_hide_retained_tokens_as_padding() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 100, &vocabulary);

        assert!(
            EncodedSequence::try_from_slice(
                sequence.as_slice(),
                99,
                &vocabulary,
            )
            .is_err()
        );
    }

    // ------------------------------------------------------------
    // Vocabulary identity
    // ------------------------------------------------------------

    #[test]
    fn sequence_matches_its_original_vocabulary() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x", &vocabulary).unwrap();

        assert!(sequence.matches_vocabulary(&vocabulary));
    }

    #[test]
    fn independently_equal_vocabularies_are_compatible() {
        let first = reference_vocabulary();

        let second = reference_vocabulary();

        let sequence = encode_sequence("x", &first).unwrap();

        assert!(sequence.matches_vocabulary(&second));
    }

    #[test]
    fn different_vocabulary_identity_is_rejected() {
        let first = reference_vocabulary();

        let second = Vocabulary::empty();

        let sequence = encode_sequence("x", &first).unwrap();

        assert!(!sequence.matches_vocabulary(&second));

        assert!(sequence.validate_against(&second).is_err());
    }

    #[test]
    fn vocabulary_digest_hex_matches_original_artifact() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        assert_eq!(sequence.vocabulary_digest_hex(), vocabulary.digest_hex(),);
    }

    #[test]
    fn every_single_bit_vocabulary_mutation_is_rejected() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        for index in 0..32 {
            for bit in 0..8 {
                let mut digest = *vocabulary.digest();

                digest[index] ^= 1_u8 << bit;

                assert!(sequence.verify_vocabulary_digest(&digest).is_err());
            }
        }
    }

    #[test]
    fn sequence_does_not_borrow_vocabulary_storage() {
        let sequence = {
            let vocabulary = reference_vocabulary();

            encode_sequence("x", &vocabulary).unwrap()
        };

        assert_eq!(sequence.retained_ids(), &[2]);
    }

    #[test]
    fn encoded_sequences_can_be_revalidated() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let sequence =
                encode_normalized_tokens(&reference_tokens(count), &vocabulary)
                    .unwrap();

            assert!(sequence.validate_against(&vocabulary).is_ok());
        }
    }

    // ------------------------------------------------------------
    // Numerical access
    // ------------------------------------------------------------

    #[test]
    fn array_access_preserves_canonical_payload() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x", &vocabulary).unwrap();

        assert_eq!(sequence.as_array()[0], 2);

        assert_eq!(sequence.as_slice(), sequence.as_array().as_slice(),);
    }

    #[test]
    fn out_of_bounds_sequence_access_returns_none() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        for index in [1024, 1025, usize::MAX] {
            assert_eq!(sequence.get(index), None);
            assert_eq!(sequence.get_real(index), None);
        }
    }

    #[test]
    fn real_token_access_excludes_artificial_padding() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x", &vocabulary).unwrap();

        assert_eq!(sequence.get(1), Some(0));
        assert_eq!(sequence.get_real(1), None);
    }

    #[test]
    fn segment_access_excludes_padding() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x * y", &vocabulary).unwrap();

        assert_eq!(sequence.first_segment_ids(), &[2, 5, 2],);

        assert_eq!(sequence.second_segment_ids(), None,);
    }

    #[test]
    fn consumed_array_preserves_numerical_payload() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x", &vocabulary).unwrap();

        let expected = *sequence.as_array();

        assert_eq!(sequence.into_array(), expected,);
    }

    #[test]
    fn sequence_as_ref_borrows_numerical_payload() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x", &vocabulary).unwrap();

        assert_eq!(sequence.as_ref(), sequence.as_slice(),);
    }

    // ------------------------------------------------------------
    // Sequence iteration
    // ------------------------------------------------------------

    #[test]
    fn complete_iterator_preserves_fixed_dimension() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x", &vocabulary).unwrap();

        assert_eq!(sequence.iter().len(), 1024);
    }

    #[test]
    fn retained_iterator_excludes_padding() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x * y", &vocabulary).unwrap();

        assert!(sequence.retained_iter().copied().eq([2, 5, 2]));
    }

    #[test]
    fn borrowed_iteration_preserves_payload() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x", &vocabulary).unwrap();

        assert!((&sequence).into_iter().eq(sequence.iter()));
    }

    #[test]
    fn owned_iteration_preserves_payload() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("x", &vocabulary).unwrap();

        let expected = *sequence.as_array();

        assert!(sequence.into_iter().eq(expected));
    }

    #[test]
    fn retained_iterator_supports_reverse_traversal() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("return x * 1", &vocabulary).unwrap();

        assert!(sequence.retained_iter().rev().copied().eq([3, 5, 2, 7]));
    }

    #[test]
    fn original_entries_preserve_identifier_associations() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 2000, &vocabulary);

        let mut entries = sequence.original_entries();

        assert_eq!(entries.len(), 1024);

        assert_eq!(entries.next(), Some((0, 2)));

        assert_eq!(entries.next_back(), Some((1999, 2)),);
    }

    // ------------------------------------------------------------
    // Convolution window access
    // ------------------------------------------------------------

    #[test]
    fn valid_window_preserves_original_token_order() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("return x * x", &vocabulary).unwrap();

        assert_eq!(sequence.window(0), Some(&[7, 2, 5]),);

        assert_eq!(sequence.window(1), Some(&[2, 5, 2]),);
    }

    #[test]
    fn padding_windows_return_none() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("return x * x", &vocabulary).unwrap();

        assert_eq!(sequence.window(2), None);

        assert_eq!(sequence.window_status(2), WindowStatus::ContainsPadding,);
    }

    #[test]
    fn out_of_range_windows_return_none() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 1024, &vocabulary);

        for start in [1022, 1023, 1024, usize::MAX] {
            assert_eq!(sequence.window(start), None);
        }
    }

    #[test]
    fn shorter_than_kernel_sequences_have_no_windows() {
        let vocabulary = reference_vocabulary();

        for count in 0..3 {
            let sequence = encode_repeated(b"IDENT", count, &vocabulary);

            assert_eq!(sequence.valid_windows().next(), None,);
        }
    }

    #[test]
    fn exactly_three_tokens_produce_one_window() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 3, &vocabulary);

        assert_eq!(sequence.valid_windows().count(), 1,);
    }

    #[test]
    fn full_sequence_exposes_all_convolution_windows() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 1024, &vocabulary);

        assert_eq!(sequence.valid_windows().count(), 1022,);
    }

    #[test]
    fn truncated_sequence_excludes_both_seam_windows() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 1025, &vocabulary);

        assert_eq!(sequence.window(510), None);
        assert_eq!(sequence.window(511), None);

        assert_eq!(sequence.valid_windows().count(), 1020,);
    }

    #[test]
    fn windows_neighboring_artificial_seam_remain_valid() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 1025, &vocabulary);

        assert!(sequence.window(509).is_some());
        assert!(sequence.window(512).is_some());
    }

    #[test]
    fn untruncated_seam_positions_remain_valid() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 1024, &vocabulary);

        assert!(sequence.window(510).is_some());
        assert!(sequence.window(511).is_some());
    }

    #[test]
    fn valid_windows_never_contain_padding_identifiers() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let sequence =
                encode_normalized_tokens(&reference_tokens(count), &vocabulary)
                    .unwrap();

            for (_, window) in sequence.valid_windows() {
                assert!(!window.contains(&PAD_TOKEN_ID));
            }
        }
    }

    #[test]
    fn valid_window_iterator_matches_positional_reference() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let sequence =
                encode_normalized_tokens(&reference_tokens(count), &vocabulary)
                    .unwrap();

            let expected = sequence.layout().valid_window_indices();

            assert!(
                sequence
                    .valid_windows()
                    .map(|(index, _)| index)
                    .eq(expected)
            );
        }
    }

    #[test]
    fn valid_window_iterator_supports_reverse_traversal() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 2000, &vocabulary);

        let expected = (512..1022).rev().chain((0..510).rev());

        assert!(
            sequence
                .valid_windows()
                .rev()
                .map(|(index, _)| index)
                .eq(expected)
        );
    }

    #[test]
    fn valid_windows_borrow_original_numerical_storage() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("return x * x", &vocabulary).unwrap();

        let window = sequence.window(1).unwrap();

        assert!(core::ptr::eq(
            window.as_ptr(),
            sequence.as_slice()[1..].as_ptr(),
        ));
    }

    #[test]
    fn valid_window_original_range_is_preserved() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 2000, &vocabulary);

        assert_eq!(sequence.original_window_range(512), Some(1488..1491),);
    }

    // ------------------------------------------------------------
    // Mask consistency
    // ------------------------------------------------------------

    #[test]
    fn numerical_padding_matches_token_mask() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let sequence =
                encode_normalized_tokens(&reference_tokens(count), &vocabulary)
                    .unwrap();

            for (&id, valid) in sequence.iter().zip(sequence.token_mask()) {
                assert_eq!(id != PAD_TOKEN_ID, valid,);
            }
        }
    }

    #[test]
    fn materialized_window_masks_match_window_access() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let sequence = encode_repeated(b"IDENT", count, &vocabulary);

            for (start, valid) in sequence.window_mask().into_iter().enumerate()
            {
                assert_eq!(sequence.window(start).is_some(), valid,);
            }
        }
    }

    #[test]
    fn binary_token_masks_match_boolean_masks() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let sequence = encode_repeated(b"IDENT", count, &vocabulary);

            assert_eq!(
                sequence.binary_token_mask(),
                sequence.token_mask().map(u8::from),
            );
        }
    }

    #[test]
    fn binary_window_masks_match_boolean_masks() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let sequence = encode_repeated(b"IDENT", count, &vocabulary);

            assert_eq!(
                sequence.binary_window_mask(),
                sequence.window_mask().map(u8::from),
            );
        }
    }

    #[test]
    fn segment_mask_preserves_truncation_boundary() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 1025, &vocabulary);

        let segments = sequence.segment_mask();

        assert_eq!(&segments[..512], &[1; 512]);

        assert_eq!(&segments[512..], &[2; 512]);
    }

    #[test]
    fn unknown_tokens_have_valid_segment_identifiers() {
        let vocabulary = Vocabulary::empty();

        let sequence = encode_sequence("x + y", &vocabulary).unwrap();

        assert_eq!(&sequence.segment_mask()[..3], &[1, 1, 1],);
    }

    // ------------------------------------------------------------
    // Source validation and route isolation
    // ------------------------------------------------------------

    #[test]
    fn invalid_utf8_source_is_rejected() {
        let vocabulary = reference_vocabulary();

        assert!(encode_sequence_bytes(&[0xFF], &vocabulary,).is_err());
    }

    #[test]
    fn oversized_source_is_rejected() {
        let vocabulary = reference_vocabulary();

        let source = "x".repeat(65_537);

        assert!(encode_sequence(&source, &vocabulary,).is_err());
    }

    #[test]
    fn maximum_source_size_is_accepted() {
        let vocabulary = reference_vocabulary();

        let source = "x".repeat(65_536);

        let sequence = encode_sequence(&source, &vocabulary).unwrap();

        assert_eq!(sequence.original_count(), 1);

        assert_eq!(sequence.retained_ids(), &[2]);
    }

    #[test]
    fn maximum_source_token_count_is_supported() {
        let vocabulary = reference_vocabulary();

        let source = "*".repeat(65_536);

        let representation = tokenize(&source).unwrap();

        let sequence = encode_sequence(&source, &vocabulary).unwrap();

        assert_eq!(sequence.original_count(), representation.token_count(),);

        assert!(sequence.is_truncated());

        assert_eq!(sequence.retained_count(), 1024);
    }

    #[test]
    fn sequence_route_does_not_require_ast_validation() {
        let vocabulary = reference_vocabulary();

        let source = "x = (";

        let result = encode_sequence(source, &vocabulary);

        assert!(result.is_ok());
    }

    #[test]
    fn source_byte_route_matches_text_route() {
        let vocabulary = reference_vocabulary();

        for source in
            ["", "x = 1", "return x * x", "é = 123", "# comment\nx = 2"]
        {
            let text = encode_sequence(source, &vocabulary).unwrap();

            let bytes =
                encode_sequence_bytes(source.as_bytes(), &vocabulary).unwrap();

            assert_eq!(text, bytes);
        }
    }

    #[test]
    fn unicode_identifier_normalization_is_preserved() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_sequence("café = 1", &vocabulary).unwrap();

        assert_eq!(sequence.retained_ids(), &[2, 6, 3],);
    }

    #[test]
    fn pretokenized_route_matches_direct_source_route() {
        let vocabulary = reference_vocabulary();

        let source = "return x * x";

        let representation = tokenize(source).unwrap();

        let direct = encode_sequence(source, &vocabulary).unwrap();

        let reused =
            encode_sequence_from_representation(&representation, &vocabulary);

        assert_eq!(direct, reused);
    }

    #[test]
    fn normalized_token_route_matches_direct_source_route() {
        let vocabulary = reference_vocabulary();

        let source = "return x * x";

        let representation = tokenize(source).unwrap();

        let tokens: Vec<&[u8]> = representation.normalized_tokens().collect();

        let direct = encode_sequence(source, &vocabulary).unwrap();

        let reused = encode_normalized_tokens(&tokens, &vocabulary).unwrap();

        assert_eq!(direct, reused);
    }

    #[test]
    fn source_encoding_matches_independent_token_projection() {
        let vocabulary = reference_vocabulary();

        for source in [
            "",
            "x",
            "x = 123",
            "return x * x",
            "a + b",
            "def f(x):\n    return x * x\n",
            "x = 'hello'",
            "café = 100",
        ] {
            let representation = tokenize(source).unwrap();

            let tokens: Vec<&[u8]> =
                representation.normalized_tokens().collect();

            let expected = reference_sequence(&tokens, &vocabulary);

            let actual = encode_sequence(source, &vocabulary).unwrap();

            assert_eq!(actual.as_array(), &expected,);
        }
    }

    #[test]
    fn encoded_sequence_outlives_original_source() {
        let vocabulary = reference_vocabulary();

        let sequence = {
            let source = String::from("return x");

            encode_sequence(&source, &vocabulary).unwrap()
        };

        assert_eq!(sequence.retained_ids(), &[7, 2],);
    }

    // ------------------------------------------------------------
    // Pair construction
    // ------------------------------------------------------------

    #[test]
    fn pair_preserves_independent_fragment_order() {
        let vocabulary = reference_vocabulary();

        let pair = represent_sequence_pair("x", "123", &vocabulary).unwrap();

        assert_eq!(pair.first().retained_ids(), &[2],);

        assert_eq!(pair.second().retained_ids(), &[3],);
    }

    #[test]
    fn pair_kind_is_sequence_pair() {
        let vocabulary = reference_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        assert_eq!(pair.kind(), RepresentationKind::SequencePair,);
    }

    #[test]
    fn pair_contains_exactly_two_sequences() {
        let vocabulary = reference_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        assert_eq!(pair.len(), 2);
    }

    #[test]
    fn pair_payload_size_is_2048_bytes() {
        let vocabulary = reference_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        assert_eq!(pair.payload_bytes(), 2048);
    }

    #[test]
    fn pair_construction_from_components_is_lossless() {
        let vocabulary = reference_vocabulary();

        let first = encode_sequence("x", &vocabulary).unwrap();

        let second = encode_sequence("123", &vocabulary).unwrap();

        let pair = EncodedPair::try_new(first.clone(), second.clone()).unwrap();

        assert_eq!(pair.first(), &first);

        assert_eq!(pair.second(), &second);
    }

    #[test]
    fn pair_rejects_different_vocabulary_identities() {
        let first_vocabulary = reference_vocabulary();

        let second_vocabulary = Vocabulary::empty();

        let first = EncodedSequence::empty(&first_vocabulary);

        let second = EncodedSequence::empty(&second_vocabulary);

        assert!(EncodedPair::try_new(first, second,).is_err());
    }

    #[test]
    fn pair_accepts_independently_equal_vocabularies() {
        let first_vocabulary = reference_vocabulary();

        let second_vocabulary = reference_vocabulary();

        let first = encode_sequence("x", &first_vocabulary).unwrap();

        let second = encode_sequence("123", &second_vocabulary).unwrap();

        assert!(EncodedPair::try_new(first, second,).is_ok());
    }

    #[test]
    fn different_frequency_metadata_changes_pair_compatibility() {
        let first_vocabulary =
            Vocabulary::from_frequencies([observation(b"IDENT", 10)]).unwrap();

        let second_vocabulary =
            Vocabulary::from_frequencies([observation(b"IDENT", 11)]).unwrap();

        let first = encode_sequence("x", &first_vocabulary).unwrap();

        let second = encode_sequence("x", &second_vocabulary).unwrap();

        assert_eq!(first.as_array(), second.as_array(),);

        assert!(EncodedPair::try_new(first, second,).is_err());
    }

    #[test]
    fn pair_array_reconstruction_is_lossless() {
        let vocabulary = reference_vocabulary();

        let original =
            represent_sequence_pair("x", "return y", &vocabulary).unwrap();

        let recovered = EncodedPair::try_from_arrays(
            *original.first().as_array(),
            original.first().original_count(),
            *original.second().as_array(),
            original.second().original_count(),
            &vocabulary,
        )
        .unwrap();

        assert_eq!(original, recovered);
    }

    #[test]
    fn invalid_first_numerical_sequence_rejects_pair() {
        let vocabulary = reference_vocabulary();

        assert!(
            EncodedPair::try_from_arrays(
                [0; 1024],
                1,
                [0; 1024],
                0,
                &vocabulary,
            )
            .is_err()
        );
    }

    #[test]
    fn invalid_second_numerical_sequence_rejects_pair() {
        let vocabulary = reference_vocabulary();

        assert!(
            EncodedPair::try_from_arrays(
                [0; 1024],
                0,
                [0; 1024],
                1,
                &vocabulary,
            )
            .is_err()
        );
    }

    // ------------------------------------------------------------
    // Pair source extraction
    // ------------------------------------------------------------

    #[test]
    fn pair_byte_route_matches_text_route() {
        let vocabulary = reference_vocabulary();

        let direct = represent_sequence_pair("x", "123", &vocabulary).unwrap();

        let bytes =
            represent_sequence_pair_bytes(b"x", b"123", &vocabulary).unwrap();

        assert_eq!(direct, bytes);
    }

    #[test]
    fn invalid_first_utf8_source_rejects_pair() {
        let vocabulary = reference_vocabulary();

        assert!(
            represent_sequence_pair_bytes(&[0xFF], b"x", &vocabulary,).is_err()
        );
    }

    #[test]
    fn invalid_second_utf8_source_rejects_pair() {
        let vocabulary = reference_vocabulary();

        assert!(
            represent_sequence_pair_bytes(b"x", &[0xFF], &vocabulary,).is_err()
        );
    }

    #[test]
    fn pair_pretokenized_route_matches_direct_source_route() {
        let vocabulary = reference_vocabulary();

        let first = tokenize("x").unwrap();

        let second = tokenize("123").unwrap();

        let direct = represent_sequence_pair("x", "123", &vocabulary).unwrap();

        let reused = represent_sequence_pair_from_representations(
            &first,
            &second,
            &vocabulary,
        );

        assert_eq!(direct, reused);
    }

    #[test]
    fn pair_normalized_route_matches_direct_source_route() {
        let vocabulary = reference_vocabulary();

        let first = [b"IDENT".as_slice()];

        let second = [b"NUMBER".as_slice()];

        let direct = represent_sequence_pair("x", "123", &vocabulary).unwrap();

        let precomputed =
            EncodedPair::from_normalized_tokens(&first, &second, &vocabulary)
                .unwrap();

        assert_eq!(direct, precomputed);
    }

    #[test]
    fn pair_accepts_lexically_valid_non_ast_source() {
        let vocabulary = reference_vocabulary();

        assert!(
            represent_sequence_pair("x = (", "y = (", &vocabulary,).is_ok()
        );
    }

    // ------------------------------------------------------------
    // Pair access and ownership
    // ------------------------------------------------------------

    #[test]
    fn pair_semantic_access_preserves_fragment_identity() {
        let vocabulary = reference_vocabulary();

        let pair = represent_sequence_pair("x", "123", &vocabulary).unwrap();

        assert_eq!(pair.sequence(PairSide::First), pair.first(),);

        assert_eq!(pair.sequence(PairSide::Second), pair.second(),);
    }

    #[test]
    fn pair_index_access_is_canonical() {
        let vocabulary = reference_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        assert_eq!(pair.get(0), Some(pair.first()));

        assert_eq!(pair.get(1), Some(pair.second()));
    }

    #[test]
    fn invalid_pair_indices_return_none() {
        let vocabulary = reference_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        assert_eq!(pair.get(2), None);

        assert_eq!(pair.get(usize::MAX), None);
    }

    #[test]
    fn pair_sequence_decomposition_preserves_metadata() {
        let vocabulary = reference_vocabulary();

        let pair =
            represent_sequence_pair("return x", "123", &vocabulary).unwrap();

        let expected = pair.clone();

        let (first, second) = pair.into_sequences();

        assert_eq!(&first, expected.first());

        assert_eq!(&second, expected.second());
    }

    #[test]
    fn pair_array_decomposition_preserves_payload() {
        let vocabulary = reference_vocabulary();

        let pair =
            represent_sequence_pair("return x", "123", &vocabulary).unwrap();

        let expected = [*pair.first().as_array(), *pair.second().as_array()];

        assert_eq!(pair.into_arrays(), expected);
    }

    #[test]
    fn pair_iteration_preserves_fragment_order() {
        let vocabulary = reference_vocabulary();

        let pair = represent_sequence_pair("x", "123", &vocabulary).unwrap();

        let mut iterator = pair.iter();

        assert_eq!(iterator.len(), 2);

        assert_eq!(iterator.next(), Some(pair.first()),);

        assert_eq!(iterator.next(), Some(pair.second()),);

        assert_eq!(iterator.next(), None);
    }

    #[test]
    fn pair_owned_iteration_preserves_fragments() {
        let vocabulary = reference_vocabulary();

        let pair = represent_sequence_pair("x", "123", &vocabulary).unwrap();

        let expected = [pair.first().clone(), pair.second().clone()];

        assert!(pair.into_iter().eq(expected));
    }

    // ------------------------------------------------------------
    // Pair reversal
    // ------------------------------------------------------------

    #[test]
    fn reversed_pair_exchanges_sequences() {
        let vocabulary = reference_vocabulary();

        let pair = represent_sequence_pair("x", "123", &vocabulary).unwrap();

        let reversed = pair.reversed();

        assert_eq!(reversed.first(), pair.second());

        assert_eq!(reversed.second(), pair.first());
    }

    #[test]
    fn double_reversal_preserves_complete_pair() {
        let vocabulary = reference_vocabulary();

        let pair = represent_sequence_pair("x", "123", &vocabulary).unwrap();

        assert_eq!(pair.reversed().into_reversed(), pair,);
    }

    #[test]
    fn reversed_pair_matches_reversed_source_extraction() {
        let vocabulary = reference_vocabulary();

        let first = represent_sequence_pair("return x", "y = 123", &vocabulary)
            .unwrap();

        let second =
            represent_sequence_pair("y = 123", "return x", &vocabulary)
                .unwrap();

        assert_eq!(first.into_reversed(), second,);
    }

    #[test]
    fn reversal_preserves_vocabulary_identity() {
        let vocabulary = reference_vocabulary();

        let pair = represent_sequence_pair("x", "123", &vocabulary).unwrap();

        assert_eq!(
            pair.reversed().vocabulary_digest(),
            pair.vocabulary_digest(),
        );
    }

    #[test]
    fn reversal_preserves_aggregate_metadata() {
        let vocabulary = reference_vocabulary();

        let pair =
            represent_sequence_pair("x + y", "123", &vocabulary).unwrap();

        let reversed = pair.reversed();

        assert_eq!(
            pair.total_retained_count(),
            reversed.total_retained_count(),
        );

        assert_eq!(pair.total_unknown_count(), reversed.total_unknown_count(),);

        assert_eq!(
            pair.total_valid_window_count(),
            reversed.total_valid_window_count(),
        );
    }

    // ------------------------------------------------------------
    // Pair aggregate metadata
    // ------------------------------------------------------------

    #[test]
    fn empty_pair_has_no_real_tokens() {
        let vocabulary = reference_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        assert!(pair.is_empty());

        assert!(pair.has_empty_sequence());

        assert_eq!(pair.total_retained_count(), 0);

        assert_eq!(pair.total_padding_count(), 2048);
    }

    #[test]
    fn pair_with_one_empty_fragment_is_not_entirely_empty() {
        let vocabulary = reference_vocabulary();

        let pair = represent_sequence_pair("", "x", &vocabulary).unwrap();

        assert!(!pair.is_empty());

        assert!(pair.has_empty_sequence());
    }

    #[test]
    fn pair_retained_counts_are_additive() {
        let vocabulary = reference_vocabulary();

        let pair =
            represent_sequence_pair("x + y", "123", &vocabulary).unwrap();

        assert_eq!(pair.total_retained_count(), 4);

        assert_eq!(pair.total_padding_count(), 2044);
    }

    #[test]
    fn pair_original_counts_preserve_fragment_order() {
        let vocabulary = reference_vocabulary();

        let pair =
            represent_sequence_pair("x + y", "123", &vocabulary).unwrap();

        assert_eq!(pair.original_counts(), [3, 1],);

        assert_eq!(pair.total_original_count(), Some(4),);
    }

    #[test]
    fn pair_unknown_count_is_additive() {
        let vocabulary = reference_vocabulary();

        let pair =
            represent_sequence_pair("x + y", "a + b + c", &vocabulary).unwrap();

        assert_eq!(pair.total_unknown_count(), 3);

        assert_eq!(pair.total_known_count(), 5);
    }

    #[test]
    fn pair_coverage_uses_token_weighted_denominator() {
        let vocabulary = reference_vocabulary();

        let first = encode_repeated(b"IDENT", 1, &vocabulary);

        let second = encode_repeated(b"unseen", 3, &vocabulary);

        let pair = EncodedPair::try_new(first, second).unwrap();

        assert_eq!(pair.vocabulary_coverage(), Some(0.25),);

        assert_eq!(pair.unknown_fraction(), Some(0.75),);
    }

    #[test]
    fn empty_pair_coverage_is_undefined() {
        let vocabulary = reference_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        assert_eq!(pair.vocabulary_coverage(), None);

        assert_eq!(pair.unknown_fraction(), None);
    }

    #[test]
    fn pair_can_have_one_truncated_fragment() {
        let vocabulary = reference_vocabulary();

        let first = encode_repeated(b"IDENT", 1025, &vocabulary);

        let second = encode_repeated(b"IDENT", 1024, &vocabulary);

        let pair = EncodedPair::try_new(first, second).unwrap();

        assert!(pair.has_truncation());

        assert_eq!(pair.truncated_sequence_count(), 1,);

        assert_eq!(pair.total_discarded_count(), Some(1),);
    }

    #[test]
    fn pair_can_have_two_truncated_fragments() {
        let vocabulary = reference_vocabulary();

        let first = encode_repeated(b"IDENT", 2000, &vocabulary);

        let second = encode_repeated(b"NUMBER", 3000, &vocabulary);

        let pair = EncodedPair::try_new(first, second).unwrap();

        assert_eq!(pair.truncated_sequence_count(), 2,);

        assert_eq!(pair.total_retained_count(), 2048,);

        assert_eq!(pair.total_discarded_count(), Some(2952),);
    }

    #[test]
    fn pair_window_counts_remain_independent() {
        let vocabulary = reference_vocabulary();

        let pair =
            represent_sequence_pair("x * y", "123", &vocabulary).unwrap();

        assert_eq!(pair.total_valid_window_count(), 1,);

        assert_eq!(pair.total_invalid_window_count(), 2043,);

        assert!(pair.has_valid_windows());

        assert!(!pair.both_have_valid_windows());
    }

    #[test]
    fn two_full_sequences_have_2044_valid_windows() {
        let vocabulary = reference_vocabulary();

        let first = encode_repeated(b"IDENT", 1024, &vocabulary);

        let second = first.clone();

        let pair = EncodedPair::try_new(first, second).unwrap();

        assert_eq!(pair.total_valid_window_count(), 2044,);

        assert_eq!(pair.total_invalid_window_count(), 0,);
    }

    #[test]
    fn two_truncated_sequences_have_2040_valid_windows() {
        let vocabulary = reference_vocabulary();

        let first = encode_repeated(b"IDENT", 1025, &vocabulary);

        let second = first.clone();

        let pair = EncodedPair::try_new(first, second).unwrap();

        assert_eq!(pair.total_valid_window_count(), 2040,);

        assert_eq!(pair.total_invalid_window_count(), 4,);
    }

    #[test]
    fn pair_original_count_overflow_is_reported() {
        let vocabulary = reference_vocabulary();

        let first =
            EncodedSequence::try_new([2; 1024], usize::MAX, &vocabulary)
                .unwrap();

        let second = first.clone();

        let pair = EncodedPair::try_new(first, second).unwrap();

        assert_eq!(pair.total_original_count(), None,);

        assert_eq!(pair.total_discarded_count(), None,);
    }

    // ------------------------------------------------------------
    // Pair vocabulary integrity
    // ------------------------------------------------------------

    #[test]
    fn pair_reports_shared_vocabulary_identity() {
        let vocabulary = reference_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        assert_eq!(pair.vocabulary_digest(), vocabulary.digest(),);
    }

    #[test]
    fn pair_can_be_revalidated_against_original_vocabulary() {
        let vocabulary = reference_vocabulary();

        let pair = represent_sequence_pair("x", "123", &vocabulary).unwrap();

        assert!(pair.validate_against(&vocabulary).is_ok());
    }

    #[test]
    fn pair_revalidation_rejects_incompatible_vocabulary() {
        let vocabulary = reference_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        assert!(pair.validate_against(&Vocabulary::empty(),).is_err());
    }

    // ------------------------------------------------------------
    // Native memory and concurrency
    // ------------------------------------------------------------

    #[test]
    fn reported_sequence_size_matches_native_type() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        assert_eq!(
            sequence.native_bytes(),
            core::mem::size_of::<EncodedSequence>(),
        );
    }

    #[test]
    fn reported_pair_size_matches_native_type() {
        let vocabulary = reference_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        assert_eq!(pair.native_bytes(), core::mem::size_of::<EncodedPair>(),);
    }

    #[test]
    fn numerical_payload_remains_exactly_one_byte_per_token() {
        let vocabulary = reference_vocabulary();

        let sequence = EncodedSequence::empty(&vocabulary);

        assert_eq!(core::mem::size_of_val(sequence.as_array()), 1024,);
    }

    #[test]
    fn sequences_and_pairs_support_thread_safe_sharing() {
        fn assert_traits<T: Send + Sync>() {}

        assert_traits::<EncodedSequence>();
        assert_traits::<EncodedPair>();
    }

    #[test]
    fn cloned_sequence_preserves_all_metadata() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 2000, &vocabulary);

        assert_eq!(sequence.clone(), sequence,);
    }

    #[test]
    fn independent_threads_produce_equal_sequences() {
        let vocabulary = reference_vocabulary();

        std::thread::scope(|scope| {
            let first = scope.spawn(|| {
                encode_sequence("return x * x", &vocabulary).unwrap()
            });

            let second = scope.spawn(|| {
                encode_sequence("return x * x", &vocabulary).unwrap()
            });

            assert_eq!(first.join().unwrap(), second.join().unwrap(),);
        });
    }

    // ------------------------------------------------------------
    // Diagnostic formatting
    // ------------------------------------------------------------

    #[test]
    fn sequence_debug_reports_metadata_without_source_text() {
        let vocabulary = reference_vocabulary();

        let sequence =
            encode_sequence("private_source_identifier", &vocabulary).unwrap();

        let diagnostic = format!("{sequence:?}");

        assert!(diagnostic.contains("EncodedSequence"));

        assert!(diagnostic.contains("unknown_count"));

        assert!(!diagnostic.contains("private_source_identifier",));
    }

    #[test]
    fn sequence_debug_does_not_materialize_identifier_array() {
        let vocabulary = reference_vocabulary();

        let sequence = encode_repeated(b"IDENT", 1024, &vocabulary);

        let diagnostic = format!("{sequence:?}");

        assert!(!diagnostic.contains("2, 2, 2, 2"));
    }

    #[test]
    fn pair_debug_preserves_pair_identity() {
        let vocabulary = reference_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        let diagnostic = format!("{pair:?}");

        assert!(diagnostic.contains("EncodedPair"));

        assert!(diagnostic.contains("first"));

        assert!(diagnostic.contains("second"));
    }

    // ------------------------------------------------------------
    // Determinism and complete integration
    // ------------------------------------------------------------

    #[test]
    fn repeated_source_encoding_is_deterministic() {
        let vocabulary = reference_vocabulary();

        let expected = encode_sequence("return x * x", &vocabulary).unwrap();

        for _ in 0..32 {
            assert_eq!(
                encode_sequence("return x * x", &vocabulary,).unwrap(),
                expected,
            );
        }
    }

    #[test]
    fn serialized_vocabulary_preserves_sequence_encoding() {
        let original_vocabulary = reference_vocabulary();

        let serialized = original_vocabulary.to_json_bytes().unwrap();

        let restored_vocabulary =
            Vocabulary::from_json_bytes(&serialized).unwrap();

        let first =
            encode_sequence("return x * x", &original_vocabulary).unwrap();

        let second =
            encode_sequence("return x * x", &restored_vocabulary).unwrap();

        assert_eq!(first, second);
    }

    #[test]
    fn all_boundary_sequences_survive_reconstruction() {
        let vocabulary = reference_vocabulary();

        for count in BOUNDARY_COUNTS {
            let original =
                encode_normalized_tokens(&reference_tokens(count), &vocabulary)
                    .unwrap();

            let restored = EncodedSequence::try_from_artifact(
                original.as_slice(),
                original.original_count(),
                original.unknown_count(),
                original.vocabulary_digest(),
                &vocabulary,
            )
            .unwrap();

            assert_eq!(original, restored);
        }
    }

    #[test]
    fn complete_pipeline_preserves_independent_fixture() {
        let vocabulary = reference_vocabulary();

        let pair = represent_sequence_pair(
            "return x * x",
            "return n + n",
            &vocabulary,
        )
        .unwrap();

        assert_eq!(pair.first().retained_ids(), &[7, 2, 5, 2],);

        assert_eq!(pair.second().retained_ids(), &[7, 2, 1, 2],);

        assert_eq!(pair.total_retained_count(), 8);

        assert_eq!(pair.total_unknown_count(), 1);

        assert_eq!(pair.total_known_count(), 7);

        assert_eq!(pair.total_valid_window_count(), 4,);

        assert_eq!(pair.vocabulary_coverage(), Some(0.875),);
    }
}
