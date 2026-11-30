//! Canonical positional masks for neural model representations.
//!
//! This module implements deterministic token and convolution
//! window validity for the Siamese CNN representation pipeline.
//!
//! # Architectural Responsibilities
//!
//! - Derive token validity from canonical sequence metadata.
//! - Identify artificial right-padding positions.
//! - Identify retained sequence segments.
//! - Exclude convolution windows containing padding.
//! - Exclude windows crossing artificial truncation boundaries.
//! - Expose allocation-free positional mask traversal.
//! - Materialize explicit masks for external artifact interchange.
//! - Validate externally supplied masks against canonical layouts.
//!
//! # Experimental Scope
//!
//! This module supports experiment E10, which consumes two
//! independently encoded normalized lexical token sequences.
//!
//! Each sequence contains exactly 1024 numerical token positions.
//!
//! The canonical convolution architecture uses a kernel width
//! of three and a stride of one, producing 1022 possible window
//! positions before masking.
//!
//! # Positional Validity
//!
//! A token position is valid when it corresponds to a retained
//! original lexical token.
//!
//! Artificial right-padding positions are invalid.
//!
//! Unknown token identifiers remain valid because they represent
//! actual observed lexical tokens.
//!
//! # Truncation Policy
//!
//! Sequences containing more than 1024 original tokens retain
//! the first 512 and the final 512 tokens.
//!
//! The retained prefix and suffix constitute independent
//! contiguous source segments.
//!
//! Convolution windows crossing the artificial boundary between
//! those segments are invalid.
//!
//! With the canonical width-three convolution kernel, exactly
//! two window positions cross this boundary: 510 and 511.
//!
//! # Compact Representation
//!
//! Token and convolution validity can be derived entirely from
//! the original token count.
//!
//! Consequently, this module does not permanently store a dense
//! Boolean mask for every sequence.
//!
//! A compact immutable layout stores the original token count
//! and derives all other positional information.
//!
//! Explicit token masks, convolution masks and segment identifier
//! arrays may be materialized when required by external consumers.
//!
//! # Validation Boundaries
//!
//! Positional validity does not independently establish that
//! numerical token identifiers are compatible with a vocabulary.
//!
//! The sequence representation layer is responsible for checking
//! actual token identifiers, assigned vocabulary slots, padding
//! consistency and vocabulary identity.
//!
//! # Empty Sequences
//!
//! Empty sequences contain no valid token positions and no valid
//! convolution windows.
//!
//! Sequences containing fewer than three retained tokens also
//! contain no valid convolution windows.
//!
//! The downstream pooling implementation must produce a zero
//! pooled representation when no valid windows are available.
//!
//! # Allocation
//!
//! Layout construction, positional validation and mask traversal
//! introduce no heap allocations.
//!
//! Materialized arrays use fixed-dimensional owned storage.
//!
//! # Scientific Boundaries
//!
//! Masking prevents artificial sequence positions and truncation
//! boundaries from participating in convolutional feature
//! extraction.
//!
//! It does not recover discarded source tokens or establish
//! semantic equivalence between source-code fragments.

use core::fmt;
use core::iter::FusedIterator;
use core::ops::Range;

use crate::error::{RepresentationResult, validate_window_index};

use crate::schema::{
    CNN_FIRST_SEAM_WINDOW, CNN_KERNEL_WIDTH, CNN_LAST_SEAM_WINDOW,
    CNN_SEAM_WINDOW_COUNT, CNN_WINDOW_COUNT, SEQUENCE_LENGTH,
    TRUNCATION_PREFIX_LENGTH, TRUNCATION_SEAM_INDEX, TRUNCATION_SUFFIX_LENGTH,
    crosses_truncation_seam, discarded_token_count, padding_token_count,
    requires_truncation, retained_segment_count, retained_token_count,
    valid_window_count,
};

// ================================================================
// Canonical mask constants
// ================================================================

/// Number of positions in a materialized token validity mask.
pub const TOKEN_MASK_LENGTH: usize = SEQUENCE_LENGTH;

/// Number of positions in a materialized convolution window mask.
pub const WINDOW_MASK_LENGTH: usize = CNN_WINDOW_COUNT;

/// Number of bytes in a materialized binary token mask.
///
/// Each position is represented by one unsigned byte.
pub const TOKEN_MASK_PAYLOAD_BYTES: usize = TOKEN_MASK_LENGTH;

/// Number of bytes in a materialized binary convolution mask.
pub const WINDOW_MASK_PAYLOAD_BYTES: usize = WINDOW_MASK_LENGTH;

/// Number of bytes in a materialized segment identifier array.
pub const SEGMENT_MASK_PAYLOAD_BYTES: usize = SEQUENCE_LENGTH;

/// Canonical identifier for artificial padding positions.
pub const PADDING_SEGMENT_ID: u8 = 0;

/// Canonical identifier for the first retained source segment.
///
/// All real tokens in an untruncated sequence belong to this
/// segment.
pub const FIRST_SEGMENT_ID: u8 = 1;

/// Canonical identifier for the retained suffix of a truncated
/// source sequence.
pub const SECOND_SEGMENT_ID: u8 = 2;

/// Canonical byte value for an invalid binary mask position.
pub const MASK_INVALID: u8 = 0;

/// Canonical byte value for a valid binary mask position.
pub const MASK_VALID: u8 = 1;

/// Number of bytes in the compact native positional layout.
///
/// This is a platform-dependent native memory measurement, not
/// a serialized artifact size.
pub const SEQUENCE_LAYOUT_BYTES: usize = core::mem::size_of::<usize>();

// ================================================================
// Canonical materialized mask types
// ================================================================

/// Fixed-dimensional Boolean token validity mask.
pub type TokenMask = [bool; TOKEN_MASK_LENGTH];

/// Fixed-dimensional Boolean convolution window validity mask.
pub type WindowMask = [bool; WINDOW_MASK_LENGTH];

/// Canonical byte-oriented token validity mask.
pub type BinaryTokenMask = [u8; TOKEN_MASK_LENGTH];

/// Canonical byte-oriented convolution validity mask.
pub type BinaryWindowMask = [u8; WINDOW_MASK_LENGTH];

/// Canonical positional segment identifier.
pub type SegmentId = u8;

/// Fixed-dimensional segment identifier array.
///
/// Padding positions use identifier zero.
///
/// Retained source segments use identifiers one and two.
pub type SegmentMask = [SegmentId; SEQUENCE_LENGTH];

// ================================================================
// Retained source segment classification
// ================================================================

/// Semantic classification of a sequence position.
///
/// Padding does not belong to an original source segment.
///
/// The second segment exists only when prefix-suffix truncation
/// has been applied.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SequenceSegment {
    /// Artificial right-padding position.
    Padding = PADDING_SEGMENT_ID,

    /// First retained contiguous source segment.
    First = FIRST_SEGMENT_ID,

    /// Second retained contiguous source segment.
    Second = SECOND_SEGMENT_ID,
}

impl SequenceSegment {
    /// Returns the canonical numerical segment identifier.
    #[must_use]
    pub const fn id(self) -> SegmentId {
        self as SegmentId
    }

    /// Returns the canonical segment name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Padding => "padding",
            Self::First => "first",
            Self::Second => "second",
        }
    }

    /// Returns whether this segment represents artificial padding.
    #[must_use]
    pub const fn is_padding(self) -> bool {
        matches!(self, Self::Padding)
    }

    /// Returns whether this segment contains original source tokens.
    #[must_use]
    pub const fn is_real(self) -> bool {
        !self.is_padding()
    }

    /// Resolves a canonical segment identifier.
    ///
    /// Unrecognized identifiers return `None`.
    #[must_use]
    pub const fn from_id(id: SegmentId) -> Option<Self> {
        match id {
            PADDING_SEGMENT_ID => Some(Self::Padding),
            FIRST_SEGMENT_ID => Some(Self::First),
            SECOND_SEGMENT_ID => Some(Self::Second),
            _ => None,
        }
    }
}

impl fmt::Display for SequenceSegment {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

impl From<SequenceSegment> for SegmentId {
    fn from(segment: SequenceSegment) -> Self {
        segment.id()
    }
}

// ================================================================
// Convolution window validity
// ================================================================

/// Positional classification of a convolution window.
///
/// This classification distinguishes artificial padding from
/// artificial truncation boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum WindowStatus {
    /// Window contains only retained tokens from one segment.
    Valid,

    /// Window contains at least one artificial padding position.
    ContainsPadding,

    /// Window crosses the artificial truncation boundary.
    CrossesTruncationSeam,

    /// Window index is outside the canonical convolution domain.
    OutOfBounds,
}

impl WindowStatus {
    /// Returns whether the window may participate in convolution.
    #[must_use]
    pub const fn is_valid(self) -> bool {
        matches!(self, Self::Valid)
    }

    /// Returns whether the window must be excluded.
    #[must_use]
    pub const fn is_invalid(self) -> bool {
        !self.is_valid()
    }

    /// Returns whether the window contains artificial padding.
    #[must_use]
    pub const fn contains_padding(self) -> bool {
        matches!(self, Self::ContainsPadding)
    }

    /// Returns whether the window crosses the truncation seam.
    #[must_use]
    pub const fn crosses_seam(self) -> bool {
        matches!(self, Self::CrossesTruncationSeam)
    }

    /// Returns whether the window index is out of bounds.
    #[must_use]
    pub const fn is_out_of_bounds(self) -> bool {
        matches!(self, Self::OutOfBounds)
    }

    /// Returns the canonical binary validity value.
    #[must_use]
    pub const fn mask_value(self) -> u8 {
        if self.is_valid() {
            MASK_VALID
        } else {
            MASK_INVALID
        }
    }

    /// Returns a stable machine-readable status name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Valid => "valid",
            Self::ContainsPadding => "contains_padding",
            Self::CrossesTruncationSeam => "crosses_truncation_seam",
            Self::OutOfBounds => "out_of_bounds",
        }
    }
}

impl fmt::Display for WindowStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

// ================================================================
// Compact canonical sequence layout
// ================================================================

/// Immutable positional layout of one canonical token sequence.
///
/// The layout stores the original token count.
///
/// Retained cardinality, padding cardinality, truncation state,
/// segment boundaries and convolution validity are derived
/// deterministically from that count.
///
/// This type does not own numerical token identifiers.
///
/// # Memory Layout
///
/// The native representation occupies exactly one `usize`.
///
/// It does not contain materialized Boolean or byte masks.
///
/// # Examples
///
/// ```rust
/// use aivora_representation::{
///     SequenceLayout,
///     WindowStatus,
/// };
///
/// let layout = SequenceLayout::new(5);
///
/// assert_eq!(layout.original_count(), 5);
/// assert_eq!(layout.retained_count(), 5);
/// assert_eq!(layout.padding_count(), 1019);
/// assert_eq!(layout.valid_window_count(), 3);
///
/// assert_eq!(
///     layout.window_status(2),
///     WindowStatus::Valid,
/// );
///
/// assert_eq!(
///     layout.window_status(3),
///     WindowStatus::ContainsPadding,
/// );
/// ```
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct SequenceLayout {
    original_count: usize,
}

// ================================================================
// Layout construction
// ================================================================

impl SequenceLayout {
    /// Constructs a canonical positional layout.
    ///
    /// Every unsigned original token count is supported.
    ///
    /// Construction performs no allocation and does not require
    /// source text, numerical identifiers or a vocabulary.
    #[must_use]
    pub const fn new(original_count: usize) -> Self {
        Self { original_count }
    }

    /// Constructs the canonical empty sequence layout.
    #[must_use]
    pub const fn empty() -> Self {
        Self::new(0)
    }
}

impl Default for SequenceLayout {
    fn default() -> Self {
        Self::empty()
    }
}

impl From<usize> for SequenceLayout {
    fn from(original_count: usize) -> Self {
        Self::new(original_count)
    }
}

// ================================================================
// Canonical sequence metadata
// ================================================================

impl SequenceLayout {
    /// Returns the original lexical token count.
    #[must_use]
    pub const fn original_count(&self) -> usize {
        self.original_count
    }

    /// Returns the fixed encoded sequence length.
    #[must_use]
    pub const fn encoded_len(&self) -> usize {
        SEQUENCE_LENGTH
    }

    /// Returns the number of retained original tokens.
    #[must_use]
    pub const fn retained_count(&self) -> usize {
        retained_token_count(self.original_count)
    }

    /// Returns the number of discarded original tokens.
    #[must_use]
    pub const fn discarded_count(&self) -> usize {
        discarded_token_count(self.original_count)
    }

    /// Returns the number of artificial right-padding positions.
    #[must_use]
    pub const fn padding_count(&self) -> usize {
        padding_token_count(self.original_count)
    }

    /// Returns whether prefix-suffix truncation is required.
    #[must_use]
    pub const fn is_truncated(&self) -> bool {
        requires_truncation(self.original_count)
    }

    /// Returns whether the original sequence contains no tokens.
    ///
    /// The fixed encoded numerical sequence still contains
    /// 1024 padding positions when this returns true.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.original_count == 0
    }

    /// Returns whether at least one original token is retained.
    #[must_use]
    pub const fn has_tokens(&self) -> bool {
        !self.is_empty()
    }

    /// Returns whether the encoded sequence contains padding.
    #[must_use]
    pub const fn has_padding(&self) -> bool {
        self.padding_count() != 0
    }

    /// Returns whether all encoded positions contain real tokens.
    ///
    /// Exactly full and truncated sequences both satisfy this
    /// condition.
    #[must_use]
    pub const fn is_full(&self) -> bool {
        self.retained_count() == SEQUENCE_LENGTH
    }

    /// Returns the number of retained contiguous source segments.
    ///
    /// Empty sequences have zero segments.
    ///
    /// Nonempty untruncated sequences have one segment.
    ///
    /// Truncated sequences have two segments.
    #[must_use]
    pub const fn segment_count(&self) -> usize {
        retained_segment_count(self.original_count)
    }

    /// Returns the artificial truncation seam, when present.
    ///
    /// The returned index identifies the first position of the
    /// second retained segment.
    #[must_use]
    pub const fn seam_index(&self) -> Option<usize> {
        if self.is_truncated() {
            Some(TRUNCATION_SEAM_INDEX)
        } else {
            None
        }
    }

    /// Returns the native compact layout size in bytes.
    #[must_use]
    pub const fn native_payload_bytes(&self) -> usize {
        SEQUENCE_LAYOUT_BYTES
    }
}

// ================================================================
// Retained position ranges
// ================================================================

impl SequenceLayout {
    /// Returns the encoded range containing retained real tokens.
    ///
    /// The returned positions form a contiguous encoded range,
    /// even when the underlying original source is truncated.
    #[must_use]
    pub const fn retained_range(&self) -> Range<usize> {
        0..self.retained_count()
    }

    /// Returns the range containing artificial right padding.
    ///
    /// Fully occupied sequences return an empty range.
    #[must_use]
    pub const fn padding_range(&self) -> Range<usize> {
        self.retained_count()..SEQUENCE_LENGTH
    }

    /// Returns the encoded range of the first retained segment.
    ///
    /// For an untruncated sequence, this contains all retained
    /// real tokens.
    ///
    /// For a truncated sequence, this contains the first
    /// 512 original tokens.
    #[must_use]
    pub const fn first_segment_range(&self) -> Range<usize> {
        if self.is_truncated() {
            0..TRUNCATION_PREFIX_LENGTH
        } else {
            0..self.retained_count()
        }
    }

    /// Returns the encoded range of the second retained segment.
    ///
    /// Untruncated sequences return `None`.
    #[must_use]
    pub const fn second_segment_range(&self) -> Option<Range<usize>> {
        if self.is_truncated() {
            Some(TRUNCATION_SEAM_INDEX..SEQUENCE_LENGTH)
        } else {
            None
        }
    }

    /// Returns the original source range retained as the prefix.
    #[must_use]
    pub const fn original_prefix_range(&self) -> Range<usize> {
        self.first_segment_range()
    }

    /// Returns the original source range retained as the suffix.
    ///
    /// Untruncated sequences return `None`.
    #[must_use]
    pub const fn original_suffix_range(&self) -> Option<Range<usize>> {
        if self.is_truncated() {
            Some(
                self.original_count - TRUNCATION_SUFFIX_LENGTH
                    ..self.original_count,
            )
        } else {
            None
        }
    }

    /// Returns the original source range discarded by truncation.
    ///
    /// Untruncated sequences return an empty range positioned
    /// immediately after the last original token.
    #[must_use]
    pub const fn discarded_range(&self) -> Range<usize> {
        if self.is_truncated() {
            TRUNCATION_PREFIX_LENGTH
                ..self.original_count - TRUNCATION_SUFFIX_LENGTH
        } else {
            self.original_count..self.original_count
        }
    }
}

// ================================================================
// Token position classification
// ================================================================

impl SequenceLayout {
    /// Returns whether an encoded token position contains a
    /// retained original token.
    ///
    /// Out-of-range positions return false.
    #[must_use]
    pub const fn is_token_valid(&self, index: usize) -> bool {
        index < self.retained_count()
    }

    /// Returns whether an encoded position is artificial padding.
    ///
    /// Out-of-range positions return false.
    #[must_use]
    pub const fn is_padding_position(&self, index: usize) -> bool {
        index < SEQUENCE_LENGTH && index >= self.retained_count()
    }

    /// Returns whether an index belongs to the encoded domain.
    #[must_use]
    pub const fn contains_position(&self, index: usize) -> bool {
        index < SEQUENCE_LENGTH
    }

    /// Returns positional validity for an encoded token index.
    ///
    /// Out-of-range indices return `None`.
    #[must_use]
    pub const fn token_validity(&self, index: usize) -> Option<bool> {
        if index >= SEQUENCE_LENGTH {
            None
        } else {
            Some(self.is_token_valid(index))
        }
    }

    /// Returns the source segment associated with a position.
    ///
    /// Out-of-range positions return `None`.
    #[must_use]
    pub const fn segment(&self, index: usize) -> Option<SequenceSegment> {
        if index >= SEQUENCE_LENGTH {
            return None;
        }

        if index >= self.retained_count() {
            return Some(SequenceSegment::Padding);
        }

        if self.is_truncated() && index >= TRUNCATION_SEAM_INDEX {
            Some(SequenceSegment::Second)
        } else {
            Some(SequenceSegment::First)
        }
    }

    /// Returns the canonical segment identifier at a position.
    ///
    /// Out-of-range positions return `None`.
    #[must_use]
    pub fn segment_id(&self, index: usize) -> Option<SegmentId> {
        self.segment(index).map(SequenceSegment::id)
    }
}

// ================================================================
// Original and encoded index mapping
// ================================================================

impl SequenceLayout {
    /// Resolves an encoded position to its original token index.
    ///
    /// Padding and out-of-range positions return `None`.
    ///
    /// Positions in a retained suffix are mapped to the original
    /// suffix rather than to the discarded middle region.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_representation::SequenceLayout;
    ///
    /// let layout = SequenceLayout::new(2000);
    ///
    /// assert_eq!(layout.original_index(0), Some(0));
    /// assert_eq!(layout.original_index(511), Some(511));
    /// assert_eq!(layout.original_index(512), Some(1488));
    /// assert_eq!(layout.original_index(1023), Some(1999));
    /// ```
    #[must_use]
    pub const fn original_index(&self, encoded_index: usize) -> Option<usize> {
        if !self.is_token_valid(encoded_index) {
            return None;
        }

        if self.is_truncated() && encoded_index >= TRUNCATION_SEAM_INDEX {
            let suffix_start = self.original_count - TRUNCATION_SUFFIX_LENGTH;

            let offset = encoded_index - TRUNCATION_SEAM_INDEX;

            Some(suffix_start + offset)
        } else {
            Some(encoded_index)
        }
    }

    /// Resolves an original token index to its encoded position.
    ///
    /// Discarded original tokens and out-of-range indices return
    /// `None`.
    #[must_use]
    pub const fn encoded_index(&self, original_index: usize) -> Option<usize> {
        if original_index >= self.original_count {
            return None;
        }

        if !self.is_truncated() {
            return Some(original_index);
        }

        if original_index < TRUNCATION_PREFIX_LENGTH {
            return Some(original_index);
        }

        let suffix_start = self.original_count - TRUNCATION_SUFFIX_LENGTH;

        if original_index >= suffix_start {
            let offset = original_index - suffix_start;

            Some(TRUNCATION_SEAM_INDEX + offset)
        } else {
            None
        }
    }
}

// ================================================================
// Convolution window metadata
// ================================================================

impl SequenceLayout {
    /// Returns the number of possible convolution windows.
    ///
    /// This count includes windows subsequently excluded by
    /// padding and truncation masking.
    #[must_use]
    pub const fn window_count(&self) -> usize {
        CNN_WINDOW_COUNT
    }

    /// Returns the number of valid convolution windows.
    #[must_use]
    pub const fn valid_window_count(&self) -> usize {
        valid_window_count(self.original_count)
    }

    /// Returns the number of excluded convolution windows.
    #[must_use]
    pub const fn invalid_window_count(&self) -> usize {
        CNN_WINDOW_COUNT - self.valid_window_count()
    }

    /// Returns the number of windows excluded by truncation.
    #[must_use]
    pub const fn seam_window_count(&self) -> usize {
        if self.is_truncated() {
            CNN_SEAM_WINDOW_COUNT
        } else {
            0
        }
    }

    /// Returns the number of windows excluded by padding.
    #[must_use]
    pub const fn padding_window_count(&self) -> usize {
        self.invalid_window_count() - self.seam_window_count()
    }

    /// Returns whether at least one valid convolution window exists.
    #[must_use]
    pub const fn has_valid_windows(&self) -> bool {
        self.valid_window_count() != 0
    }

    /// Returns whether every possible convolution window is valid.
    ///
    /// This occurs only for an exactly full untruncated sequence.
    #[must_use]
    pub const fn all_windows_valid(&self) -> bool {
        self.valid_window_count() == CNN_WINDOW_COUNT
    }

    /// Returns whether an index belongs to the convolution domain.
    #[must_use]
    pub const fn contains_window(&self, index: usize) -> bool {
        index < CNN_WINDOW_COUNT
    }

    /// Returns the range of window starts crossing the artificial
    /// truncation seam.
    ///
    /// Untruncated sequences return `None`.
    #[must_use]
    pub const fn seam_window_range(&self) -> Option<Range<usize>> {
        if self.is_truncated() {
            Some(CNN_FIRST_SEAM_WINDOW..CNN_LAST_SEAM_WINDOW + 1)
        } else {
            None
        }
    }
}

// ================================================================
// Convolution window classification
// ================================================================

impl SequenceLayout {
    /// Classifies a possible convolution window.
    ///
    /// Bounds are checked before index arithmetic.
    ///
    /// A window is valid only when all three positions correspond
    /// to retained tokens from one contiguous original segment.
    #[must_use]
    pub const fn window_status(&self, start: usize) -> WindowStatus {
        if start >= CNN_WINDOW_COUNT {
            return WindowStatus::OutOfBounds;
        }

        let end = start + CNN_KERNEL_WIDTH;

        if end > self.retained_count() {
            return WindowStatus::ContainsPadding;
        }

        if crosses_truncation_seam(start, self.is_truncated()) {
            return WindowStatus::CrossesTruncationSeam;
        }

        WindowStatus::Valid
    }

    /// Returns whether a convolution window may be evaluated.
    ///
    /// Out-of-range window indices return false.
    #[must_use]
    pub const fn is_window_valid(&self, start: usize) -> bool {
        self.window_status(start).is_valid()
    }

    /// Returns validity for an in-range convolution window.
    ///
    /// Out-of-range indices return `None`.
    #[must_use]
    pub const fn window_validity(&self, start: usize) -> Option<bool> {
        if start >= CNN_WINDOW_COUNT {
            None
        } else {
            Some(self.is_window_valid(start))
        }
    }

    /// Returns a checked convolution window classification.
    ///
    /// # Errors
    ///
    /// Returns the canonical representation error for an
    /// out-of-range convolution window index.
    pub fn try_window_status(
        &self,
        start: usize,
    ) -> RepresentationResult<WindowStatus> {
        validate_window_index(start)?;

        Ok(self.window_status(start))
    }

    /// Returns the encoded positions occupied by a convolution
    /// window, regardless of its positional validity.
    ///
    /// Out-of-range window indices return `None`.
    #[must_use]
    pub const fn window_range(&self, start: usize) -> Option<Range<usize>> {
        if start >= CNN_WINDOW_COUNT {
            None
        } else {
            Some(start..start + CNN_KERNEL_WIDTH)
        }
    }

    /// Returns the encoded positions of a valid convolution window.
    ///
    /// Invalid and out-of-range windows return `None`.
    #[must_use]
    pub const fn valid_window_range(
        &self,
        start: usize,
    ) -> Option<Range<usize>> {
        if self.is_window_valid(start) {
            Some(start..start + CNN_KERNEL_WIDTH)
        } else {
            None
        }
    }

    /// Returns the original contiguous source range associated
    /// with a valid convolution window.
    ///
    /// Padding, truncation seam and out-of-range windows return
    /// `None`.
    #[must_use]
    pub fn original_window_range(&self, start: usize) -> Option<Range<usize>> {
        self.valid_window_range(start)?;

        let original_start = self.original_index(start)?;

        Some(original_start..original_start + CNN_KERNEL_WIDTH)
    }
}

// ================================================================
// Allocation-free token traversal
// ================================================================

impl SequenceLayout {
    /// Iterates over valid encoded token indices.
    pub fn valid_token_indices(&self) -> Range<usize> {
        self.retained_range()
    }

    /// Iterates over artificial padding indices.
    pub fn padding_indices(&self) -> Range<usize> {
        self.padding_range()
    }

    /// Iterates over Boolean token validity in encoded order.
    ///
    /// Exactly 1024 Boolean values are produced.
    pub fn token_mask_iter(
        &self,
    ) -> impl ExactSizeIterator<Item = bool> + DoubleEndedIterator + FusedIterator + '_
    {
        (0..SEQUENCE_LENGTH).map(move |index| self.is_token_valid(index))
    }

    /// Iterates over canonical binary token validity values.
    pub fn binary_token_mask_iter(
        &self,
    ) -> impl ExactSizeIterator<Item = u8> + DoubleEndedIterator + FusedIterator + '_
    {
        self.token_mask_iter().map(u8::from)
    }

    /// Iterates over retained original token indices.
    ///
    /// Truncated sequences skip the discarded original middle
    /// region without allocating an intermediate index collection.
    ///
    /// Arithmetic is ordered to prevent intermediate overflow,
    /// including when the original count equals `usize::MAX`.
    pub fn original_indices(
        &self,
    ) -> impl ExactSizeIterator<Item = usize>
    + DoubleEndedIterator
    + FusedIterator
    + '_ {
        let truncated = self.is_truncated();

        let suffix_start =
            self.original_count.saturating_sub(TRUNCATION_SUFFIX_LENGTH);

        self.retained_range().map(move |index| {
            if truncated && index >= TRUNCATION_SEAM_INDEX {
                suffix_start + (index - TRUNCATION_SEAM_INDEX)
            } else {
                index
            }
        })
    }

    /// Iterates over canonical segment identifiers.
    ///
    /// Exactly 1024 identifiers are produced.
    pub fn segment_mask_iter(
        &self,
    ) -> impl ExactSizeIterator<Item = SegmentId>
    + DoubleEndedIterator
    + FusedIterator
    + '_ {
        (0..SEQUENCE_LENGTH).map(move |index| {
            if !self.is_token_valid(index) {
                PADDING_SEGMENT_ID
            } else if self.is_truncated() && index >= TRUNCATION_SEAM_INDEX {
                SECOND_SEGMENT_ID
            } else {
                FIRST_SEGMENT_ID
            }
        })
    }
}

// ================================================================
// Allocation-free convolution traversal
// ================================================================

impl SequenceLayout {
    /// Iterates over all possible convolution window starts.
    pub fn window_indices(&self) -> Range<usize> {
        0..CNN_WINDOW_COUNT
    }

    /// Iterates over every valid convolution window start.
    ///
    /// The iterator skips artificial seam windows directly.
    ///
    /// Unlike filtering all possible windows, this iterator
    /// exposes exact remaining cardinality.
    ///
    /// Empty and shorter-than-kernel sequences produce an empty
    /// iterator.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_representation::SequenceLayout;
    ///
    /// let layout = SequenceLayout::new(1025);
    ///
    /// let mut windows = layout.valid_window_indices();
    ///
    /// assert_eq!(windows.len(), 1020);
    /// assert_eq!(windows.next(), Some(0));
    /// assert_eq!(windows.next_back(), Some(1021));
    ///
    /// assert!(!windows.any(
    ///     |index| index == 510 || index == 511
    /// ));
    /// ```
    pub fn valid_window_indices(
        &self,
    ) -> impl ExactSizeIterator<Item = usize>
    + DoubleEndedIterator
    + FusedIterator
    + '_ {
        let truncated = self.is_truncated();

        (0..self.valid_window_count()).map(move |ordinal| {
            if truncated && ordinal >= CNN_FIRST_SEAM_WINDOW {
                ordinal + CNN_SEAM_WINDOW_COUNT
            } else {
                ordinal
            }
        })
    }

    /// Iterates over invalid convolution window starts.
    pub fn invalid_window_indices(
        &self,
    ) -> impl DoubleEndedIterator<Item = usize> + FusedIterator + '_ {
        self.window_indices()
            .filter(move |&index| !self.is_window_valid(index))
    }

    /// Iterates over every possible convolution window status.
    pub fn window_status_iter(
        &self,
    ) -> impl ExactSizeIterator<Item = WindowStatus>
    + DoubleEndedIterator
    + FusedIterator
    + '_ {
        self.window_indices()
            .map(move |index| self.window_status(index))
    }

    /// Iterates over Boolean convolution window validity.
    pub fn window_mask_iter(
        &self,
    ) -> impl ExactSizeIterator<Item = bool> + DoubleEndedIterator + FusedIterator + '_
    {
        self.window_status_iter().map(WindowStatus::is_valid)
    }

    /// Iterates over canonical binary convolution mask values.
    pub fn binary_window_mask_iter(
        &self,
    ) -> impl ExactSizeIterator<Item = u8> + DoubleEndedIterator + FusedIterator + '_
    {
        self.window_status_iter().map(WindowStatus::mask_value)
    }

    /// Iterates over encoded ranges of valid convolution windows.
    pub fn valid_window_ranges(
        &self,
    ) -> impl ExactSizeIterator<Item = Range<usize>>
    + DoubleEndedIterator
    + FusedIterator
    + '_ {
        self.valid_window_indices()
            .map(|start| start..start + CNN_KERNEL_WIDTH)
    }
}

// ================================================================
// Explicit mask materialization
// ================================================================

impl SequenceLayout {
    /// Materializes the canonical Boolean token validity mask.
    ///
    /// The returned array contains exactly 1024 positions.
    #[must_use]
    pub fn token_mask(&self) -> TokenMask {
        core::array::from_fn(|index| self.is_token_valid(index))
    }

    /// Materializes the canonical binary token validity mask.
    ///
    /// Valid positions contain one.
    ///
    /// Padding positions contain zero.
    #[must_use]
    pub fn binary_token_mask(&self) -> BinaryTokenMask {
        core::array::from_fn(|index| u8::from(self.is_token_valid(index)))
    }

    /// Materializes the canonical Boolean convolution mask.
    ///
    /// The returned array contains exactly 1022 positions.
    #[must_use]
    pub fn window_mask(&self) -> WindowMask {
        core::array::from_fn(|index| self.is_window_valid(index))
    }

    /// Materializes the canonical binary convolution mask.
    ///
    /// Valid windows contain one.
    ///
    /// Padding and truncation seam windows contain zero.
    #[must_use]
    pub fn binary_window_mask(&self) -> BinaryWindowMask {
        core::array::from_fn(|index| self.window_status(index).mask_value())
    }

    /// Materializes the canonical segment identifier array.
    ///
    /// Padding positions contain zero.
    ///
    /// First-segment positions contain one.
    ///
    /// Second-segment positions contain two.
    #[must_use]
    pub fn segment_mask(&self) -> SegmentMask {
        core::array::from_fn(|index| {
            if !self.is_token_valid(index) {
                PADDING_SEGMENT_ID
            } else if self.is_truncated() && index >= TRUNCATION_SEAM_INDEX {
                SECOND_SEGMENT_ID
            } else {
                FIRST_SEGMENT_ID
            }
        })
    }
}

// ================================================================
// External mask compatibility
// ================================================================

impl SequenceLayout {
    /// Returns whether an external Boolean token mask exactly
    /// matches the canonical positional layout.
    ///
    /// Incorrect dimensions and incorrect positional values are
    /// rejected.
    #[must_use]
    pub fn matches_token_mask(&self, mask: &[bool]) -> bool {
        mask.len() == TOKEN_MASK_LENGTH
            && self.token_mask_iter().eq(mask.iter().copied())
    }

    /// Returns whether an external binary token mask exactly
    /// matches the canonical positional layout.
    ///
    /// Values outside the binary domain are rejected.
    #[must_use]
    pub fn matches_binary_token_mask(&self, mask: &[u8]) -> bool {
        mask.len() == TOKEN_MASK_LENGTH
            && self.binary_token_mask_iter().eq(mask.iter().copied())
    }

    /// Returns whether an external Boolean convolution mask
    /// exactly matches the canonical positional layout.
    #[must_use]
    pub fn matches_window_mask(&self, mask: &[bool]) -> bool {
        mask.len() == WINDOW_MASK_LENGTH
            && self.window_mask_iter().eq(mask.iter().copied())
    }

    /// Returns whether an external binary convolution mask
    /// exactly matches the canonical positional layout.
    ///
    /// Values outside the binary domain are rejected.
    #[must_use]
    pub fn matches_binary_window_mask(&self, mask: &[u8]) -> bool {
        mask.len() == WINDOW_MASK_LENGTH
            && self.binary_window_mask_iter().eq(mask.iter().copied())
    }

    /// Returns whether an external segment identifier array
    /// exactly matches the canonical positional layout.
    #[must_use]
    pub fn matches_segment_mask(&self, mask: &[SegmentId]) -> bool {
        mask.len() == SEQUENCE_LENGTH
            && self.segment_mask_iter().eq(mask.iter().copied())
    }
}

// ================================================================
// Diagnostic representation
// ================================================================

impl fmt::Debug for SequenceLayout {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SequenceLayout")
            .field("original_count", &self.original_count())
            .field("retained_count", &self.retained_count())
            .field("discarded_count", &self.discarded_count())
            .field("padding_count", &self.padding_count())
            .field("truncated", &self.is_truncated())
            .field("segment_count", &self.segment_count())
            .field("seam_index", &self.seam_index())
            .field("valid_window_count", &self.valid_window_count())
            .field("invalid_window_count", &self.invalid_window_count())
            .finish()
    }
}

// ================================================================
// Public mask construction interface
// ================================================================

/// Constructs a canonical positional sequence layout.
#[must_use]
pub const fn build_sequence_layout(original_count: usize) -> SequenceLayout {
    SequenceLayout::new(original_count)
}

/// Materializes a canonical Boolean token mask.
#[must_use]
pub fn build_token_mask(original_count: usize) -> TokenMask {
    SequenceLayout::new(original_count).token_mask()
}

/// Materializes a canonical binary token mask.
#[must_use]
pub fn build_binary_token_mask(original_count: usize) -> BinaryTokenMask {
    SequenceLayout::new(original_count).binary_token_mask()
}

/// Materializes a canonical Boolean convolution window mask.
#[must_use]
pub fn build_window_mask(original_count: usize) -> WindowMask {
    SequenceLayout::new(original_count).window_mask()
}

/// Materializes a canonical binary convolution window mask.
#[must_use]
pub fn build_binary_window_mask(original_count: usize) -> BinaryWindowMask {
    SequenceLayout::new(original_count).binary_window_mask()
}

/// Materializes a canonical segment identifier array.
#[must_use]
pub fn build_segment_mask(original_count: usize) -> SegmentMask {
    SequenceLayout::new(original_count).segment_mask()
}

// ================================================================
// Compile-time representation invariants
// ================================================================

const _: () = {
    assert!(SEQUENCE_LENGTH == 1024);

    assert!(CNN_KERNEL_WIDTH == 3);

    assert!(CNN_WINDOW_COUNT == 1022);

    assert!(CNN_WINDOW_COUNT == SEQUENCE_LENGTH - CNN_KERNEL_WIDTH + 1);

    assert!(TRUNCATION_PREFIX_LENGTH == 512);

    assert!(TRUNCATION_SUFFIX_LENGTH == 512);

    assert!(
        TRUNCATION_PREFIX_LENGTH + TRUNCATION_SUFFIX_LENGTH == SEQUENCE_LENGTH
    );

    assert!(TRUNCATION_SEAM_INDEX == TRUNCATION_PREFIX_LENGTH);

    assert!(CNN_FIRST_SEAM_WINDOW == 510);

    assert!(CNN_LAST_SEAM_WINDOW == 511);

    assert!(CNN_SEAM_WINDOW_COUNT == 2);

    assert!(CNN_SEAM_WINDOW_COUNT == CNN_KERNEL_WIDTH - 1);

    assert!(
        CNN_LAST_SEAM_WINDOW - CNN_FIRST_SEAM_WINDOW + 1
            == CNN_SEAM_WINDOW_COUNT
    );

    assert!(core::mem::size_of::<SequenceLayout>() == SEQUENCE_LAYOUT_BYTES);

    assert!(
        core::mem::align_of::<SequenceLayout>()
            == core::mem::align_of::<usize>()
    );

    assert!(core::mem::size_of::<SequenceSegment>() == 1);

    assert!(
        core::mem::size_of::<BinaryTokenMask>() == TOKEN_MASK_PAYLOAD_BYTES
    );

    assert!(
        core::mem::size_of::<BinaryWindowMask>() == WINDOW_MASK_PAYLOAD_BYTES
    );

    assert!(core::mem::size_of::<SegmentMask>() == SEGMENT_MASK_PAYLOAD_BYTES);
};

// ================================================================
// Unit tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ------------------------------------------------------------
    // Independent analytical reference
    // ------------------------------------------------------------

    const BOUNDARY_COUNTS: [usize; 16] = [
        0,
        1,
        2,
        3,
        4,
        510,
        511,
        512,
        513,
        1021,
        1022,
        1023,
        1024,
        1025,
        2048,
        usize::MAX,
    ];

    fn reference_original_index(count: usize, index: usize) -> Option<usize> {
        if index >= 1024 {
            return None;
        }

        if count <= 1024 {
            return if index < count { Some(index) } else { None };
        }

        if index < 512 {
            Some(index)
        } else {
            Some(count - (1024 - index))
        }
    }

    fn reference_window_status(count: usize, start: usize) -> WindowStatus {
        if start >= 1022 {
            return WindowStatus::OutOfBounds;
        }

        let Some(first) = reference_original_index(count, start) else {
            return WindowStatus::ContainsPadding;
        };

        let Some(second) = reference_original_index(count, start + 1) else {
            return WindowStatus::ContainsPadding;
        };

        let Some(third) = reference_original_index(count, start + 2) else {
            return WindowStatus::ContainsPadding;
        };

        if second - first == 1 && third - second == 1 {
            WindowStatus::Valid
        } else {
            WindowStatus::CrossesTruncationSeam
        }
    }

    fn assert_layout_matches_reference(count: usize) {
        let layout = SequenceLayout::new(count);

        for index in 0..1024 {
            let expected = reference_original_index(count, index);

            assert_eq!(
                layout.original_index(index),
                expected,
                "original count {count}, index {index}",
            );

            assert_eq!(layout.is_token_valid(index), expected.is_some(),);

            if let Some(original) = expected {
                assert_eq!(layout.encoded_index(original), Some(index),);
            }
        }

        let mut valid = 0;
        let mut padding = 0;
        let mut seam = 0;

        for start in 0..1022 {
            let expected = reference_window_status(count, start);

            assert_eq!(
                layout.window_status(start),
                expected,
                "original count {count}, window {start}",
            );

            match expected {
                WindowStatus::Valid => valid += 1,
                WindowStatus::ContainsPadding => padding += 1,
                WindowStatus::CrossesTruncationSeam => seam += 1,
                WindowStatus::OutOfBounds => {
                    panic!("reference returned invalid domain");
                }
            }
        }

        assert_eq!(layout.valid_window_count(), valid);
        assert_eq!(layout.padding_window_count(), padding);
        assert_eq!(layout.seam_window_count(), seam);
    }

    // ------------------------------------------------------------
    // Layout construction and native memory
    // ------------------------------------------------------------

    #[test]
    fn construction_preserves_original_count() {
        for count in BOUNDARY_COUNTS {
            assert_eq!(SequenceLayout::new(count).original_count(), count,);
        }
    }

    #[test]
    fn empty_layout_has_zero_original_tokens() {
        let layout = SequenceLayout::empty();

        assert_eq!(layout.original_count(), 0);
        assert!(layout.is_empty());
    }

    #[test]
    fn default_layout_is_empty() {
        assert_eq!(SequenceLayout::default(), SequenceLayout::empty(),);
    }

    #[test]
    fn unsigned_conversion_preserves_original_count() {
        let layout = SequenceLayout::from(2048);

        assert_eq!(layout.original_count(), 2048);
    }

    #[test]
    fn layout_supports_compile_time_construction() {
        const LAYOUT: SequenceLayout = SequenceLayout::new(1025);

        const {
            assert!(LAYOUT.is_truncated());
            assert!(LAYOUT.original_count() == 1025);
            assert!(LAYOUT.retained_count() == 1024);
            assert!(LAYOUT.discarded_count() == 1);
            assert!(LAYOUT.padding_count() == 0);
            assert!(LAYOUT.segment_count() == 2);
            assert!(LAYOUT.valid_window_count() == 1020);
        }
    }

    #[test]
    fn native_layout_contains_only_one_usize() {
        assert_eq!(
            core::mem::size_of::<SequenceLayout>(),
            core::mem::size_of::<usize>(),
        );
    }

    #[test]
    fn reported_native_layout_size_is_exact() {
        let layout = SequenceLayout::new(1025);

        assert_eq!(
            layout.native_payload_bytes(),
            core::mem::size_of::<SequenceLayout>(),
        );
    }

    #[test]
    fn layout_preserves_usize_alignment() {
        assert_eq!(
            core::mem::align_of::<SequenceLayout>(),
            core::mem::align_of::<usize>(),
        );
    }

    #[test]
    fn layout_supports_copy_send_and_sync() {
        fn assert_traits<T: Copy + Send + Sync>() {}

        assert_traits::<SequenceLayout>();
        assert_traits::<SequenceSegment>();
        assert_traits::<WindowStatus>();
    }

    // ------------------------------------------------------------
    // Canonical metadata
    // ------------------------------------------------------------

    #[test]
    fn encoded_length_is_always_fixed() {
        for count in BOUNDARY_COUNTS {
            assert_eq!(SequenceLayout::new(count).encoded_len(), 1024,);
        }
    }

    #[test]
    fn empty_layout_is_entirely_padding() {
        let layout = SequenceLayout::empty();

        assert_eq!(layout.retained_count(), 0);
        assert_eq!(layout.padding_count(), 1024);
        assert_eq!(layout.discarded_count(), 0);
        assert_eq!(layout.segment_count(), 0);
        assert!(!layout.has_tokens());
        assert!(layout.has_padding());
    }

    #[test]
    fn short_layout_has_expected_padding() {
        let layout = SequenceLayout::new(5);

        assert_eq!(layout.retained_count(), 5);
        assert_eq!(layout.padding_count(), 1019);
        assert_eq!(layout.discarded_count(), 0);
        assert_eq!(layout.segment_count(), 1);
    }

    #[test]
    fn exactly_full_layout_is_not_truncated() {
        let layout = SequenceLayout::new(1024);

        assert!(layout.is_full());
        assert!(!layout.is_truncated());
        assert!(!layout.has_padding());

        assert_eq!(layout.segment_count(), 1);
        assert_eq!(layout.seam_index(), None);
    }

    #[test]
    fn first_oversized_layout_is_truncated() {
        let layout = SequenceLayout::new(1025);

        assert!(layout.is_full());
        assert!(layout.is_truncated());
        assert!(!layout.has_padding());

        assert_eq!(layout.retained_count(), 1024);
        assert_eq!(layout.discarded_count(), 1);
        assert_eq!(layout.segment_count(), 2);
    }

    #[test]
    fn maximum_original_count_is_supported() {
        let layout = SequenceLayout::new(usize::MAX);

        assert_eq!(layout.retained_count(), 1024);

        assert_eq!(layout.discarded_count(), usize::MAX - 1024,);

        assert_eq!(layout.padding_count(), 0);
        assert_eq!(layout.segment_count(), 2);
    }

    #[test]
    fn retained_and_padding_counts_fill_encoded_domain() {
        for count in 0..=4096 {
            let layout = SequenceLayout::new(count);

            assert_eq!(layout.retained_count() + layout.padding_count(), 1024,);
        }
    }

    #[test]
    fn retained_and_discarded_counts_preserve_original_count() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert_eq!(
                layout.retained_count() + layout.discarded_count(),
                count,
            );
        }
    }

    #[test]
    fn segment_cardinality_matches_independent_policy() {
        for count in 0..=4096 {
            let expected = match count {
                0 => 0,
                1..=1024 => 1,
                _ => 2,
            };

            assert_eq!(SequenceLayout::new(count).segment_count(), expected,);
        }
    }

    // ------------------------------------------------------------
    // Retained and discarded ranges
    // ------------------------------------------------------------

    #[test]
    fn empty_retained_range_is_empty() {
        assert_eq!(SequenceLayout::empty().retained_range(), 0..0,);
    }

    #[test]
    fn empty_padding_range_covers_encoded_domain() {
        assert_eq!(SequenceLayout::empty().padding_range(), 0..1024,);
    }

    #[test]
    fn short_retained_range_is_canonical() {
        let layout = SequenceLayout::new(300);

        assert_eq!(layout.retained_range(), 0..300);
        assert_eq!(layout.padding_range(), 300..1024);
    }

    #[test]
    fn full_retained_range_covers_encoded_domain() {
        let layout = SequenceLayout::new(1024);

        assert_eq!(layout.retained_range(), 0..1024);
        assert_eq!(layout.padding_range(), 1024..1024);
    }

    #[test]
    fn truncated_segments_have_equal_encoded_lengths() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.first_segment_range(), 0..512);

        assert_eq!(layout.second_segment_range(), Some(512..1024),);
    }

    #[test]
    fn untruncated_sequence_has_no_second_segment() {
        for count in 0..=1024 {
            let layout = SequenceLayout::new(count);

            assert_eq!(layout.second_segment_range(), None);
            assert_eq!(layout.original_suffix_range(), None);
        }
    }

    #[test]
    fn first_segment_matches_untruncated_retained_range() {
        for count in 0..=1024 {
            let layout = SequenceLayout::new(count);

            assert_eq!(layout.first_segment_range(), 0..count,);
        }
    }

    #[test]
    fn truncated_original_prefix_is_canonical() {
        let layout = SequenceLayout::new(3000);

        assert_eq!(layout.original_prefix_range(), 0..512,);
    }

    #[test]
    fn truncated_original_suffix_is_canonical() {
        let layout = SequenceLayout::new(3000);

        assert_eq!(layout.original_suffix_range(), Some(2488..3000),);
    }

    #[test]
    fn discarded_middle_range_is_canonical() {
        let layout = SequenceLayout::new(3000);

        assert_eq!(layout.discarded_range(), 512..2488,);
    }

    #[test]
    fn first_truncation_discards_exactly_one_token() {
        let layout = SequenceLayout::new(1025);

        assert_eq!(layout.discarded_range(), 512..513,);
    }

    #[test]
    fn untruncated_discarded_range_is_empty() {
        for count in 0..=1024 {
            let layout = SequenceLayout::new(count);

            assert_eq!(layout.discarded_range(), count..count,);
        }
    }

    #[test]
    fn original_ranges_preserve_complete_cardinality() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            let prefix = layout.original_prefix_range().len();

            let suffix = layout
                .original_suffix_range()
                .map_or(0, |range| range.len());

            let discarded = layout.discarded_range().len();

            assert_eq!(prefix + suffix + discarded, count,);
        }
    }

    // ------------------------------------------------------------
    // Token validity
    // ------------------------------------------------------------

    #[test]
    fn every_empty_sequence_position_is_padding() {
        let layout = SequenceLayout::empty();

        for index in 0..1024 {
            assert!(!layout.is_token_valid(index));
            assert!(layout.is_padding_position(index));
        }
    }

    #[test]
    fn short_sequence_token_boundary_is_exact() {
        let layout = SequenceLayout::new(5);

        assert!(layout.is_token_valid(4));
        assert!(!layout.is_token_valid(5));

        assert!(!layout.is_padding_position(4));
        assert!(layout.is_padding_position(5));
    }

    #[test]
    fn exactly_full_sequence_has_no_invalid_token_positions() {
        let layout = SequenceLayout::new(1024);

        assert!((0..1024).all(|index| layout.is_token_valid(index)));
    }

    #[test]
    fn truncated_sequence_retains_all_encoded_positions() {
        let layout = SequenceLayout::new(2000);

        assert!((0..1024).all(|index| layout.is_token_valid(index)));
    }

    #[test]
    fn out_of_range_token_positions_are_not_valid() {
        let layout = SequenceLayout::new(2000);

        for index in [1024, 1025, usize::MAX] {
            assert!(!layout.contains_position(index));
            assert!(!layout.is_token_valid(index));
            assert!(!layout.is_padding_position(index));

            assert_eq!(layout.token_validity(index), None,);
        }
    }

    #[test]
    fn token_validity_distinguishes_padding_from_bounds() {
        let layout = SequenceLayout::new(3);

        assert_eq!(layout.token_validity(2), Some(true));
        assert_eq!(layout.token_validity(3), Some(false));
        assert_eq!(layout.token_validity(1024), None);
    }

    #[test]
    fn retained_and_padding_positions_are_exclusive() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            for index in 0..1024 {
                assert_ne!(
                    layout.is_token_valid(index),
                    layout.is_padding_position(index),
                );
            }
        }
    }

    // ------------------------------------------------------------
    // Segment identifiers
    // ------------------------------------------------------------

    #[test]
    fn segment_identifiers_are_canonical() {
        assert_eq!(SequenceSegment::Padding.id(), 0);
        assert_eq!(SequenceSegment::First.id(), 1);
        assert_eq!(SequenceSegment::Second.id(), 2);
    }

    #[test]
    fn every_possible_segment_identifier_is_classified() {
        for id in u8::MIN..=u8::MAX {
            let expected = match id {
                0 => Some(SequenceSegment::Padding),
                1 => Some(SequenceSegment::First),
                2 => Some(SequenceSegment::Second),
                _ => None,
            };

            assert_eq!(SequenceSegment::from_id(id), expected,);
        }
    }

    #[test]
    fn segment_identifiers_round_trip() {
        for segment in [
            SequenceSegment::Padding,
            SequenceSegment::First,
            SequenceSegment::Second,
        ] {
            assert_eq!(SequenceSegment::from_id(segment.id()), Some(segment),);
        }
    }

    #[test]
    fn segment_conversion_preserves_identifier() {
        let id: SegmentId = SequenceSegment::Second.into();

        assert_eq!(id, 2);
    }

    #[test]
    fn padding_segment_is_not_real() {
        assert!(SequenceSegment::Padding.is_padding());

        assert!(!SequenceSegment::Padding.is_real());
    }

    #[test]
    fn retained_segments_are_real() {
        assert!(SequenceSegment::First.is_real());

        assert!(SequenceSegment::Second.is_real());
    }

    #[test]
    fn segment_display_matches_canonical_name() {
        for segment in [
            SequenceSegment::Padding,
            SequenceSegment::First,
            SequenceSegment::Second,
        ] {
            assert_eq!(segment.to_string(), segment.name(),);
        }
    }

    #[test]
    fn untruncated_tokens_belong_to_first_segment() {
        let layout = SequenceLayout::new(100);

        for index in 0..100 {
            assert_eq!(layout.segment(index), Some(SequenceSegment::First),);
        }
    }

    #[test]
    fn right_padding_uses_padding_segment() {
        let layout = SequenceLayout::new(100);

        for index in 100..1024 {
            assert_eq!(layout.segment(index), Some(SequenceSegment::Padding),);
        }
    }

    #[test]
    fn truncated_prefix_uses_first_segment() {
        let layout = SequenceLayout::new(2000);

        for index in 0..512 {
            assert_eq!(layout.segment(index), Some(SequenceSegment::First),);
        }
    }

    #[test]
    fn truncated_suffix_uses_second_segment() {
        let layout = SequenceLayout::new(2000);

        for index in 512..1024 {
            assert_eq!(layout.segment(index), Some(SequenceSegment::Second),);
        }
    }

    #[test]
    fn exactly_full_sequence_has_no_artificial_segment_boundary() {
        let layout = SequenceLayout::new(1024);

        assert_eq!(layout.segment(511), Some(SequenceSegment::First),);

        assert_eq!(layout.segment(512), Some(SequenceSegment::First),);
    }

    #[test]
    fn out_of_range_positions_have_no_segment() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.segment(1024), None);
        assert_eq!(layout.segment(usize::MAX), None);

        assert_eq!(layout.segment_id(1024), None);
    }

    // ------------------------------------------------------------
    // Original index mapping
    // ------------------------------------------------------------

    #[test]
    fn untruncated_original_indices_are_unchanged() {
        let layout = SequenceLayout::new(1024);

        for index in 0..1024 {
            assert_eq!(layout.original_index(index), Some(index),);
        }
    }

    #[test]
    fn padding_positions_have_no_original_index() {
        let layout = SequenceLayout::new(10);

        for index in 10..1024 {
            assert_eq!(layout.original_index(index), None,);
        }
    }

    #[test]
    fn first_truncated_position_mapping_is_exact() {
        let layout = SequenceLayout::new(1025);

        assert_eq!(layout.original_index(511), Some(511));
        assert_eq!(layout.original_index(512), Some(513));

        assert_eq!(layout.original_index(1023), Some(1024),);
    }

    #[test]
    fn large_truncated_position_mapping_is_exact() {
        let layout = SequenceLayout::new(65_536);

        assert_eq!(layout.original_index(511), Some(511));

        assert_eq!(layout.original_index(512), Some(65_024),);

        assert_eq!(layout.original_index(1023), Some(65_535),);
    }

    #[test]
    fn discarded_original_positions_have_no_encoded_index() {
        let layout = SequenceLayout::new(2000);

        for original in 512..1488 {
            assert_eq!(layout.encoded_index(original), None,);
        }
    }

    #[test]
    fn retained_suffix_maps_back_to_encoded_domain() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.encoded_index(1488), Some(512));
        assert_eq!(layout.encoded_index(1999), Some(1023));
    }

    #[test]
    fn original_indices_outside_source_are_rejected() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.encoded_index(2000), None);

        assert_eq!(layout.encoded_index(usize::MAX), None,);
    }

    #[test]
    fn encoded_indices_outside_sequence_are_rejected() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.original_index(1024), None);

        assert_eq!(layout.original_index(usize::MAX), None,);
    }

    #[test]
    fn retained_index_mapping_is_bidirectional() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            for index in layout.valid_token_indices() {
                let original = layout.original_index(index).unwrap();

                assert_eq!(layout.encoded_index(original), Some(index),);
            }
        }
    }

    #[test]
    fn original_mapping_matches_independent_reference() {
        for count in 0..=4096 {
            let layout = SequenceLayout::new(count);

            for index in 0..1024 {
                assert_eq!(
                    layout.original_index(index),
                    reference_original_index(count, index),
                );
            }
        }
    }

    #[test]
    fn maximum_count_original_mapping_does_not_overflow() {
        let layout = SequenceLayout::new(usize::MAX);

        assert_eq!(layout.original_index(1023), Some(usize::MAX - 1),);

        assert_eq!(layout.encoded_index(usize::MAX - 1), Some(1023),);
    }

    // ------------------------------------------------------------
    // Convolution window status
    // ------------------------------------------------------------

    #[test]
    fn valid_window_has_canonical_binary_value() {
        assert!(WindowStatus::Valid.is_valid());

        assert_eq!(WindowStatus::Valid.mask_value(), 1,);
    }

    #[test]
    fn invalid_windows_have_zero_binary_value() {
        for status in [
            WindowStatus::ContainsPadding,
            WindowStatus::CrossesTruncationSeam,
            WindowStatus::OutOfBounds,
        ] {
            assert!(status.is_invalid());
            assert_eq!(status.mask_value(), 0);
        }
    }

    #[test]
    fn window_status_predicates_are_exclusive() {
        for status in [
            WindowStatus::Valid,
            WindowStatus::ContainsPadding,
            WindowStatus::CrossesTruncationSeam,
            WindowStatus::OutOfBounds,
        ] {
            let predicates = [
                status.is_valid(),
                status.contains_padding(),
                status.crosses_seam(),
                status.is_out_of_bounds(),
            ];

            assert_eq!(
                predicates.into_iter().filter(|value| *value).count(),
                1,
            );
        }
    }

    #[test]
    fn window_status_display_matches_canonical_name() {
        for status in [
            WindowStatus::Valid,
            WindowStatus::ContainsPadding,
            WindowStatus::CrossesTruncationSeam,
            WindowStatus::OutOfBounds,
        ] {
            assert_eq!(status.to_string(), status.name(),);
        }
    }

    #[test]
    fn empty_sequence_has_no_valid_windows() {
        let layout = SequenceLayout::empty();

        assert_eq!(layout.valid_window_count(), 0);

        assert_eq!(layout.padding_window_count(), 1022,);

        assert!(!layout.has_valid_windows());
    }

    #[test]
    fn one_token_sequence_has_no_valid_windows() {
        let layout = SequenceLayout::new(1);

        assert_eq!(layout.valid_window_count(), 0);
    }

    #[test]
    fn two_token_sequence_has_no_valid_windows() {
        let layout = SequenceLayout::new(2);

        assert_eq!(layout.valid_window_count(), 0);
    }

    #[test]
    fn three_token_sequence_has_one_valid_window() {
        let layout = SequenceLayout::new(3);

        assert_eq!(layout.valid_window_count(), 1);

        assert_eq!(layout.window_status(0), WindowStatus::Valid,);

        assert_eq!(layout.window_status(1), WindowStatus::ContainsPadding,);
    }

    #[test]
    fn short_sequence_window_boundary_is_exact() {
        let layout = SequenceLayout::new(5);

        assert_eq!(layout.valid_window_count(), 3);

        assert!(layout.is_window_valid(2));
        assert!(!layout.is_window_valid(3));
    }

    #[test]
    fn sequence_with_one_padding_token_excludes_last_window() {
        let layout = SequenceLayout::new(1023);

        assert_eq!(layout.valid_window_count(), 1021);

        assert_eq!(layout.window_status(1020), WindowStatus::Valid,);

        assert_eq!(layout.window_status(1021), WindowStatus::ContainsPadding,);
    }

    #[test]
    fn exactly_full_sequence_has_all_valid_windows() {
        let layout = SequenceLayout::new(1024);

        assert_eq!(layout.valid_window_count(), 1022);

        assert!(layout.all_windows_valid());
        assert_eq!(layout.invalid_window_count(), 0);
    }

    #[test]
    fn truncated_sequence_excludes_exactly_two_windows() {
        let layout = SequenceLayout::new(1025);

        assert_eq!(layout.valid_window_count(), 1020);
        assert_eq!(layout.invalid_window_count(), 2);
        assert_eq!(layout.seam_window_count(), 2);
        assert_eq!(layout.padding_window_count(), 0);
    }

    #[test]
    fn first_artificial_seam_window_is_invalid() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(
            layout.window_status(510),
            WindowStatus::CrossesTruncationSeam,
        );
    }

    #[test]
    fn second_artificial_seam_window_is_invalid() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(
            layout.window_status(511),
            WindowStatus::CrossesTruncationSeam,
        );
    }

    #[test]
    fn window_before_truncation_seam_remains_valid() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.window_status(509), WindowStatus::Valid,);
    }

    #[test]
    fn window_after_truncation_seam_remains_valid() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.window_status(512), WindowStatus::Valid,);
    }

    #[test]
    fn full_untruncated_sequence_has_valid_seam_positions() {
        let layout = SequenceLayout::new(1024);

        assert!(layout.is_window_valid(510));
        assert!(layout.is_window_valid(511));

        assert_eq!(layout.seam_window_count(), 0);
    }

    #[test]
    fn truncation_seam_range_is_exact() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.seam_index(), Some(512));

        assert_eq!(layout.seam_window_range(), Some(510..512),);
    }

    #[test]
    fn untruncated_layout_has_no_seam_window_range() {
        let layout = SequenceLayout::new(1024);

        assert_eq!(layout.seam_window_range(), None);
    }

    #[test]
    fn invalid_window_bounds_do_not_overflow() {
        let layout = SequenceLayout::new(usize::MAX);

        for start in [1022, 1023, 1024, usize::MAX] {
            assert_eq!(layout.window_status(start), WindowStatus::OutOfBounds,);

            assert_eq!(layout.window_validity(start), None,);

            assert_eq!(layout.window_range(start), None,);
        }
    }

    #[test]
    fn checked_window_status_accepts_canonical_indices() {
        let layout = SequenceLayout::new(1025);

        for index in 0..1022 {
            assert_eq!(
                layout.try_window_status(index).unwrap(),
                layout.window_status(index),
            );
        }
    }

    #[test]
    fn checked_window_status_rejects_invalid_indices() {
        let layout = SequenceLayout::new(1025);

        for index in [1022, 1024, usize::MAX] {
            let error = layout.try_window_status(index).unwrap_err();

            assert_eq!(error.code(), crate::error::INVALID_WINDOW_INDEX_CODE,);
        }
    }

    // ------------------------------------------------------------
    // Independent convolution verification
    // ------------------------------------------------------------

    #[test]
    fn boundary_layouts_match_independent_reference() {
        for count in BOUNDARY_COUNTS {
            assert_layout_matches_reference(count);
        }
    }

    #[test]
    fn every_window_matches_original_source_contiguity() {
        for count in 0..=2048 {
            assert_layout_matches_reference(count);
        }
    }

    #[test]
    fn window_counts_match_analytical_boundary_fixture() {
        let fixtures = [
            (0, 0),
            (1, 0),
            (2, 0),
            (3, 1),
            (511, 509),
            (512, 510),
            (513, 511),
            (1023, 1021),
            (1024, 1022),
            (1025, 1020),
            (2000, 1020),
            (usize::MAX, 1020),
        ];

        for (count, expected) in fixtures {
            assert_eq!(
                SequenceLayout::new(count).valid_window_count(),
                expected,
            );
        }
    }

    #[test]
    fn valid_and_invalid_window_counts_partition_domain() {
        for count in 0..=4096 {
            let layout = SequenceLayout::new(count);

            assert_eq!(
                layout.valid_window_count() + layout.invalid_window_count(),
                1022,
            );
        }
    }

    #[test]
    fn invalid_window_causes_partition_invalid_domain() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert_eq!(
                layout.padding_window_count() + layout.seam_window_count(),
                layout.invalid_window_count(),
            );
        }
    }

    // ------------------------------------------------------------
    // Convolution window ranges
    // ------------------------------------------------------------

    #[test]
    fn first_window_range_is_canonical() {
        let layout = SequenceLayout::new(1024);

        assert_eq!(layout.window_range(0), Some(0..3),);
    }

    #[test]
    fn last_window_range_is_canonical() {
        let layout = SequenceLayout::new(1024);

        assert_eq!(layout.window_range(1021), Some(1021..1024),);
    }

    #[test]
    fn invalid_window_range_preserves_encoded_geometry() {
        let layout = SequenceLayout::new(1);

        assert_eq!(layout.window_range(0), Some(0..3),);

        assert_eq!(layout.valid_window_range(0), None,);
    }

    #[test]
    fn valid_window_ranges_have_canonical_width() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            for range in layout.valid_window_ranges() {
                assert_eq!(range.len(), 3);
                assert!(range.end <= 1024);
            }
        }
    }

    #[test]
    fn prefix_window_preserves_original_geometry() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.original_window_range(509), Some(509..512),);
    }

    #[test]
    fn suffix_window_maps_to_original_source_geometry() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.original_window_range(512), Some(1488..1491),);
    }

    #[test]
    fn artificial_seam_has_no_original_contiguous_range() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.original_window_range(510), None,);

        assert_eq!(layout.original_window_range(511), None,);
    }

    #[test]
    fn padding_windows_have_no_original_contiguous_range() {
        let layout = SequenceLayout::new(5);

        assert_eq!(layout.original_window_range(3), None,);
    }

    #[test]
    fn maximum_count_window_range_does_not_overflow() {
        let layout = SequenceLayout::new(usize::MAX);

        assert_eq!(
            layout.original_window_range(1021),
            Some(usize::MAX - 3..usize::MAX),
        );
    }

    // ------------------------------------------------------------
    // Token iteration
    // ------------------------------------------------------------

    #[test]
    fn valid_token_iterator_has_exact_cardinality() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert_eq!(
                layout.valid_token_indices().len(),
                layout.retained_count(),
            );
        }
    }

    #[test]
    fn padding_iterator_has_exact_cardinality() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert_eq!(layout.padding_indices().len(), layout.padding_count(),);
        }
    }

    #[test]
    fn original_iterator_skips_discarded_middle() {
        let layout = SequenceLayout::new(2000);

        let expected = (0..512).chain(1488..2000);

        assert!(layout.original_indices().eq(expected));
    }

    #[test]
    fn original_iterator_preserves_exact_cardinality() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert_eq!(
                layout.original_indices().len(),
                layout.retained_count(),
            );
        }
    }

    #[test]
    fn original_iterator_supports_reverse_traversal() {
        let layout = SequenceLayout::new(2000);

        let expected = (1488..2000).rev().chain((0..512).rev());

        assert!(layout.original_indices().rev().eq(expected));
    }

    #[test]
    fn original_iterator_supports_maximum_count() {
        let layout = SequenceLayout::new(usize::MAX);

        let mut iterator = layout.original_indices();

        assert_eq!(iterator.next_back(), Some(usize::MAX - 1),);
    }

    #[test]
    fn token_mask_iterator_has_exact_cardinality() {
        let layout = SequenceLayout::new(5);

        let mut iterator = layout.token_mask_iter();

        assert_eq!(iterator.len(), 1024);
        assert_eq!(iterator.next(), Some(true));
        assert_eq!(iterator.next_back(), Some(false));
        assert_eq!(iterator.len(), 1022);
    }

    #[test]
    fn empty_token_mask_iterator_produces_only_false() {
        assert!(
            SequenceLayout::empty()
                .token_mask_iter()
                .all(|value| !value)
        );
    }

    // ------------------------------------------------------------
    // Convolution window iteration
    // ------------------------------------------------------------

    #[test]
    fn all_window_iterator_preserves_domain() {
        let layout = SequenceLayout::new(1025);

        assert!(layout.window_indices().eq(0..1022));
    }

    #[test]
    fn valid_window_iterator_is_empty_for_short_sequences() {
        for count in 0..3 {
            let layout = SequenceLayout::new(count);

            assert_eq!(layout.valid_window_indices().next(), None,);
        }
    }

    #[test]
    fn valid_window_iterator_preserves_untruncated_order() {
        let layout = SequenceLayout::new(100);

        assert!(layout.valid_window_indices().eq(0..98));
    }

    #[test]
    fn valid_window_iterator_skips_seam_directly() {
        let layout = SequenceLayout::new(2000);

        let expected = (0..510).chain(512..1022);

        assert!(layout.valid_window_indices().eq(expected));
    }

    #[test]
    fn valid_window_iterator_has_exact_cardinality() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert_eq!(
                layout.valid_window_indices().len(),
                layout.valid_window_count(),
            );
        }
    }

    #[test]
    fn valid_window_iterator_supports_reverse_traversal() {
        let layout = SequenceLayout::new(2000);

        let expected = (512..1022).rev().chain((0..510).rev());

        assert!(layout.valid_window_indices().rev().eq(expected));
    }

    #[test]
    fn mixed_direction_iteration_preserves_cardinality() {
        let layout = SequenceLayout::new(2000);

        let mut iterator = layout.valid_window_indices();

        assert_eq!(iterator.len(), 1020);

        assert_eq!(iterator.next(), Some(0));

        assert_eq!(iterator.next_back(), Some(1021));

        assert_eq!(iterator.len(), 1018);
    }

    #[test]
    fn valid_window_iterator_matches_direct_classification() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            let expected = (0..1022).filter(|&index| {
                reference_window_status(count, index) == WindowStatus::Valid
            });

            assert!(layout.valid_window_indices().eq(expected));
        }
    }

    #[test]
    fn invalid_window_iterator_preserves_padding_order() {
        let layout = SequenceLayout::new(5);

        assert!(layout.invalid_window_indices().eq(3..1022));
    }

    #[test]
    fn invalid_window_iterator_returns_exact_seam_positions() {
        let layout = SequenceLayout::new(2000);

        assert!(layout.invalid_window_indices().eq([510, 511]));
    }

    #[test]
    fn invalid_window_iterator_is_empty_for_full_sequence() {
        let layout = SequenceLayout::new(1024);

        assert_eq!(layout.invalid_window_indices().next(), None,);
    }

    #[test]
    fn window_status_iterator_has_exact_cardinality() {
        let layout = SequenceLayout::new(2000);

        assert_eq!(layout.window_status_iter().len(), 1022,);
    }

    #[test]
    fn window_iterators_are_fused() {
        let layout = SequenceLayout::new(3);

        let mut iterator = layout.valid_window_indices();

        assert_eq!(iterator.next(), Some(0));
        assert_eq!(iterator.next(), None);
        assert_eq!(iterator.next(), None);
        assert_eq!(iterator.next_back(), None);
    }

    // ------------------------------------------------------------
    // Explicit token mask materialization
    // ------------------------------------------------------------

    #[test]
    fn empty_token_mask_contains_only_invalid_positions() {
        let mask = build_token_mask(0);

        assert_eq!(mask, [false; 1024]);
    }

    #[test]
    fn exactly_full_token_mask_contains_only_valid_positions() {
        let mask = build_token_mask(1024);

        assert_eq!(mask, [true; 1024]);
    }

    #[test]
    fn truncated_token_mask_contains_no_padding_positions() {
        let mask = build_token_mask(2000);

        assert_eq!(mask, [true; 1024]);
    }

    #[test]
    fn short_token_mask_preserves_right_padding() {
        let mask = build_token_mask(5);

        assert_eq!(&mask[..5], &[true; 5]);

        assert_eq!(&mask[5..], &[false; 1019]);
    }

    #[test]
    fn binary_token_mask_uses_canonical_values() {
        let mask = build_binary_token_mask(5);

        assert_eq!(&mask[..5], &[1; 5]);

        assert_eq!(&mask[5..], &[0; 1019]);
    }

    #[test]
    fn token_mask_materialization_matches_iterator() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert!(layout.token_mask_iter().eq(layout.token_mask()));
        }
    }

    #[test]
    fn binary_token_mask_matches_boolean_mask() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert_eq!(
                layout.binary_token_mask(),
                layout.token_mask().map(u8::from),
            );
        }
    }

    // ------------------------------------------------------------
    // Explicit convolution mask materialization
    // ------------------------------------------------------------

    #[test]
    fn empty_window_mask_contains_only_invalid_windows() {
        assert_eq!(build_window_mask(0), [false; 1022],);
    }

    #[test]
    fn exactly_full_window_mask_contains_only_valid_windows() {
        assert_eq!(build_window_mask(1024), [true; 1022],);
    }

    #[test]
    fn truncated_window_mask_matches_independent_fixture() {
        let mut expected = [true; 1022];

        expected[510] = false;
        expected[511] = false;

        assert_eq!(build_window_mask(2000), expected,);
    }

    #[test]
    fn binary_truncated_mask_matches_independent_fixture() {
        let mut expected = [1; 1022];

        expected[510] = 0;
        expected[511] = 0;

        assert_eq!(build_binary_window_mask(2000), expected,);
    }

    #[test]
    fn short_window_mask_preserves_valid_prefix() {
        let mask = build_binary_window_mask(5);

        assert_eq!(&mask[..3], &[1; 3]);

        assert_eq!(&mask[3..], &[0; 1019]);
    }

    #[test]
    fn binary_window_mask_matches_boolean_mask() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert_eq!(
                layout.binary_window_mask(),
                layout.window_mask().map(u8::from),
            );
        }
    }

    #[test]
    fn materialized_window_mask_matches_iterator() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert!(layout.window_mask_iter().eq(layout.window_mask()));
        }
    }

    #[test]
    fn materialized_window_count_matches_metadata() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            let observed = layout
                .window_mask()
                .into_iter()
                .filter(|value| *value)
                .count();

            assert_eq!(observed, layout.valid_window_count(),);
        }
    }

    // ------------------------------------------------------------
    // Explicit segment mask materialization
    // ------------------------------------------------------------

    #[test]
    fn empty_segment_mask_contains_only_padding() {
        assert_eq!(build_segment_mask(0), [0; 1024],);
    }

    #[test]
    fn short_segment_mask_preserves_real_and_padding_positions() {
        let mask = build_segment_mask(5);

        assert_eq!(&mask[..5], &[1; 5]);

        assert_eq!(&mask[5..], &[0; 1019]);
    }

    #[test]
    fn exactly_full_segment_mask_contains_one_segment() {
        assert_eq!(build_segment_mask(1024), [1; 1024],);
    }

    #[test]
    fn truncated_segment_mask_contains_two_segments() {
        let mask = build_segment_mask(2000);

        assert_eq!(&mask[..512], &[1; 512]);

        assert_eq!(&mask[512..], &[2; 512]);
    }

    #[test]
    fn segment_mask_matches_iterator() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert!(layout.segment_mask_iter().eq(layout.segment_mask()));
        }
    }

    #[test]
    fn segment_mask_matches_individual_position_classification() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            for (index, id) in layout.segment_mask().into_iter().enumerate() {
                assert_eq!(layout.segment_id(index), Some(id),);
            }
        }
    }

    // ------------------------------------------------------------
    // External mask compatibility
    // ------------------------------------------------------------

    #[test]
    fn canonical_token_masks_are_accepted() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert!(layout.matches_token_mask(&layout.token_mask(),));

            assert!(
                layout.matches_binary_token_mask(&layout.binary_token_mask(),)
            );
        }
    }

    #[test]
    fn canonical_window_masks_are_accepted() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert!(layout.matches_window_mask(&layout.window_mask(),));

            assert!(
                layout
                    .matches_binary_window_mask(&layout.binary_window_mask(),)
            );
        }
    }

    #[test]
    fn canonical_segment_masks_are_accepted() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            assert!(layout.matches_segment_mask(&layout.segment_mask(),));
        }
    }

    #[test]
    fn incorrect_token_mask_dimensions_are_rejected() {
        let layout = SequenceLayout::new(5);

        assert!(!layout.matches_token_mask(&[]));

        assert!(!layout.matches_token_mask(&[false; 1023]));

        assert!(!layout.matches_token_mask(&[false; 1025]));
    }

    #[test]
    fn incorrect_window_mask_dimensions_are_rejected() {
        let layout = SequenceLayout::new(5);

        assert!(!layout.matches_window_mask(&[]));

        assert!(!layout.matches_window_mask(&[false; 1021]));

        assert!(!layout.matches_window_mask(&[false; 1023]));
    }

    #[test]
    fn incorrect_binary_mask_dimensions_are_rejected() {
        let layout = SequenceLayout::new(5);

        assert!(!layout.matches_binary_token_mask(&[0; 1023]));

        assert!(!layout.matches_binary_window_mask(&[0; 1023]));
    }

    #[test]
    fn incorrect_segment_mask_dimensions_are_rejected() {
        let layout = SequenceLayout::new(5);

        assert!(!layout.matches_segment_mask(&[0; 1023]));

        assert!(!layout.matches_segment_mask(&[0; 1025]));
    }

    #[test]
    fn every_single_token_mask_mutation_is_rejected() {
        let layout = SequenceLayout::new(513);

        let mut mask = layout.token_mask();

        for index in 0..1024 {
            mask[index] = !mask[index];

            assert!(!layout.matches_token_mask(&mask));

            mask[index] = !mask[index];
        }
    }

    #[test]
    fn every_single_window_mask_mutation_is_rejected() {
        let layout = SequenceLayout::new(2000);

        let mut mask = layout.window_mask();

        for index in 0..1022 {
            mask[index] = !mask[index];

            assert!(!layout.matches_window_mask(&mask));

            mask[index] = !mask[index];
        }
    }

    #[test]
    fn binary_token_mask_rejects_nonbinary_values() {
        let layout = SequenceLayout::new(513);

        let mut mask = layout.binary_token_mask();

        for value in 2..=255 {
            mask[0] = value;

            assert!(!layout.matches_binary_token_mask(&mask));
        }
    }

    #[test]
    fn binary_window_mask_rejects_nonbinary_values() {
        let layout = SequenceLayout::new(2000);

        let mut mask = layout.binary_window_mask();

        for value in 2..=255 {
            mask[510] = value;

            assert!(!layout.matches_binary_window_mask(&mask));
        }
    }

    #[test]
    fn external_mask_cannot_enable_artificial_seam() {
        let layout = SequenceLayout::new(2000);

        let mask = [true; 1022];

        assert!(!layout.matches_window_mask(&mask));
    }

    #[test]
    fn external_mask_cannot_disable_valid_full_windows() {
        let layout = SequenceLayout::new(1024);

        let mut mask = [true; 1022];

        mask[510] = false;
        mask[511] = false;

        assert!(!layout.matches_window_mask(&mask));
    }

    #[test]
    fn external_segment_mask_cannot_merge_truncated_segments() {
        let layout = SequenceLayout::new(2000);

        assert!(!layout.matches_segment_mask(&[1; 1024]));
    }

    #[test]
    fn external_segment_mask_cannot_invent_truncation() {
        let layout = SequenceLayout::new(1024);

        let mask = build_segment_mask(1025);

        assert!(!layout.matches_segment_mask(&mask));
    }

    // ------------------------------------------------------------
    // Public construction functions
    // ------------------------------------------------------------

    #[test]
    fn public_layout_constructor_matches_direct_constructor() {
        for count in BOUNDARY_COUNTS {
            assert_eq!(
                build_sequence_layout(count),
                SequenceLayout::new(count),
            );
        }
    }

    #[test]
    fn public_token_mask_constructor_matches_layout() {
        for count in BOUNDARY_COUNTS {
            assert_eq!(
                build_token_mask(count),
                SequenceLayout::new(count).token_mask(),
            );
        }
    }

    #[test]
    fn public_binary_token_constructor_matches_layout() {
        for count in BOUNDARY_COUNTS {
            assert_eq!(
                build_binary_token_mask(count),
                SequenceLayout::new(count).binary_token_mask(),
            );
        }
    }

    #[test]
    fn public_window_mask_constructor_matches_layout() {
        for count in BOUNDARY_COUNTS {
            assert_eq!(
                build_window_mask(count),
                SequenceLayout::new(count).window_mask(),
            );
        }
    }

    #[test]
    fn public_binary_window_constructor_matches_layout() {
        for count in BOUNDARY_COUNTS {
            assert_eq!(
                build_binary_window_mask(count),
                SequenceLayout::new(count).binary_window_mask(),
            );
        }
    }

    #[test]
    fn public_segment_mask_constructor_matches_layout() {
        for count in BOUNDARY_COUNTS {
            assert_eq!(
                build_segment_mask(count),
                SequenceLayout::new(count).segment_mask(),
            );
        }
    }

    // ------------------------------------------------------------
    // Cross-representation scientific invariants
    // ------------------------------------------------------------

    #[test]
    fn valid_windows_contain_only_real_positions() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            let token_mask = layout.token_mask();

            for range in layout.valid_window_ranges() {
                assert!(token_mask[range].iter().all(|value| *value));
            }
        }
    }

    #[test]
    fn valid_windows_never_cross_segment_boundaries() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            let segments = layout.segment_mask();

            for start in layout.valid_window_indices() {
                let first = segments[start];

                assert_ne!(first, 0);

                assert_eq!(segments[start + 1], first);
                assert_eq!(segments[start + 2], first);
            }
        }
    }

    #[test]
    fn segment_and_token_masks_agree() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            for (segment, valid) in
                layout.segment_mask_iter().zip(layout.token_mask_iter())
            {
                assert_eq!(segment != 0, valid);
            }
        }
    }

    #[test]
    fn segment_masks_independently_reconstruct_window_masks() {
        for count in BOUNDARY_COUNTS {
            let layout = SequenceLayout::new(count);

            let segments = layout.segment_mask();

            let expected: WindowMask = core::array::from_fn(|index| {
                let first = segments[index];

                first != 0
                    && first == segments[index + 1]
                    && first == segments[index + 2]
            });

            assert_eq!(layout.window_mask(), expected,);
        }
    }

    #[test]
    fn different_truncated_lengths_have_equal_positional_masks() {
        let first = SequenceLayout::new(1025);

        let second = SequenceLayout::new(65_536);

        assert_eq!(first.token_mask(), second.token_mask(),);

        assert_eq!(first.window_mask(), second.window_mask(),);

        assert_eq!(first.segment_mask(), second.segment_mask(),);

        assert_ne!(first.original_count(), second.original_count(),);
    }

    // ------------------------------------------------------------
    // Native mask payload sizes
    // ------------------------------------------------------------

    #[test]
    fn binary_token_mask_has_exact_byte_size() {
        assert_eq!(core::mem::size_of::<BinaryTokenMask>(), 1024,);
    }

    #[test]
    fn binary_window_mask_has_exact_byte_size() {
        assert_eq!(core::mem::size_of::<BinaryWindowMask>(), 1022,);
    }

    #[test]
    fn segment_mask_has_exact_byte_size() {
        assert_eq!(core::mem::size_of::<SegmentMask>(), 1024,);
    }

    #[test]
    fn materialized_masks_do_not_change_layout_storage() {
        let layout = SequenceLayout::new(2000);

        let _tokens = layout.token_mask();

        let _windows = layout.window_mask();

        let _segments = layout.segment_mask();

        assert_eq!(core::mem::size_of_val(&layout), SEQUENCE_LAYOUT_BYTES,);
    }

    // ------------------------------------------------------------
    // Diagnostic formatting and determinism
    // ------------------------------------------------------------

    #[test]
    fn repeated_mask_construction_is_deterministic() {
        let layout = SequenceLayout::new(2000);

        let expected = layout.binary_window_mask();

        for _ in 0..32 {
            assert_eq!(layout.binary_window_mask(), expected,);
        }
    }

    #[test]
    fn independent_threads_produce_equal_masks() {
        let layout = SequenceLayout::new(2000);

        std::thread::scope(|scope| {
            let first = scope.spawn(|| layout.binary_window_mask());

            let second = scope.spawn(|| layout.binary_window_mask());

            assert_eq!(first.join().unwrap(), second.join().unwrap(),);
        });
    }

    #[test]
    fn debug_reports_canonical_layout_metadata() {
        let layout = SequenceLayout::new(2000);

        let diagnostic = format!("{layout:?}");

        assert!(diagnostic.contains("SequenceLayout"));
        assert!(diagnostic.contains("original_count: 2000"));
        assert!(diagnostic.contains("retained_count: 1024"));
        assert!(diagnostic.contains("truncated: true"));

        assert!(diagnostic.contains("valid_window_count: 1020"));
    }
}
