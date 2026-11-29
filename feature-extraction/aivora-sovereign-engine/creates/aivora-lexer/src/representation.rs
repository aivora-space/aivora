//! Structured lexical representations for source-code analysis.
//!
//! Aivora AI - Sovereign Engine / Research Division
//!
//! This module defines the complete lexical representation produced
//! by the canonical Aivora source-code scanner.
//!
//! It combines contiguous token storage with line-boundary metadata
//! and indentation measurements, allowing multiple representation
//! views to share the same underlying token sequence.
//!
//! # Research Context
//!
//! The Aivora V2 experimental protocol evaluates both handcrafted
//! lexical features and learned token-sequence representations.
//!
//! The structures defined in this module establish a common lexical
//! contract between these independent experimental pipelines.
//!
//! Supported downstream applications include:
//!
//! - Raw and normalized token frequency analysis.
//! - Token bigram and trigram construction.
//! - Normalized source-code line comparison.
//! - Indentation distribution analysis.
//! - Source-size and token-count comparisons.
//! - Learned token-sequence encoding for Siamese inference.
//!
//! # Architectural Boundaries
//!
//! This module is responsible for representation storage, metadata,
//! structural invariants, and allocation-free representation access.
//!
//! It does not implement source-code scanning, grammatical validation,
//! mathematical similarity, vocabulary fitting, or model inference.
//!
//! # Memory Model
//!
//! Tokens are stored in a single contiguous vector. Each token borrows
//! its original lexical bytes from the source buffer.
//!
//! Line descriptors reference contiguous ranges of the token vector
//! instead of storing independent token collections.
//!
//! Raw and normalized projections are exposed through lazy iterators.
//!
//! # Representation Invariants
//!
//! A valid representation satisfies the following conditions:
//!
//! - Every recorded line contains at least one token.
//! - Line ranges are ordered and contiguous.
//! - Line ranges never overlap.
//! - Every stored token belongs to exactly one recorded line.
//! - Every line boundary lies within the token vector.
//! - Empty token sequences contain no recorded lines.
//!
//! These invariants are validated during representation construction.
//!
//! # Implementation Guarantees
//!
//! - No third-party dependencies.
//! - No unsafe code.
//! - No cloning of source bytes during construction.
//! - No additional allocations during representation access.
//! - Explicit ownership and borrowing semantics.
//! - Immutable representation storage after construction.

use std::error::Error;
use std::fmt;
use std::ops::Range;

use crate::token::{Token, TokenView};

/// Describes a nonempty line within a lexical token sequence.
///
/// A lexical line stores the boundaries of a contiguous token range
/// together with its indentation measurement.
///
/// It does not own tokens or source bytes.
///
/// # Representation
///
/// The token range follows Rust's half-open interval convention:
///
/// ```text
/// [start, end)
/// ```
///
/// The starting index is inclusive, and the ending index is exclusive.
///
/// # Indentation
///
/// Indentation is expressed in lexical indentation units assigned by
/// the scanner.
///
/// Under the Aivora V1 convention, spaces contribute one unit and tabs
/// contribute four units.
///
/// This type stores the measurement without interpreting or validating
/// Python indentation semantics.
///
/// # Line Semantics
///
/// A lexical line represents a nonempty tokenized line emitted by the
/// canonical scanner. It is not necessarily equivalent to a physical
/// source line or a complete Python statement.
///
/// # Examples
///
/// ```
/// use aivora_lexer::LexicalLine;
///
/// let line = LexicalLine::new(0, 6, 4).unwrap();
///
/// assert_eq!(line.start(), 0);
/// assert_eq!(line.end(), 6);
/// assert_eq!(line.token_count(), 6);
/// assert_eq!(line.indentation(), 4);
/// assert_eq!(line.range(), 0..6);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LexicalLine {
    start: usize,
    end: usize,
    indentation: u32,
}

impl LexicalLine {
    /// Constructs a nonempty lexical line descriptor.
    ///
    /// # Arguments
    ///
    /// - `start`: Inclusive starting token index.
    /// - `end`: Exclusive ending token index.
    /// - `indentation`: Scanner-defined indentation measurement.
    ///
    /// # Returns
    ///
    /// Returns `Some` when `start` is strictly smaller than `end`.
    ///
    /// Returns `None` for an empty or reversed token range.
    ///
    /// Validation against an actual token vector is performed by
    /// [`LexicalRepresentation::try_new`].
    ///
    /// # Complexity
    ///
    /// Constant time and auxiliary space, with no heap allocations.
    ///
    /// # Examples
    ///
    /// ```
    /// use aivora_lexer::LexicalLine;
    ///
    /// assert!(LexicalLine::new(0, 3, 0).is_some());
    /// assert!(LexicalLine::new(3, 3, 0).is_none());
    /// assert!(LexicalLine::new(5, 2, 0).is_none());
    /// ```
    #[must_use]
    pub const fn new(
        start: usize,
        end: usize,
        indentation: u32,
    ) -> Option<Self> {
        if start >= end {
            return None;
        }

        Some(Self {
            start,
            end,
            indentation,
        })
    }

    /// Returns the inclusive starting token index.
    #[must_use]
    pub const fn start(&self) -> usize {
        self.start
    }

    /// Returns the exclusive ending token index.
    #[must_use]
    pub const fn end(&self) -> usize {
        self.end
    }

    /// Returns the indentation measurement assigned by the scanner.
    #[must_use]
    pub const fn indentation(&self) -> u32 {
        self.indentation
    }

    /// Returns the number of tokens associated with this line.
    ///
    /// Construction guarantees that the result is strictly positive.
    ///
    /// The subtraction cannot underflow because the starting index
    /// is always smaller than the ending index.
    #[must_use]
    pub const fn token_count(&self) -> usize {
        self.end - self.start
    }

    /// Returns the half-open token range associated with this line.
    ///
    /// The returned range contains indices into the representation's
    /// contiguous token vector.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub const fn range(&self) -> Range<usize> {
        self.start..self.end
    }
}

/// Errors produced when constructing a lexical representation.
///
/// These errors describe violations of the representation's internal
/// storage contract rather than lexical or grammatical source errors.
///
/// Source-level validation errors are handled separately by the
/// canonical scanner.
///
/// # Error Semantics
///
/// All line indices are zero-based indices into the lexical line
/// descriptor collection.
///
/// Token indices refer to positions within the contiguous token vector.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepresentationError {
    /// A line does not begin at the expected token boundary.
    ///
    /// This condition identifies either a gap or an overlapping range.
    NonContiguousLine {
        /// Zero-based index of the invalid line descriptor.
        line_index: usize,

        /// Expected starting token index.
        expected_start: usize,

        /// Actual starting token index.
        actual_start: usize,
    },

    /// A line extends beyond the available token sequence.
    LineOutOfBounds {
        /// Zero-based index of the invalid line descriptor.
        line_index: usize,

        /// Exclusive ending token index of the line.
        end: usize,

        /// Total number of available tokens.
        token_count: usize,
    },

    /// The line descriptors do not cover the complete token sequence.
    IncompleteCoverage {
        /// Number of tokens covered by the supplied line descriptors.
        covered_tokens: usize,

        /// Total number of available tokens.
        token_count: usize,
    },
}

impl fmt::Display for RepresentationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonContiguousLine {
                line_index,
                expected_start,
                actual_start,
            } => write!(
                f,
                "line {line_index} starts at token {actual_start}, \
                 expected {expected_start}"
            ),

            Self::LineOutOfBounds {
                line_index,
                end,
                token_count,
            } => write!(
                f,
                "line {line_index} ends at token {end}, \
                 exceeding token count {token_count}"
            ),

            Self::IncompleteCoverage {
                covered_tokens,
                token_count,
            } => write!(
                f,
                "line descriptors cover {covered_tokens} \
                 of {token_count} tokens"
            ),
        }
    }
}

impl Error for RepresentationError {}

/// Complete lexical representation of a source-code fragment.
///
/// The representation owns its token and line descriptor vectors while
/// borrowing the original source bytes referenced by individual tokens.
///
/// This design allows raw and normalized lexical information to share
/// the same underlying token storage.
///
/// # Lifetime
///
/// The lifetime parameter `'src` identifies the lifetime of the
/// source bytes borrowed by the stored tokens.
///
/// A representation cannot outlive the source data referenced by
/// its token sequence.
///
/// # Ownership
///
/// The representation takes ownership of the supplied vectors during
/// construction.
///
/// Moving the representation transfers ownership of the vector
/// descriptors without cloning their contents.
///
/// Explicit cloning duplicates the descriptor vectors but does not
/// clone the source bytes borrowed by individual tokens.
///
/// # Structural Guarantees
///
/// Construction validates that every token belongs to exactly one
/// nonempty lexical line.
///
/// The token and line vectors are private and are only exposed through
/// immutable slices and iterators.
///
/// # Numerical Metadata
///
/// Source size is recorded in original UTF-8 bytes, independently of
/// canonical token lengths.
///
/// The source-size measurement is supplied by the caller. This module
/// does not verify token provenance or the original source encoding.
///
/// # Privacy Considerations
///
/// Tokens retain references to original lexical bytes, which may
/// contain sensitive source-code information.
///
/// The custom `Debug` implementation exposes aggregate metadata only,
/// avoiding accidental disclosure of token contents during debugging.
///
/// This does not constitute a complete confidentiality guarantee.
///
/// # Examples
///
/// ```
/// use aivora_lexer::{
///     LexicalLine, LexicalRepresentation, Token, TokenKind,
/// };
///
/// let source = "return value";
///
/// let tokens = vec![
///     Token::new(TokenKind::Keyword, b"return"),
///     Token::new(TokenKind::Identifier, b"value"),
/// ];
///
/// let lines = vec![LexicalLine::new(0, 2, 0).unwrap()];
///
/// let representation = LexicalRepresentation::try_new(
///     source.len(),
///     tokens,
///     lines,
/// ).unwrap();
///
/// assert_eq!(representation.source_byte_len(), 12);
/// assert_eq!(representation.token_count(), 2);
/// assert_eq!(representation.line_count(), 1);
/// ```
#[derive(Clone, PartialEq, Eq)]
pub struct LexicalRepresentation<'src> {
    source_byte_len: usize,
    tokens: Vec<Token<'src>>,
    lines: Vec<LexicalLine>,
}

impl<'src> LexicalRepresentation<'src> {
    /// Constructs and validates a complete lexical representation.
    ///
    /// # Arguments
    ///
    /// - `source_byte_len`: Original source length in UTF-8 bytes.
    /// - `tokens`: Contiguous sequence of lexical tokens.
    /// - `lines`: Ordered nonempty line descriptors.
    ///
    /// # Validation
    ///
    /// Line descriptors must form a complete and contiguous partition
    /// of the token sequence.
    ///
    /// Validation proceeds in descriptor order and returns the first
    /// detected structural violation.
    ///
    /// This function validates storage boundaries only. It does not
    /// verify Python syntax, token classification, source provenance,
    /// source-size limits, or indentation correctness.
    ///
    /// # Returns
    ///
    /// Returns the validated representation on success.
    ///
    /// # Errors
    ///
    /// Returns [`RepresentationError::NonContiguousLine`] when a
    /// line introduces a gap or overlap.
    ///
    /// Returns [`RepresentationError::LineOutOfBounds`] when a
    /// line extends beyond the available token sequence.
    ///
    /// Returns [`RepresentationError::IncompleteCoverage`] when
    /// the supplied lines do not account for every token.
    ///
    /// # Complexity
    ///
    /// Let `l` denote the number of lexical line descriptors.
    ///
    /// - Time: `O(l)`.
    /// - Auxiliary space: `O(1)`.
    /// - Additional heap allocations: none.
    ///
    /// Construction takes ownership of existing vectors. Their original
    /// allocation and population costs are excluded from these bounds.
    pub fn try_new(
        source_byte_len: usize,
        tokens: Vec<Token<'src>>,
        lines: Vec<LexicalLine>,
    ) -> Result<Self, RepresentationError> {
        let token_count = tokens.len();
        let mut expected_start = 0;

        // Validate the complete line partition without inspecting or
        // copying the lexical bytes referenced by individual tokens.
        for (line_index, line) in lines.iter().enumerate() {
            if line.start() != expected_start {
                return Err(RepresentationError::NonContiguousLine {
                    line_index,
                    expected_start,
                    actual_start: line.start(),
                });
            }

            if line.end() > token_count {
                return Err(RepresentationError::LineOutOfBounds {
                    line_index,
                    end: line.end(),
                    token_count,
                });
            }

            expected_start = line.end();
        }

        // Reject representations containing tokens that are not
        // associated with a recorded lexical line.
        if expected_start != token_count {
            return Err(RepresentationError::IncompleteCoverage {
                covered_tokens: expected_start,
                token_count,
            });
        }

        Ok(Self {
            source_byte_len,
            tokens,
            lines,
        })
    }

    /// Constructs an empty lexical representation.
    ///
    /// An empty lexical representation does not necessarily imply
    /// an empty source fragment.
    ///
    /// Whitespace-only and comment-only source fragments may produce
    /// no lexical tokens while retaining a positive source-byte count.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    ///
    /// # Examples
    ///
    /// ```
    /// use aivora_lexer::LexicalRepresentation;
    ///
    /// let representation = LexicalRepresentation::empty(12);
    ///
    /// assert!(representation.is_empty());
    /// assert_eq!(representation.source_byte_len(), 12);
    /// assert_eq!(representation.token_count(), 0);
    /// assert_eq!(representation.line_count(), 0);
    /// ```
    #[must_use]
    pub const fn empty(source_byte_len: usize) -> Self {
        Self {
            source_byte_len,
            tokens: Vec::new(),
            lines: Vec::new(),
        }
    }

    /// Returns the original source-fragment length in bytes.
    ///
    /// This measurement is independent of normalization and includes
    /// source bytes discarded during lexical scanning.
    #[must_use]
    pub const fn source_byte_len(&self) -> usize {
        self.source_byte_len
    }

    /// Returns the total number of stored lexical tokens.
    ///
    /// Raw and normalized projections share this token count.
    #[must_use]
    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    /// Returns the number of recorded nonempty lexical lines.
    ///
    /// This value does not necessarily equal the physical number of
    /// lines in the original source fragment.
    #[must_use]
    pub fn line_count(&self) -> usize {
        self.lines.len()
    }

    /// Reports whether the representation contains no lexical tokens.
    ///
    /// This method does not inspect the original source-byte count.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Returns the contiguous lexical token sequence.
    ///
    /// The returned slice borrows the representation's existing
    /// storage without cloning token descriptors or source bytes.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub fn tokens(&self) -> &[Token<'src>] {
        &self.tokens
    }

    /// Returns all lexical line descriptors in scanner-defined order.
    ///
    /// The returned slice borrows existing metadata storage.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub fn lines(&self) -> &[LexicalLine] {
        &self.lines
    }

    /// Returns an individual token by its zero-based index.
    ///
    /// Returns `None` when the requested token does not exist.
    ///
    /// This interface does not panic for an out-of-bounds index.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub fn token(&self, index: usize) -> Option<&Token<'src>> {
        self.tokens.get(index)
    }

    /// Returns an individual line descriptor by its zero-based index.
    ///
    /// Returns `None` when the requested line does not exist.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    #[must_use]
    pub fn line(&self, index: usize) -> Option<&LexicalLine> {
        self.lines.get(index)
    }

    /// Returns the borrowed token slice associated with a lexical line.
    ///
    /// # Arguments
    ///
    /// - `index`: Zero-based lexical line descriptor index.
    ///
    /// # Returns
    ///
    /// Returns the corresponding token slice, or `None` when the
    /// requested line does not exist.
    ///
    /// # Complexity
    ///
    /// Constant time, with no heap allocations.
    ///
    /// # Examples
    ///
    /// ```
    /// use aivora_lexer::{
    ///     LexicalLine, LexicalRepresentation, Token, TokenKind,
    /// };
    ///
    /// let tokens = vec![
    ///     Token::new(TokenKind::Identifier, b"x"),
    ///     Token::new(TokenKind::Identifier, b"y"),
    /// ];
    ///
    /// let lines = vec![
    ///     LexicalLine::new(0, 1, 0).unwrap(),
    ///     LexicalLine::new(1, 2, 4).unwrap(),
    /// ];
    ///
    /// let representation =
    ///     LexicalRepresentation::try_new(7, tokens, lines).unwrap();
    ///
    /// let line = representation.line_tokens(1).unwrap();
    ///
    /// assert_eq!(line.len(), 1);
    /// assert_eq!(line[0].raw(), b"y");
    /// assert!(representation.line_tokens(2).is_none());
    /// ```
    #[must_use]
    pub fn line_tokens(&self, index: usize) -> Option<&[Token<'src>]> {
        let line = self.lines.get(index)?;

        self.tokens.get(line.range())
    }

    /// Returns a lazy iterator over a selected lexical projection.
    ///
    /// The iterator traverses existing token descriptors and exposes
    /// their raw or normalized byte representations on demand.
    ///
    /// # Arguments
    ///
    /// - `view`: Requested lexical token projection.
    ///
    /// # Iterator Properties
    ///
    /// The returned iterator supports exact length reporting and
    /// traversal from either end of the token sequence.
    ///
    /// # Complexity
    ///
    /// - Iterator construction: `O(1)`.
    /// - Individual projection: `O(1)`.
    /// - Complete traversal: `O(n)`.
    /// - Auxiliary space: `O(1)`.
    /// - Additional heap allocations: none.
    ///
    /// Any allocation performed by a downstream consumer, such as
    /// collecting the iterator into a vector, is excluded.
    pub fn project(
        &self,
        view: TokenView,
    ) -> impl ExactSizeIterator<Item = &'src [u8]> + DoubleEndedIterator + '_
    {
        self.tokens.iter().map(move |token| token.project(view))
    }

    /// Returns a lazy iterator over raw lexical tokens.
    ///
    /// Identifiers retain their original lexical bytes, while
    /// numerical and string literals use canonical categories.
    ///
    /// # Examples
    ///
    /// ```
    /// use aivora_lexer::{
    ///     LexicalLine, LexicalRepresentation, Token, TokenKind,
    /// };
    ///
    /// let tokens = vec![
    ///     Token::new(TokenKind::Identifier, b"value"),
    ///     Token::new(TokenKind::Number, b"42"),
    /// ];
    ///
    /// let lines = vec![LexicalLine::new(0, 2, 0).unwrap()];
    ///
    /// let representation =
    ///     LexicalRepresentation::try_new(8, tokens, lines).unwrap();
    ///
    /// let mut raw = representation.raw_tokens();
    ///
    /// assert_eq!(raw.next(), Some(b"value".as_slice()));
    /// assert_eq!(raw.next(), Some(b"NUMBER".as_slice()));
    /// assert_eq!(raw.next(), None);
    /// ```
    pub fn raw_tokens(
        &self,
    ) -> impl ExactSizeIterator<Item = &'src [u8]> + DoubleEndedIterator + '_
    {
        self.project(TokenView::Raw)
    }

    /// Returns a lazy iterator over normalized lexical tokens.
    ///
    /// Identifiers and literal values are replaced with their
    /// corresponding canonical categories.
    ///
    /// This interface supports both handcrafted feature extraction
    /// and learned token-sequence representations.
    ///
    /// # Examples
    ///
    /// ```
    /// use aivora_lexer::{
    ///     LexicalLine, LexicalRepresentation, Token, TokenKind,
    /// };
    ///
    /// let tokens = vec![
    ///     Token::new(TokenKind::Identifier, b"value"),
    ///     Token::new(TokenKind::Number, b"42"),
    /// ];
    ///
    /// let lines = vec![LexicalLine::new(0, 2, 0).unwrap()];
    ///
    /// let representation =
    ///     LexicalRepresentation::try_new(8, tokens, lines).unwrap();
    ///
    /// let mut normalized = representation.normalized_tokens();
    ///
    /// assert_eq!(normalized.next(), Some(b"IDENT".as_slice()));
    /// assert_eq!(normalized.next(), Some(b"NUMBER".as_slice()));
    /// assert_eq!(normalized.next(), None);
    /// ```
    pub fn normalized_tokens(
        &self,
    ) -> impl ExactSizeIterator<Item = &'src [u8]> + DoubleEndedIterator + '_
    {
        self.project(TokenView::Normalized)
    }

    /// Returns a projected token iterator for an individual line.
    ///
    /// # Arguments
    ///
    /// - `index`: Zero-based lexical line descriptor index.
    /// - `view`: Requested lexical token projection.
    ///
    /// # Returns
    ///
    /// Returns `None` when the requested line does not exist.
    ///
    /// Otherwise, returns a lazy iterator borrowing the associated
    /// token slice.
    ///
    /// # Complexity
    ///
    /// - Iterator construction: `O(1)`.
    /// - Complete traversal: `O(k)`, where `k` is the line token count.
    /// - Auxiliary space: `O(1)`.
    /// - Additional heap allocations: none.
    pub fn project_line(
        &self,
        index: usize,
        view: TokenView,
    ) -> Option<
        impl ExactSizeIterator<Item = &'src [u8]> + DoubleEndedIterator + '_,
    > {
        let tokens = self.line_tokens(index)?;

        Some(tokens.iter().map(move |token| token.project(view)))
    }

    /// Returns a lazy iterator over lexical indentation measurements.
    ///
    /// Each emitted value corresponds to one recorded nonempty
    /// lexical line.
    ///
    /// This representation can be consumed directly by indentation
    /// histogram construction without allocating a temporary vector.
    ///
    /// # Complexity
    ///
    /// - Iterator construction: `O(1)`.
    /// - Complete traversal: `O(l)`.
    /// - Auxiliary space: `O(1)`.
    /// - Additional heap allocations: none.
    pub fn indentation_levels(
        &self,
    ) -> impl ExactSizeIterator<Item = u32> + DoubleEndedIterator + '_ {
        self.lines.iter().map(LexicalLine::indentation)
    }

    /// Consumes the representation and returns its underlying storage.
    ///
    /// This operation transfers ownership of both vectors without
    /// cloning their contents or reallocating their buffers.
    ///
    /// The returned values contain:
    ///
    /// 1. Original source length in bytes.
    /// 2. Contiguous lexical token vector.
    /// 3. Ordered lexical line descriptor vector.
    ///
    /// # Complexity
    ///
    /// Constant time and auxiliary space, with no heap allocations.
    #[must_use]
    pub fn into_parts(self) -> (usize, Vec<Token<'src>>, Vec<LexicalLine>) {
        (self.source_byte_len, self.tokens, self.lines)
    }
}

impl fmt::Debug for LexicalRepresentation<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LexicalRepresentation")
            .field("source_byte_len", &self.source_byte_len())
            .field("token_count", &self.token_count())
            .field("line_count", &self.line_count())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::token::TokenKind;

    /// Constructs a deterministic two-line reference representation.
    fn sample_representation() -> LexicalRepresentation<'static> {
        let source = "def f(x):\n    return x + 42";

        let tokens = vec![
            Token::new(TokenKind::Keyword, b"def"),
            Token::new(TokenKind::Identifier, b"f"),
            Token::new(TokenKind::Punctuation, b"("),
            Token::new(TokenKind::Identifier, b"x"),
            Token::new(TokenKind::Punctuation, b")"),
            Token::new(TokenKind::Punctuation, b":"),
            Token::new(TokenKind::Keyword, b"return"),
            Token::new(TokenKind::Identifier, b"x"),
            Token::new(TokenKind::Operator, b"+"),
            Token::new(TokenKind::Number, b"42"),
        ];

        let lines = vec![
            LexicalLine::new(0, 6, 0).unwrap(),
            LexicalLine::new(6, 10, 4).unwrap(),
        ];

        LexicalRepresentation::try_new(source.len(), tokens, lines).unwrap()
    }

    /// Constructs a small token vector for invariant validation.
    fn sample_tokens() -> Vec<Token<'static>> {
        vec![
            Token::new(TokenKind::Identifier, b"a"),
            Token::new(TokenKind::Identifier, b"b"),
            Token::new(TokenKind::Identifier, b"c"),
        ]
    }

    #[test]
    fn valid_line_descriptor() {
        let line = LexicalLine::new(2, 5, 4).unwrap();

        assert_eq!(line.start(), 2);
        assert_eq!(line.end(), 5);
        assert_eq!(line.token_count(), 3);
        assert_eq!(line.indentation(), 4);
        assert_eq!(line.range(), 2..5);
    }

    #[test]
    fn empty_line_range_is_rejected() {
        assert!(LexicalLine::new(0, 0, 0).is_none());
        assert!(LexicalLine::new(5, 5, 4).is_none());
    }

    #[test]
    fn reversed_line_range_is_rejected() {
        assert!(LexicalLine::new(5, 2, 0).is_none());
    }

    #[test]
    fn maximum_indentation_is_representable() {
        let line = LexicalLine::new(0, 1, u32::MAX).unwrap();

        assert_eq!(line.indentation(), u32::MAX);
    }

    #[test]
    fn valid_representation_construction() {
        let representation = sample_representation();

        assert_eq!(representation.token_count(), 10);
        assert_eq!(representation.line_count(), 2);
        assert!(!representation.is_empty());
    }

    #[test]
    fn original_source_byte_count() {
        let representation = sample_representation();

        let source = "def f(x):\n    return x + 42";

        assert_eq!(representation.source_byte_len(), source.len(),);
    }

    #[test]
    fn completely_empty_representation() {
        let representation = LexicalRepresentation::empty(0);

        assert!(representation.is_empty());
        assert_eq!(representation.source_byte_len(), 0);
        assert_eq!(representation.token_count(), 0);
        assert_eq!(representation.line_count(), 0);
    }

    #[test]
    fn empty_tokens_with_nonempty_source() {
        let representation = LexicalRepresentation::empty(25);

        assert!(representation.is_empty());
        assert_eq!(representation.source_byte_len(), 25);
        assert_eq!(representation.token_count(), 0);
        assert_eq!(representation.line_count(), 0);
    }

    #[test]
    fn empty_representation_through_constructor() {
        let representation =
            LexicalRepresentation::try_new(0, Vec::new(), Vec::new()).unwrap();

        assert!(representation.is_empty());
    }

    #[test]
    fn first_line_must_start_at_zero() {
        let tokens = sample_tokens();

        let lines = vec![LexicalLine::new(1, 3, 0).unwrap()];

        let error =
            LexicalRepresentation::try_new(5, tokens, lines).unwrap_err();

        assert_eq!(
            error,
            RepresentationError::NonContiguousLine {
                line_index: 0,
                expected_start: 0,
                actual_start: 1,
            },
        );
    }

    #[test]
    fn gaps_between_lines_are_rejected() {
        let tokens = sample_tokens();

        let lines = vec![
            LexicalLine::new(0, 1, 0).unwrap(),
            LexicalLine::new(2, 3, 0).unwrap(),
        ];

        let error =
            LexicalRepresentation::try_new(5, tokens, lines).unwrap_err();

        assert_eq!(
            error,
            RepresentationError::NonContiguousLine {
                line_index: 1,
                expected_start: 1,
                actual_start: 2,
            },
        );
    }

    #[test]
    fn overlapping_lines_are_rejected() {
        let tokens = sample_tokens();

        let lines = vec![
            LexicalLine::new(0, 2, 0).unwrap(),
            LexicalLine::new(1, 3, 0).unwrap(),
        ];

        let error =
            LexicalRepresentation::try_new(5, tokens, lines).unwrap_err();

        assert_eq!(
            error,
            RepresentationError::NonContiguousLine {
                line_index: 1,
                expected_start: 2,
                actual_start: 1,
            },
        );
    }

    #[test]
    fn out_of_bounds_line_is_rejected() {
        let tokens = sample_tokens();

        let lines = vec![LexicalLine::new(0, 4, 0).unwrap()];

        let error =
            LexicalRepresentation::try_new(5, tokens, lines).unwrap_err();

        assert_eq!(
            error,
            RepresentationError::LineOutOfBounds {
                line_index: 0,
                end: 4,
                token_count: 3,
            },
        );
    }

    #[test]
    fn incomplete_token_coverage_is_rejected() {
        let tokens = sample_tokens();

        let lines = vec![LexicalLine::new(0, 2, 0).unwrap()];

        let error =
            LexicalRepresentation::try_new(5, tokens, lines).unwrap_err();

        assert_eq!(
            error,
            RepresentationError::IncompleteCoverage {
                covered_tokens: 2,
                token_count: 3,
            },
        );
    }

    #[test]
    fn tokens_without_line_descriptors_are_rejected() {
        let error =
            LexicalRepresentation::try_new(5, sample_tokens(), Vec::new())
                .unwrap_err();

        assert_eq!(
            error,
            RepresentationError::IncompleteCoverage {
                covered_tokens: 0,
                token_count: 3,
            },
        );
    }

    #[test]
    fn lines_without_tokens_are_rejected() {
        let lines = vec![LexicalLine::new(0, 1, 0).unwrap()];

        let error =
            LexicalRepresentation::try_new(0, Vec::new(), lines).unwrap_err();

        assert_eq!(
            error,
            RepresentationError::LineOutOfBounds {
                line_index: 0,
                end: 1,
                token_count: 0,
            },
        );
    }

    #[test]
    fn contiguous_token_storage() {
        let representation = sample_representation();

        assert_eq!(representation.tokens().len(), 10);

        assert_eq!(representation.tokens()[0].raw(), b"def",);

        assert_eq!(representation.tokens()[9].raw(), b"NUMBER",);
    }

    #[test]
    fn line_descriptor_storage() {
        let representation = sample_representation();
        let lines = representation.lines();

        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].range(), 0..6);
        assert_eq!(lines[1].range(), 6..10);
    }

    #[test]
    fn indexed_token_access() {
        let representation = sample_representation();

        let token = representation.token(1).unwrap();

        assert_eq!(token.raw(), b"f");
        assert_eq!(token.normalized(), b"IDENT");
    }

    #[test]
    fn out_of_bounds_token_access() {
        let representation = sample_representation();

        assert!(representation.token(10).is_none());
        assert!(representation.token(usize::MAX).is_none());
    }

    #[test]
    fn indexed_line_access() {
        let representation = sample_representation();

        let line = representation.line(1).unwrap();

        assert_eq!(line.indentation(), 4);
        assert_eq!(line.token_count(), 4);
    }

    #[test]
    fn out_of_bounds_line_access() {
        let representation = sample_representation();

        assert!(representation.line(2).is_none());
        assert!(representation.line(usize::MAX).is_none());
    }

    #[test]
    fn first_line_token_slice() {
        let representation = sample_representation();

        let tokens = representation.line_tokens(0).unwrap();

        assert_eq!(tokens.len(), 6);
        assert_eq!(tokens[0].raw(), b"def");
        assert_eq!(tokens[5].raw(), b":");
    }

    #[test]
    fn second_line_token_slice() {
        let representation = sample_representation();

        let tokens = representation.line_tokens(1).unwrap();

        assert_eq!(tokens.len(), 4);
        assert_eq!(tokens[0].raw(), b"return");
        assert_eq!(tokens[3].raw(), b"NUMBER");
    }

    #[test]
    fn out_of_bounds_line_token_access() {
        let representation = sample_representation();

        assert!(representation.line_tokens(2).is_none());
    }

    #[test]
    fn line_tokens_borrow_contiguous_storage() {
        let representation = sample_representation();

        let expected = &representation.tokens()[6..10];
        let actual = representation.line_tokens(1).unwrap();

        assert_eq!(actual.as_ptr(), expected.as_ptr());
    }

    #[test]
    fn complete_raw_projection() {
        let representation = sample_representation();

        let actual: Vec<&[u8]> = representation.raw_tokens().collect();

        let expected: [&[u8]; 10] = [
            b"def", b"f", b"(", b"x", b")", b":", b"return", b"x", b"+",
            b"NUMBER",
        ];

        assert_eq!(actual.as_slice(), expected.as_slice());
    }

    #[test]
    fn complete_normalized_projection() {
        let representation = sample_representation();

        let actual: Vec<&[u8]> = representation.normalized_tokens().collect();

        let expected: [&[u8]; 10] = [
            b"def", b"IDENT", b"(", b"IDENT", b")", b":", b"return", b"IDENT",
            b"+", b"NUMBER",
        ];

        assert_eq!(actual.as_slice(), expected.as_slice());
    }

    #[test]
    fn raw_view_matches_raw_iterator() {
        let representation = sample_representation();

        assert!(
            representation
                .project(TokenView::Raw)
                .eq(representation.raw_tokens())
        );
    }

    #[test]
    fn normalized_view_matches_normalized_iterator() {
        let representation = sample_representation();

        assert!(
            representation
                .project(TokenView::Normalized)
                .eq(representation.normalized_tokens())
        );
    }

    #[test]
    fn raw_line_projection() {
        let representation = sample_representation();

        let actual: Vec<&[u8]> = representation
            .project_line(1, TokenView::Raw)
            .unwrap()
            .collect();

        let expected: [&[u8]; 4] = [b"return", b"x", b"+", b"NUMBER"];

        assert_eq!(actual.as_slice(), expected.as_slice());
    }

    #[test]
    fn normalized_line_projection() {
        let representation = sample_representation();

        let actual: Vec<&[u8]> = representation
            .project_line(1, TokenView::Normalized)
            .unwrap()
            .collect();

        let expected: [&[u8]; 4] = [b"return", b"IDENT", b"+", b"NUMBER"];

        assert_eq!(actual.as_slice(), expected.as_slice());
    }

    #[test]
    fn out_of_bounds_line_projection() {
        let representation = sample_representation();

        assert!(
            representation
                .project_line(2, TokenView::Normalized)
                .is_none()
        );
    }

    #[test]
    fn indentation_sequence() {
        let representation = sample_representation();

        let actual: Vec<u32> = representation.indentation_levels().collect();

        assert_eq!(actual, vec![0, 4]);
    }

    #[test]
    fn empty_representation_iterators() {
        let representation = LexicalRepresentation::empty(0);

        assert_eq!(representation.raw_tokens().count(), 0);
        assert_eq!(representation.normalized_tokens().count(), 0);
        assert_eq!(representation.indentation_levels().count(), 0);
    }

    #[test]
    fn exact_size_token_iterator() {
        let representation = sample_representation();
        let mut tokens = representation.raw_tokens();

        assert_eq!(tokens.len(), 10);

        assert_eq!(tokens.next(), Some(b"def".as_slice()));
        assert_eq!(tokens.len(), 9);
    }

    #[test]
    fn double_ended_token_iterator() {
        let representation = sample_representation();
        let mut tokens = representation.normalized_tokens();

        assert_eq!(tokens.next(), Some(b"def".as_slice()));

        assert_eq!(tokens.next_back(), Some(b"NUMBER".as_slice()),);

        assert_eq!(tokens.len(), 8);
    }

    #[test]
    fn exact_size_line_projection() {
        let representation = sample_representation();

        let tokens = representation
            .project_line(1, TokenView::Normalized)
            .unwrap();

        assert_eq!(tokens.len(), 4);
    }

    #[test]
    fn double_ended_indentation_iterator() {
        let representation = sample_representation();

        let mut levels = representation.indentation_levels();

        assert_eq!(levels.next_back(), Some(4));
        assert_eq!(levels.next(), Some(0));
        assert_eq!(levels.next(), None);
    }

    #[test]
    fn construction_preserves_vector_storage() {
        let tokens = sample_tokens();

        let lines = vec![LexicalLine::new(0, 3, 0).unwrap()];

        let token_ptr = tokens.as_ptr();
        let line_ptr = lines.as_ptr();

        let representation =
            LexicalRepresentation::try_new(5, tokens, lines).unwrap();

        assert_eq!(representation.tokens().as_ptr(), token_ptr,);

        assert_eq!(representation.lines().as_ptr(), line_ptr,);
    }

    #[test]
    fn consuming_representation_preserves_storage() {
        let representation = sample_representation();

        // Capture the original metadata and storage addresses before
        // transferring ownership of the representation.
        let expected_source_len = representation.source_byte_len();

        let token_ptr = representation.tokens().as_ptr();
        let line_ptr = representation.lines().as_ptr();

        // Consume the representation without cloning its contents.
        let (source_len, tokens, lines) = representation.into_parts();

        // Verify that decomposition preserves the original metadata.
        assert_eq!(source_len, expected_source_len);

        // Verify that ownership transfer preserves both allocations.
        assert_eq!(tokens.as_ptr(), token_ptr);
        assert_eq!(lines.as_ptr(), line_ptr);
    }
    #[test]
    fn clone_preserves_source_byte_references() {
        let representation = sample_representation();

        let cloned = representation.clone();

        assert_eq!(representation, cloned);

        assert_ne!(representation.tokens().as_ptr(), cloned.tokens().as_ptr(),);

        assert_eq!(
            representation.tokens()[1].lexeme().as_ptr(),
            cloned.tokens()[1].lexeme().as_ptr(),
        );
    }

    #[test]
    fn runtime_source_bytes_remain_borrowed() {
        let source = String::from("value");

        let tokens = vec![Token::new(TokenKind::Identifier, source.as_bytes())];

        let lines = vec![LexicalLine::new(0, 1, 0).unwrap()];

        let representation =
            LexicalRepresentation::try_new(source.len(), tokens, lines)
                .unwrap();

        assert_eq!(
            representation.tokens()[0].lexeme().as_ptr(),
            source.as_bytes().as_ptr(),
        );
    }

    #[test]
    fn debug_output_excludes_source_contents() {
        let secret = b"confidential_source_value";

        let tokens = vec![Token::new(TokenKind::String, secret)];

        let lines = vec![LexicalLine::new(0, 1, 0).unwrap()];

        let representation =
            LexicalRepresentation::try_new(secret.len(), tokens, lines)
                .unwrap();

        let debug = format!("{representation:?}");

        assert!(debug.contains("LexicalRepresentation"));
        assert!(debug.contains("source_byte_len"));
        assert!(debug.contains("token_count"));
        assert!(debug.contains("line_count"));
        assert!(!debug.contains("confidential_source_value"));
        assert!(!debug.contains("lexeme"));
        assert!(!debug.contains("tokens:"));
    }

    #[test]
    fn representation_error_display() {
        let error = RepresentationError::NonContiguousLine {
            line_index: 1,
            expected_start: 3,
            actual_start: 2,
        };

        assert_eq!(error.to_string(), "line 1 starts at token 2, expected 3",);
    }

    #[test]
    fn out_of_bounds_error_display() {
        let error = RepresentationError::LineOutOfBounds {
            line_index: 0,
            end: 5,
            token_count: 3,
        };

        assert_eq!(
            error.to_string(),
            "line 0 ends at token 5, exceeding token count 3",
        );
    }

    #[test]
    fn incomplete_coverage_error_display() {
        let error = RepresentationError::IncompleteCoverage {
            covered_tokens: 2,
            token_count: 3,
        };

        assert_eq!(error.to_string(), "line descriptors cover 2 of 3 tokens",);
    }

    #[test]
    fn representation_error_implements_standard_error() {
        let error = RepresentationError::IncompleteCoverage {
            covered_tokens: 0,
            token_count: 1,
        };

        let standard_error: &dyn Error = &error;

        assert!(standard_error.source().is_none());
    }
}
