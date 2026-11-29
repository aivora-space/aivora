//! Allocation-free consecutive lexical n-gram construction.
//!
//! This module provides deterministic generation of overlapping,
//! fixed-width token sequences over canonical lexical
//! representations.
//!
//! N-gram widths are represented through Rust const generics,
//! allowing the compiler to specialize concrete token-window
//! representations without introducing dynamic dimensionality.
//!
//! # Architectural Responsibilities
//!
//! This module defines:
//!
//! - Borrowed lexical token keys.
//! - Fixed-width n-gram representations.
//! - Canonical unigram, bigram, and trigram aliases.
//! - Consecutive n-gram cardinality calculation.
//! - Lazy n-gram iteration.
//! - Raw and normalized token projection.
//! - Forward and reverse token-window traversal.
//!
//! This module does not perform:
//!
//! - Lexical analysis.
//! - Token normalization independently of the lexer.
//! - Frequency accumulation.
//! - Mathematical similarity calculations.
//! - Feature vector construction.
//! - Predictive inference.
//!
//! # Canonical N-Gram Semantics
//!
//! An n-gram consists of an ordered sequence of `N` consecutive
//! lexical tokens.
//!
//! Consecutive windows overlap and advance by exactly one token.
//!
//! Given the token sequence:
//!
//! ```text
//! [A, B, C, D]
//! ```
//!
//! The corresponding bigrams are:
//!
//! ```text
//! [A, B]
//! [B, C]
//! [C, D]
//! ```
//!
//! The corresponding trigrams are:
//!
//! ```text
//! [A, B, C]
//! [B, C, D]
//! ```
//!
//! # Lexical Line Boundaries
//!
//! N-grams operate over the complete emitted token stream.
//!
//! Consecutive token windows may cross lexical line boundaries.
//! No artificial line-boundary tokens are introduced.
//!
//! Comments, ignored whitespace, and other excluded lexical
//! elements do not interrupt consecutive token windows.
//!
//! # Memory Architecture
//!
//! N-gram elements borrow existing token bytes.
//!
//! Constructing an n-gram copies slice descriptors rather than
//! the underlying lexical contents.
//!
//! The iterator does not allocate heap memory, concatenate
//! strings, construct intermediate projected token vectors,
//! or perform token interning.
//!
//! Materializing n-grams into a caller-owned collection may
//! require additional memory allocation.
//!
//! # Equality and Ordering
//!
//! N-gram keys preserve explicit token boundaries through
//! fixed-size arrays of borrowed byte slices.
//!
//! Equality and ordering are based on token byte contents,
//! rather than source-buffer addresses.
//!
//! Distinct token sequences cannot become equivalent merely
//! because their concatenated byte representations are equal.
//!
//! This property supports deterministic frequency accumulation
//! using ordered collections.
//!
//! # Input Contract
//!
//! N-gram widths must be strictly positive.
//!
//! A positive width greater than the available token count
//! produces an empty sequence.
//!
//! Empty lexical representations are valid inputs.
//!
//! # Dependencies
//!
//! This module uses the Rust Standard Library, canonical
//! lexical representations from `aivora-lexer`, and the local
//! lexical feature extraction error contract.

use core::array;
use core::fmt;
use core::iter::FusedIterator;
use core::slice::Windows;

use aivora_lexer::{LexicalRepresentation, Token, TokenView};

use crate::error::{LexicalError, LexicalResult, validate_ngram_width};

// -----------------------------------------------------------------------------
// Canonical token-key representation
// -----------------------------------------------------------------------------

/// Borrowed byte representation of a projected lexical token.
///
/// A token key references existing lexical token contents or
/// a canonical static normalization category.
///
/// Equality and ordering compare the referenced byte contents.
/// The memory address of the referenced bytes is not part of
/// the token identity.
///
/// The underlying token bytes are not copied.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::ngram::TokenKey;
///
/// let first: TokenKey<'_> = b"return";
/// let second: TokenKey<'_> = b"return";
///
/// assert_eq!(first, second);
/// ```
pub type TokenKey<'src> = &'src [u8];

// -----------------------------------------------------------------------------
// Canonical n-gram representations
// -----------------------------------------------------------------------------

/// Fixed-width ordered sequence of borrowed lexical token keys.
///
/// The const generic parameter `N` determines the number of
/// consecutive tokens represented by the array.
///
/// Token boundaries remain explicit because each element
/// contains an independent borrowed byte slice.
///
/// The type supports standard array equality, ordering, hashing,
/// copying, and iteration semantics.
///
/// # Width Contract
///
/// The type alias itself does not prevent construction of a
/// zero-length array.
///
/// Canonical n-gram generation rejects zero-width
/// configurations through the corresponding iterator and
/// cardinality interfaces.
///
/// # Memory
///
/// An n-gram stores exactly `N` borrowed slice descriptors.
///
/// Its inline size depends on the target architecture and
/// the representation of borrowed slices.
///
/// On conventional 64-bit Rust targets, one borrowed byte
/// slice typically occupies sixteen bytes.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::ngram::Ngram;
///
/// let first: Ngram<'_, 2> = [b"ab", b"c"];
/// let second: Ngram<'_, 2> = [b"a", b"bc"];
///
/// assert_ne!(first, second);
/// ```
pub type Ngram<'src, const N: usize> = [TokenKey<'src>; N];

/// Canonical single-token n-gram representation.
pub type Unigram<'src> = Ngram<'src, 1>;

/// Canonical consecutive two-token representation.
pub type Bigram<'src> = Ngram<'src, 2>;

/// Canonical consecutive three-token representation.
pub type Trigram<'src> = Ngram<'src, 3>;

// -----------------------------------------------------------------------------
// Canonical n-gram widths
// -----------------------------------------------------------------------------

/// Width of a unigram representation.
pub const UNIGRAM_WIDTH: usize = 1;

/// Width of a bigram representation.
pub const BIGRAM_WIDTH: usize = 2;

/// Width of a trigram representation.
pub const TRIGRAM_WIDTH: usize = 3;

// -----------------------------------------------------------------------------
// N-gram cardinality
// -----------------------------------------------------------------------------

/// Returns the number of consecutive overlapping n-grams.
///
/// For a positive width, cardinality is defined as:
///
/// ```text
/// count(t, n) = max(0, t - n + 1)
/// ```
///
/// Where `t` is the token count and `n` is the n-gram width.
///
/// The implementation avoids unsigned integer underflow
/// and addition overflow for every valid `usize` input.
///
/// # Errors
///
/// Returns [`LexicalError::InvalidNgramWidth`] when `width`
/// equals zero.
///
/// # Complexity
///
/// Time complexity: `O(1)`.
///
/// Auxiliary space complexity: `O(1)`.
///
/// No heap allocation is performed.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::ngram::ngram_count;
///
/// assert_eq!(ngram_count(4, 1).unwrap(), 4);
/// assert_eq!(ngram_count(4, 2).unwrap(), 3);
/// assert_eq!(ngram_count(4, 3).unwrap(), 2);
/// assert_eq!(ngram_count(4, 4).unwrap(), 1);
/// assert_eq!(ngram_count(4, 5).unwrap(), 0);
/// assert_eq!(ngram_count(0, 2).unwrap(), 0);
/// assert!(ngram_count(4, 0).is_err());
/// ```
pub const fn ngram_count(
    token_count: usize,
    width: usize,
) -> LexicalResult<usize> {
    if width == 0 {
        return Err(LexicalError::InvalidNgramWidth);
    }

    if token_count < width {
        return Ok(0);
    }

    Ok(token_count - width + 1)
}

/// Returns the cardinality of a compile-time-width n-gram
/// representation.
///
/// This function delegates to [`ngram_count`] and preserves
/// the same numerical and error conventions.
///
/// # Errors
///
/// Returns [`LexicalError::InvalidNgramWidth`] when `N`
/// equals zero.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::ngram::fixed_ngram_count;
///
/// assert_eq!(fixed_ngram_count::<2>(10).unwrap(), 9);
/// assert_eq!(fixed_ngram_count::<3>(10).unwrap(), 8);
/// ```
pub const fn fixed_ngram_count<const N: usize>(
    token_count: usize,
) -> LexicalResult<usize> {
    ngram_count(token_count, N)
}

// -----------------------------------------------------------------------------
// Lazy n-gram iterator
// -----------------------------------------------------------------------------

/// Lazy iterator over consecutive projected lexical n-grams.
///
/// The iterator wraps Rust's standard overlapping slice-window
/// iterator and projects individual tokens only when their
/// corresponding n-gram is requested.
///
/// # Lifetimes
///
/// The iterator distinguishes two independent lifetimes:
///
/// - `'tokens`: lifetime of the borrowed token descriptor slice.
/// - `'src`: lifetime of the original lexical token bytes.
///
/// Returned n-gram keys borrow the original token bytes rather
/// than the iterator's internal state.
///
/// Consequently, a generated n-gram can remain valid after
/// the iterator or token descriptor collection is dropped,
/// provided the original referenced bytes remain valid.
///
/// # Iterator Properties
///
/// The iterator implements:
///
/// - [`Iterator`].
/// - [`DoubleEndedIterator`].
/// - [`ExactSizeIterator`].
/// - [`FusedIterator`].
/// - [`Clone`].
///
/// Cloning an iterator duplicates its traversal state without
/// copying token contents or allocating heap memory.
///
/// # Complexity
///
/// Iterator construction requires constant time and constant
/// auxiliary storage.
///
/// Producing one n-gram requires `O(N)` token projections.
///
/// Traversing all `W` windows requires `O(W * N)` work.
///
/// For fixed compile-time widths, traversal is linear in
/// the number of available tokens.
///
/// No heap allocation is performed by iterator construction
/// or traversal.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::{TokenView, tokenize};
/// use aivora_lexical::ngram::{
///     Bigram,
///     NgramIter,
/// };
///
/// let representation = tokenize("return x * x").unwrap();
///
/// let mut iterator = NgramIter::<2>::new(
///     representation.tokens(),
///     TokenView::Normalized,
/// ).unwrap();
///
/// let expected: Bigram<'_> = [b"return", b"IDENT"];
///
/// assert_eq!(iterator.len(), 3);
/// assert_eq!(iterator.next(), Some(expected));
/// assert_eq!(iterator.len(), 2);
/// ```
#[derive(Clone)]
pub struct NgramIter<'tokens, 'src, const N: usize> {
    windows: Windows<'tokens, Token<'src>>,
    view: TokenView,
}

impl<'tokens, 'src, const N: usize> NgramIter<'tokens, 'src, N> {
    /// Constructs a lazy n-gram iterator over a token slice.
    ///
    /// The token slice is borrowed without modification.
    ///
    /// The supplied token projection is applied independently
    /// to every token in each emitted window.
    ///
    /// # Errors
    ///
    /// Returns [`LexicalError::InvalidNgramWidth`] when `N`
    /// equals zero.
    ///
    /// Positive widths greater than the available token count
    /// produce empty iterators.
    ///
    /// # Complexity
    ///
    /// Time complexity: `O(1)`.
    ///
    /// Auxiliary space complexity: `O(1)`.
    ///
    /// No heap allocation is performed.
    pub fn new(
        tokens: &'tokens [Token<'src>],
        view: TokenView,
    ) -> LexicalResult<Self> {
        validate_ngram_width(N)?;

        Ok(Self {
            windows: tokens.windows(N),
            view,
        })
    }

    /// Returns the compile-time width of the generated n-grams.
    #[must_use]
    pub const fn width(&self) -> usize {
        N
    }

    /// Returns the token projection used by this iterator.
    #[must_use]
    pub const fn view(&self) -> TokenView {
        self.view
    }

    /// Returns the number of remaining n-gram windows.
    ///
    /// This value accounts for windows already consumed from
    /// either end of the iterator.
    #[must_use]
    pub fn remaining(&self) -> usize {
        self.windows.len()
    }

    /// Returns whether all available windows have been consumed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.remaining() == 0
    }

    /// Projects one consecutive token window into an ordered
    /// fixed-width array of borrowed byte slices.
    ///
    /// This function is private because the iterator guarantees
    /// that every supplied window contains exactly `N` tokens.
    fn project_window(
        window: &[Token<'src>],
        view: TokenView,
    ) -> Ngram<'src, N> {
        array::from_fn(|index| window[index].project(view))
    }
}

// -----------------------------------------------------------------------------
// Forward traversal
// -----------------------------------------------------------------------------

impl<'src, const N: usize> Iterator for NgramIter<'_, 'src, N> {
    type Item = Ngram<'src, N>;

    /// Returns the next consecutive projected n-gram.
    ///
    /// Consecutive calls advance by exactly one token position.
    ///
    /// Returns `None` when no remaining windows exist.
    fn next(&mut self) -> Option<Self::Item> {
        let view = self.view;

        self.windows
            .next()
            .map(|window| Self::project_window(window, view))
    }

    /// Returns exact lower and upper bounds for the number
    /// of remaining n-grams.
    fn size_hint(&self) -> (usize, Option<usize>) {
        self.windows.size_hint()
    }

    /// Returns the n-th remaining n-gram.
    ///
    /// Skipped windows are not projected into n-gram keys.
    ///
    /// Returns `None` and exhausts the iterator when the
    /// requested position is outside the remaining sequence.
    fn nth(&mut self, index: usize) -> Option<Self::Item> {
        let view = self.view;

        self.windows
            .nth(index)
            .map(|window| Self::project_window(window, view))
    }

    /// Returns the exact number of remaining n-grams.
    ///
    /// This operation consumes the iterator without
    /// constructing individual projected n-gram keys.
    fn count(self) -> usize {
        self.windows.len()
    }

    /// Returns the last remaining n-gram.
    ///
    /// Earlier windows are not projected.
    fn last(self) -> Option<Self::Item> {
        let view = self.view;

        self.windows
            .last()
            .map(|window| Self::project_window(window, view))
    }
}

// -----------------------------------------------------------------------------
// Reverse traversal
// -----------------------------------------------------------------------------

impl<const N: usize> DoubleEndedIterator for NgramIter<'_, '_, N> {
    /// Returns the next n-gram from the end of the remaining
    /// window sequence.
    ///
    /// Token order within the returned n-gram is preserved.
    ///
    /// Reverse traversal reverses window order rather than
    /// the internal order of tokens within each window.
    fn next_back(&mut self) -> Option<Self::Item> {
        let view = self.view;

        self.windows
            .next_back()
            .map(|window| Self::project_window(window, view))
    }

    /// Returns the n-th remaining n-gram from the end.
    ///
    /// Skipped windows are not projected.
    fn nth_back(&mut self, index: usize) -> Option<Self::Item> {
        let view = self.view;

        self.windows
            .nth_back(index)
            .map(|window| Self::project_window(window, view))
    }
}

// -----------------------------------------------------------------------------
// Exact cardinality
// -----------------------------------------------------------------------------

impl<const N: usize> ExactSizeIterator for NgramIter<'_, '_, N> {
    /// Returns the exact number of remaining n-gram windows.
    fn len(&self) -> usize {
        self.windows.len()
    }
}

// -----------------------------------------------------------------------------
// Stable exhaustion
// -----------------------------------------------------------------------------

impl<const N: usize> FusedIterator for NgramIter<'_, '_, N> {}

// -----------------------------------------------------------------------------
// Privacy-conscious diagnostics
// -----------------------------------------------------------------------------

impl<const N: usize> fmt::Debug for NgramIter<'_, '_, N> {
    /// Formats aggregate iterator metadata without including
    /// original source-code or token contents.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("NgramIter")
            .field("width", &N)
            .field("view", &self.view)
            .field("remaining", &self.remaining())
            .finish()
    }
}

// -----------------------------------------------------------------------------
// Generic iterator construction
// -----------------------------------------------------------------------------

/// Constructs a consecutive n-gram iterator over lexical tokens.
///
/// This function provides a functional interface to
/// [`NgramIter::new`].
///
/// The returned iterator borrows the original token
/// descriptor slice and emits borrowed token keys.
///
/// # Errors
///
/// Returns [`LexicalError::InvalidNgramWidth`] when `N`
/// equals zero.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::{TokenView, tokenize};
/// use aivora_lexical::ngram::ngrams;
///
/// let representation = tokenize("a + b").unwrap();
///
/// let iterator = ngrams::<2>(
///     representation.tokens(),
///     TokenView::Normalized,
/// ).unwrap();
///
/// assert_eq!(iterator.count(), 2);
/// ```
pub fn ngrams<'tokens, 'src, const N: usize>(
    tokens: &'tokens [Token<'src>],
    view: TokenView,
) -> LexicalResult<NgramIter<'tokens, 'src, N>> {
    NgramIter::new(tokens, view)
}

/// Constructs consecutive n-grams over a complete lexical
/// representation.
///
/// N-grams operate over the complete emitted token stream
/// and may cross lexical line boundaries.
///
/// This function does not tokenize source code again or
/// construct intermediate projected token collections.
///
/// # Errors
///
/// Returns [`LexicalError::InvalidNgramWidth`] when `N`
/// equals zero.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::{TokenView, tokenize};
/// use aivora_lexical::ngram::representation_ngrams;
///
/// let representation = tokenize("a\nb").unwrap();
///
/// let mut iterator = representation_ngrams::<2>(
///     &representation,
///     TokenView::Raw,
/// ).unwrap();
///
/// let expected: [&[u8]; 2] = [b"a", b"b"];
///
/// assert_eq!(iterator.next(), Some(expected));
/// assert_eq!(iterator.next(), None);
/// ```
pub fn representation_ngrams<'tokens, 'src, const N: usize>(
    representation: &'tokens LexicalRepresentation<'src>,
    view: TokenView,
) -> LexicalResult<NgramIter<'tokens, 'src, N>> {
    ngrams(representation.tokens(), view)
}

// -----------------------------------------------------------------------------
// Canonical specialized constructors
// -----------------------------------------------------------------------------

/// Constructs consecutive single-token n-grams.
///
/// Each emitted unigram contains one projected lexical token.
///
/// Because the width is fixed and strictly positive, this
/// constructor cannot fail due to n-gram width validation.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::{TokenView, tokenize};
/// use aivora_lexical::ngram::unigrams;
///
/// let representation = tokenize("return x").unwrap();
///
/// let result: Vec<_> = unigrams(
///     representation.tokens(),
///     TokenView::Normalized,
/// ).collect();
///
/// let expected: [[&[u8]; 1]; 2] = [
///     [b"return"],
///     [b"IDENT"],
/// ];
///
/// assert_eq!(result, expected);
/// ```
#[must_use]
pub fn unigrams<'tokens, 'src>(
    tokens: &'tokens [Token<'src>],
    view: TokenView,
) -> NgramIter<'tokens, 'src, UNIGRAM_WIDTH> {
    NgramIter {
        windows: tokens.windows(UNIGRAM_WIDTH),
        view,
    }
}

/// Constructs consecutive overlapping two-token n-grams.
///
/// The constructor uses a fixed positive width and requires
/// no runtime width validation.
///
/// Empty and single-token inputs produce empty iterators.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::{TokenView, tokenize};
/// use aivora_lexical::ngram::bigrams;
///
/// let representation = tokenize("x + y").unwrap();
///
/// let result: Vec<_> = bigrams(
///     representation.tokens(),
///     TokenView::Raw,
/// ).collect();
///
/// let expected: [[&[u8]; 2]; 2] = [
///     [b"x", b"+"],
///     [b"+", b"y"],
/// ];
///
/// assert_eq!(result, expected);
/// ```
#[must_use]
pub fn bigrams<'tokens, 'src>(
    tokens: &'tokens [Token<'src>],
    view: TokenView,
) -> NgramIter<'tokens, 'src, BIGRAM_WIDTH> {
    NgramIter {
        windows: tokens.windows(BIGRAM_WIDTH),
        view,
    }
}

/// Constructs consecutive overlapping three-token n-grams.
///
/// The constructor uses a fixed positive width and requires
/// no runtime width validation.
///
/// Inputs containing fewer than three tokens produce empty
/// iterators.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::{TokenView, tokenize};
/// use aivora_lexical::ngram::trigrams;
///
/// let representation = tokenize("return x * x").unwrap();
///
/// let result: Vec<_> = trigrams(
///     representation.tokens(),
///     TokenView::Normalized,
/// ).collect();
///
/// let expected: [[&[u8]; 3]; 2] = [
///     [b"return", b"IDENT", b"*"],
///     [b"IDENT", b"*", b"IDENT"],
/// ];
///
/// assert_eq!(result, expected);
/// ```
#[must_use]
pub fn trigrams<'tokens, 'src>(
    tokens: &'tokens [Token<'src>],
    view: TokenView,
) -> NgramIter<'tokens, 'src, TRIGRAM_WIDTH> {
    NgramIter {
        windows: tokens.windows(TRIGRAM_WIDTH),
        view,
    }
}

// -----------------------------------------------------------------------------
// Compile-time representation invariants
// -----------------------------------------------------------------------------

const _: () = {
    assert!(UNIGRAM_WIDTH == 1);
    assert!(BIGRAM_WIDTH == 2);
    assert!(TRIGRAM_WIDTH == 3);

    let token_size = core::mem::size_of::<TokenKey<'static>>();

    assert!(core::mem::size_of::<Unigram<'static>>() == token_size);

    assert!(
        core::mem::size_of::<Bigram<'static>>() == token_size * BIGRAM_WIDTH
    );

    assert!(
        core::mem::size_of::<Trigram<'static>>() == token_size * TRIGRAM_WIDTH
    );
};

// -----------------------------------------------------------------------------
// Unit tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::{BTreeMap, BTreeSet};

    use aivora_lexer::{MAX_SOURCE_BYTES, TokenKind, tokenize};

    // -------------------------------------------------------------------------
    // Independent analytical fixtures
    // -------------------------------------------------------------------------

    const RAW_BIGRAMS: [Bigram<'static>; 3] =
        [[b"return", b"x"], [b"x", b"*"], [b"*", b"x"]];

    const NORMALIZED_BIGRAMS: [Bigram<'static>; 3] =
        [[b"return", b"IDENT"], [b"IDENT", b"*"], [b"*", b"IDENT"]];

    const RAW_TRIGRAMS: [Trigram<'static>; 2] =
        [[b"return", b"x", b"*"], [b"x", b"*", b"x"]];

    const NORMALIZED_TRIGRAMS: [Trigram<'static>; 2] =
        [[b"return", b"IDENT", b"*"], [b"IDENT", b"*", b"IDENT"]];

    const TOKEN_VIEWS: [TokenView; 2] = [TokenView::Raw, TokenView::Normalized];

    /// Constructs an independent reference representation.
    ///
    /// This implementation deliberately materializes projected
    /// tokens before constructing standard slice windows.
    ///
    /// It is used exclusively for test verification.
    fn reference_ngrams<'src>(
        tokens: &[Token<'src>],
        width: usize,
        view: TokenView,
    ) -> Vec<Vec<TokenKey<'src>>> {
        let projected: Vec<TokenKey<'src>> =
            tokens.iter().map(|token| token.project(view)).collect();

        projected
            .windows(width)
            .map(|window| window.to_vec())
            .collect()
    }

    /// Compares fixed-width output with the independently
    /// materialized reference representation.
    fn assert_reference_parity<const N: usize>(
        tokens: &[Token<'_>],
        view: TokenView,
    ) {
        let expected = reference_ngrams(tokens, N, view);

        let actual: Vec<_> = ngrams::<N>(tokens, view)
            .expect("positive width must be valid")
            .map(|key| key.to_vec())
            .collect();

        assert_eq!(actual, expected);
    }

    // -------------------------------------------------------------------------
    // Cardinality validation
    // -------------------------------------------------------------------------

    #[test]
    fn canonical_width_constants() {
        assert_eq!(UNIGRAM_WIDTH, 1);
        assert_eq!(BIGRAM_WIDTH, 2);
        assert_eq!(TRIGRAM_WIDTH, 3);
    }

    #[test]
    fn zero_width_is_rejected() {
        assert!(matches!(
            ngram_count(10, 0),
            Err(LexicalError::InvalidNgramWidth)
        ));
    }

    #[test]
    fn zero_width_and_empty_input_are_rejected() {
        assert!(matches!(
            ngram_count(0, 0),
            Err(LexicalError::InvalidNgramWidth)
        ));
    }

    #[test]
    fn empty_input_has_no_positive_width_windows() {
        for width in [1, 2, 3, 4, usize::MAX] {
            assert_eq!(ngram_count(0, width).unwrap(), 0);
        }
    }

    #[test]
    fn unigram_cardinality_equals_token_count() {
        for count in 0..=255 {
            assert_eq!(ngram_count(count, 1).unwrap(), count);
        }
    }

    #[test]
    fn bigram_cardinality() {
        assert_eq!(ngram_count(0, 2).unwrap(), 0);
        assert_eq!(ngram_count(1, 2).unwrap(), 0);
        assert_eq!(ngram_count(2, 2).unwrap(), 1);
        assert_eq!(ngram_count(4, 2).unwrap(), 3);
        assert_eq!(ngram_count(10, 2).unwrap(), 9);
    }

    #[test]
    fn trigram_cardinality() {
        assert_eq!(ngram_count(0, 3).unwrap(), 0);
        assert_eq!(ngram_count(1, 3).unwrap(), 0);
        assert_eq!(ngram_count(2, 3).unwrap(), 0);
        assert_eq!(ngram_count(3, 3).unwrap(), 1);
        assert_eq!(ngram_count(10, 3).unwrap(), 8);
    }

    #[test]
    fn width_equal_to_token_count_produces_one_window() {
        for width in 1..=255 {
            assert_eq!(ngram_count(width, width).unwrap(), 1);
        }
    }

    #[test]
    fn width_greater_than_token_count_produces_no_windows() {
        assert_eq!(ngram_count(3, 4).unwrap(), 0);

        assert_eq!(ngram_count(10, usize::MAX).unwrap(), 0);
    }

    #[test]
    fn maximum_token_count_does_not_overflow() {
        assert_eq!(ngram_count(usize::MAX, 1).unwrap(), usize::MAX);

        assert_eq!(ngram_count(usize::MAX, 2).unwrap(), usize::MAX - 1);
    }

    #[test]
    fn maximum_width_does_not_underflow() {
        assert_eq!(ngram_count(usize::MAX, usize::MAX).unwrap(), 1);

        assert_eq!(ngram_count(usize::MAX - 1, usize::MAX).unwrap(), 0);
    }

    #[test]
    fn fixed_width_cardinality_matches_dynamic_width() {
        for count in 0..=255 {
            assert_eq!(
                fixed_ngram_count::<1>(count).unwrap(),
                ngram_count(count, 1).unwrap()
            );

            assert_eq!(
                fixed_ngram_count::<2>(count).unwrap(),
                ngram_count(count, 2).unwrap()
            );

            assert_eq!(
                fixed_ngram_count::<3>(count).unwrap(),
                ngram_count(count, 3).unwrap()
            );
        }
    }

    #[test]
    fn fixed_zero_width_is_rejected() {
        assert!(matches!(
            fixed_ngram_count::<0>(10),
            Err(LexicalError::InvalidNgramWidth)
        ));
    }

    #[test]
    fn cardinality_is_available_at_compile_time() {
        const COUNT: LexicalResult<usize> = fixed_ngram_count::<3>(10);

        assert_eq!(COUNT.unwrap(), 8);
    }

    #[test]
    fn exhaustive_small_cardinality_domain() {
        let tokens = [0_u8; 255];

        for count in 0..=255 {
            for width in 1..=255 {
                let expected = tokens[..count].windows(width).len();

                assert_eq!(
                    ngram_count(count, width).unwrap(),
                    expected,
                    "count={count}, width={width}"
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // Canonical key representations
    // -------------------------------------------------------------------------

    #[test]
    fn unigram_contains_one_token() {
        let key: Unigram<'_> = [b"return"];

        assert_eq!(key.len(), 1);
        assert_eq!(key[0], b"return");
    }

    #[test]
    fn bigram_contains_two_ordered_tokens() {
        let key: Bigram<'_> = [b"return", b"IDENT"];

        assert_eq!(key.len(), 2);
        assert_eq!(key[0], b"return");
        assert_eq!(key[1], b"IDENT");
    }

    #[test]
    fn trigram_contains_three_ordered_tokens() {
        let key: Trigram<'_> = [b"IDENT", b"+", b"NUMBER"];

        assert_eq!(key.len(), 3);
        assert_eq!(key[0], b"IDENT");
        assert_eq!(key[1], b"+");
        assert_eq!(key[2], b"NUMBER");
    }

    #[test]
    fn key_size_matches_borrowed_slice_storage() {
        let token_size = core::mem::size_of::<TokenKey<'static>>();

        assert_eq!(core::mem::size_of::<Unigram<'static>>(), token_size);

        assert_eq!(core::mem::size_of::<Bigram<'static>>(), token_size * 2);

        assert_eq!(core::mem::size_of::<Trigram<'static>>(), token_size * 3);
    }

    #[test]
    fn token_boundaries_prevent_concatenation_collisions() {
        let first: Bigram<'_> = [b"ab", b"c"];
        let second: Bigram<'_> = [b"a", b"bc"];

        assert_ne!(first, second);
    }

    #[test]
    fn token_order_affects_key_identity() {
        let first: Bigram<'_> = [b"a", b"b"];
        let second: Bigram<'_> = [b"b", b"a"];

        assert_ne!(first, second);
    }

    #[test]
    fn repeated_token_positions_are_preserved() {
        let first: Trigram<'_> = [b"a", b"a", b"b"];
        let second: Trigram<'_> = [b"a", b"b", b"a"];

        assert_ne!(first, second);
    }

    #[test]
    fn equal_keys_from_distinct_buffers_compare_equally() {
        let first = Vec::from(&b"alpha"[..]);
        let second = Vec::from(&b"alpha"[..]);

        assert_ne!(first.as_ptr(), second.as_ptr());

        let key_a: Bigram<'_> = [first.as_slice(), b"+"];

        let key_b: Bigram<'_> = [second.as_slice(), b"+"];

        assert_eq!(key_a, key_b);
    }

    #[test]
    fn ordered_keys_support_standard_sets() {
        let first: Bigram<'_> = [b"a", b"b"];
        let second: Bigram<'_> = [b"b", b"a"];

        let mut keys = BTreeSet::new();

        keys.insert(first);
        keys.insert(second);
        keys.insert(first);

        assert_eq!(keys.len(), 2);
    }

    #[test]
    fn ordered_keys_support_frequency_maps() {
        let key: Bigram<'_> = [b"a", b"b"];

        let mut counts = BTreeMap::new();

        *counts.entry(key).or_insert(0_u64) += 1;
        *counts.entry(key).or_insert(0_u64) += 1;

        assert_eq!(counts.get(&key), Some(&2));
        assert_eq!(counts.len(), 1);
    }

    // -------------------------------------------------------------------------
    // Iterator construction
    // -------------------------------------------------------------------------

    #[test]
    fn zero_width_iterator_is_rejected() {
        let representation = tokenize("a + b").unwrap();

        assert!(matches!(
            NgramIter::<0>::new(representation.tokens(), TokenView::Raw,),
            Err(LexicalError::InvalidNgramWidth)
        ));
    }

    #[test]
    fn zero_width_empty_iterator_is_rejected() {
        assert!(matches!(
            NgramIter::<0>::new(&[], TokenView::Raw),
            Err(LexicalError::InvalidNgramWidth)
        ));
    }

    #[test]
    fn empty_positive_width_iterator_is_valid() {
        let iterator = NgramIter::<2>::new(&[], TokenView::Raw).unwrap();

        assert_eq!(iterator.len(), 0);
        assert!(iterator.is_empty());
    }

    #[test]
    fn iterator_preserves_configured_width() {
        let iterator = NgramIter::<3>::new(&[], TokenView::Raw).unwrap();

        assert_eq!(iterator.width(), 3);
    }

    #[test]
    fn iterator_preserves_raw_projection() {
        let iterator = NgramIter::<2>::new(&[], TokenView::Raw).unwrap();

        assert_eq!(iterator.view(), TokenView::Raw);
    }

    #[test]
    fn iterator_preserves_normalized_projection() {
        let iterator = NgramIter::<2>::new(&[], TokenView::Normalized).unwrap();

        assert_eq!(iterator.view(), TokenView::Normalized);
    }

    #[test]
    fn specialized_constructors_accept_empty_inputs() {
        for view in TOKEN_VIEWS {
            assert_eq!(unigrams(&[], view).count(), 0);
            assert_eq!(bigrams(&[], view).count(), 0);
            assert_eq!(trigrams(&[], view).count(), 0);
        }
    }

    // -------------------------------------------------------------------------
    // Canonical raw and normalized projections
    // -------------------------------------------------------------------------

    #[test]
    fn raw_unigram_projection() {
        let representation = tokenize("return x").unwrap();

        let expected: [Unigram<'_>; 2] = [[b"return"], [b"x"]];

        let actual: Vec<_> =
            unigrams(representation.tokens(), TokenView::Raw).collect();

        assert_eq!(actual, expected);
    }

    #[test]
    fn normalized_unigram_projection() {
        let representation = tokenize("return x").unwrap();

        let expected: [Unigram<'_>; 2] = [[b"return"], [b"IDENT"]];

        let actual: Vec<_> =
            unigrams(representation.tokens(), TokenView::Normalized).collect();

        assert_eq!(actual, expected);
    }

    #[test]
    fn exact_raw_bigram_sequence() {
        let representation = tokenize("return x * x").unwrap();

        let actual: Vec<_> =
            bigrams(representation.tokens(), TokenView::Raw).collect();

        assert_eq!(actual, RAW_BIGRAMS);
    }

    #[test]
    fn exact_normalized_bigram_sequence() {
        let representation = tokenize("return x * x").unwrap();

        let actual: Vec<_> =
            bigrams(representation.tokens(), TokenView::Normalized).collect();

        assert_eq!(actual, NORMALIZED_BIGRAMS);
    }

    #[test]
    fn exact_raw_trigram_sequence() {
        let representation = tokenize("return x * x").unwrap();

        let actual: Vec<_> =
            trigrams(representation.tokens(), TokenView::Raw).collect();

        assert_eq!(actual, RAW_TRIGRAMS);
    }

    #[test]
    fn exact_normalized_trigram_sequence() {
        let representation = tokenize("return x * x").unwrap();

        let actual: Vec<_> =
            trigrams(representation.tokens(), TokenView::Normalized).collect();

        assert_eq!(actual, NORMALIZED_TRIGRAMS);
    }

    #[test]
    fn identifier_renaming_preserves_normalized_ngrams() {
        let first = tokenize("return x * x").unwrap();
        let second = tokenize("return n * n").unwrap();

        assert!(
            bigrams(first.tokens(), TokenView::Normalized)
                .eq(bigrams(second.tokens(), TokenView::Normalized,))
        );

        assert!(
            trigrams(first.tokens(), TokenView::Normalized)
                .eq(trigrams(second.tokens(), TokenView::Normalized,))
        );
    }

    #[test]
    fn identifier_renaming_changes_raw_ngrams() {
        let first = tokenize("return x * x").unwrap();
        let second = tokenize("return n * n").unwrap();

        assert!(
            !bigrams(first.tokens(), TokenView::Raw)
                .eq(bigrams(second.tokens(), TokenView::Raw,))
        );
    }

    #[test]
    fn numerical_literals_normalize_in_both_views() {
        let representation = tokenize("x + 42").unwrap();

        let raw: [Bigram<'_>; 2] = [[b"x", b"+"], [b"+", b"NUMBER"]];

        let normalized: [Bigram<'_>; 2] = [[b"IDENT", b"+"], [b"+", b"NUMBER"]];

        assert!(bigrams(representation.tokens(), TokenView::Raw).eq(raw));

        assert!(
            bigrams(representation.tokens(), TokenView::Normalized,)
                .eq(normalized)
        );
    }

    #[test]
    fn string_literals_normalize_in_both_views() {
        let representation = tokenize("return 'hello'").unwrap();

        let expected: Bigram<'_> = [b"return", b"STRING"];

        for view in TOKEN_VIEWS {
            assert_eq!(
                bigrams(representation.tokens(), view).next(),
                Some(expected)
            );
        }
    }

    #[test]
    fn literal_value_changes_preserve_ngrams() {
        let first = tokenize("x = 42").unwrap();
        let second = tokenize("x = 999").unwrap();

        for view in TOKEN_VIEWS {
            assert!(
                bigrams(first.tokens(), view)
                    .eq(bigrams(second.tokens(), view))
            );
        }
    }

    #[test]
    fn multi_byte_operators_remain_complete_tokens() {
        let representation = tokenize("x **= 2").unwrap();

        let expected: Trigram<'_> = [b"IDENT", b"**=", b"NUMBER"];

        assert_eq!(
            trigrams(representation.tokens(), TokenView::Normalized,).next(),
            Some(expected)
        );
    }

    // -------------------------------------------------------------------------
    // Unicode and original byte references
    // -------------------------------------------------------------------------

    #[test]
    fn raw_unicode_identifier_spelling_is_preserved() {
        let representation = tokenize("café + π").unwrap();

        let expected: Trigram<'_> = ["café".as_bytes(), b"+", "π".as_bytes()];

        assert_eq!(
            trigrams(representation.tokens(), TokenView::Raw,).next(),
            Some(expected)
        );
    }

    #[test]
    fn unicode_identifiers_normalize_to_identifier_keys() {
        let representation = tokenize("café + π").unwrap();

        let expected: Trigram<'_> = [b"IDENT", b"+", b"IDENT"];

        assert_eq!(
            trigrams(representation.tokens(), TokenView::Normalized,).next(),
            Some(expected)
        );
    }

    #[test]
    fn unicode_fallback_symbols_remain_complete_keys() {
        let representation = tokenize("x 💡 y").unwrap();

        let expected: Trigram<'_> = [b"x", "💡".as_bytes(), b"y"];

        assert_eq!(
            trigrams(representation.tokens(), TokenView::Raw,).next(),
            Some(expected)
        );
    }

    #[test]
    fn raw_token_bytes_remain_borrowed() {
        let source = String::from("alpha + beta");

        let representation = tokenize(&source).unwrap();

        let key = bigrams(representation.tokens(), TokenView::Raw)
            .next()
            .unwrap();

        assert!(core::ptr::eq(key[0], representation.tokens()[0].raw(),));

        assert_eq!(key[0].as_ptr(), source.as_bytes().as_ptr());
    }

    #[test]
    fn overlapping_windows_reference_same_source_token() {
        let source = String::from("alpha beta gamma");

        let representation = tokenize(&source).unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        let first = iterator.next().unwrap();
        let second = iterator.next().unwrap();

        assert!(core::ptr::eq(first[1], second[0]));
    }

    #[test]
    fn emitted_keys_outlive_iterator_state() {
        let source = String::from("alpha beta");

        let representation = tokenize(&source).unwrap();

        let key = {
            let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

            iterator.next().unwrap()
        };

        let expected: Bigram<'_> = [b"alpha", b"beta"];

        assert_eq!(key, expected);
    }

    #[test]
    fn emitted_keys_outlive_token_descriptor_storage() {
        let source = String::from("alpha beta");

        let key = {
            let representation = tokenize(&source).unwrap();

            bigrams(representation.tokens(), TokenView::Raw)
                .next()
                .unwrap()
        };

        let expected: Bigram<'_> = [b"alpha", b"beta"];

        assert_eq!(key, expected);
    }

    // -------------------------------------------------------------------------
    // Lexical line boundaries
    // -------------------------------------------------------------------------

    #[test]
    fn bigrams_cross_lexical_line_boundaries() {
        let representation = tokenize("a\nb").unwrap();

        assert_eq!(representation.line_count(), 2);

        let expected: Bigram<'_> = [b"a", b"b"];

        assert_eq!(
            bigrams(representation.tokens(), TokenView::Raw,).next(),
            Some(expected)
        );
    }

    #[test]
    fn trigrams_cross_multiple_lexical_lines() {
        let representation = tokenize("a\nb\nc").unwrap();

        assert_eq!(representation.line_count(), 3);

        let expected: Trigram<'_> = [b"a", b"b", b"c"];

        assert_eq!(
            trigrams(representation.tokens(), TokenView::Raw,).next(),
            Some(expected)
        );
    }

    #[test]
    fn empty_lines_do_not_interrupt_ngrams() {
        let representation = tokenize("a\n\n\nb").unwrap();

        let expected: Bigram<'_> = [b"a", b"b"];

        assert_eq!(
            bigrams(representation.tokens(), TokenView::Raw,).next(),
            Some(expected)
        );
    }

    #[test]
    fn comments_do_not_interrupt_ngrams() {
        let representation = tokenize("a # comment\nb").unwrap();

        let expected: Bigram<'_> = [b"a", b"b"];

        assert_eq!(
            bigrams(representation.tokens(), TokenView::Raw,).next(),
            Some(expected)
        );
    }

    #[test]
    fn crlf_does_not_introduce_additional_tokens() {
        let representation = tokenize("a\r\nb").unwrap();

        assert_eq!(representation.line_count(), 2);

        let expected: Bigram<'_> = [b"a", b"b"];

        assert_eq!(
            bigrams(representation.tokens(), TokenView::Raw,).next(),
            Some(expected)
        );
    }

    #[test]
    fn multiline_strings_remain_single_ngram_elements() {
        let representation = tokenize("x = '''a\nb\nc'''").unwrap();

        let expected: Trigram<'_> = [b"IDENT", b"=", b"STRING"];

        assert_eq!(representation.token_count(), 3);
        assert_eq!(representation.line_count(), 1);

        assert_eq!(
            trigrams(representation.tokens(), TokenView::Normalized,).next(),
            Some(expected)
        );
    }

    // -------------------------------------------------------------------------
    // Short and empty input behavior
    // -------------------------------------------------------------------------

    #[test]
    fn empty_source_produces_no_ngrams() {
        let representation = tokenize("").unwrap();

        for view in TOKEN_VIEWS {
            assert_eq!(bigrams(representation.tokens(), view).count(), 0);

            assert_eq!(trigrams(representation.tokens(), view).count(), 0);
        }
    }

    #[test]
    fn comment_only_source_produces_no_ngrams() {
        let representation = tokenize("# ignored comment").unwrap();

        for view in TOKEN_VIEWS {
            assert_eq!(unigrams(representation.tokens(), view).count(), 0);
        }
    }

    #[test]
    fn single_token_produces_one_unigram() {
        let representation = tokenize("x").unwrap();

        assert_eq!(
            unigrams(representation.tokens(), TokenView::Normalized,).count(),
            1
        );
    }

    #[test]
    fn single_token_produces_no_bigrams() {
        let representation = tokenize("x").unwrap();

        assert!(
            bigrams(representation.tokens(), TokenView::Normalized,).is_empty()
        );
    }

    #[test]
    fn two_tokens_produce_no_trigrams() {
        let representation = tokenize("return x").unwrap();

        assert!(
            trigrams(representation.tokens(), TokenView::Normalized,)
                .is_empty()
        );
    }

    #[test]
    fn exact_width_produces_one_window() {
        let representation = tokenize("x + y").unwrap();

        assert_eq!(
            trigrams(representation.tokens(), TokenView::Raw,).count(),
            1
        );
    }

    #[test]
    fn generic_width_four_is_supported() {
        let representation = tokenize("a b c d e").unwrap();

        let expected: [Ngram<'_, 4>; 2] =
            [[b"a", b"b", b"c", b"d"], [b"b", b"c", b"d", b"e"]];

        assert!(
            ngrams::<4>(representation.tokens(), TokenView::Raw,)
                .unwrap()
                .eq(expected)
        );
    }

    #[test]
    fn positive_width_above_token_count_is_supported() {
        let representation = tokenize("a b c").unwrap();

        let iterator =
            ngrams::<16>(representation.tokens(), TokenView::Raw).unwrap();

        assert!(iterator.is_empty());
    }

    // -------------------------------------------------------------------------
    // Forward and reverse traversal
    // -------------------------------------------------------------------------

    #[test]
    fn forward_traversal_preserves_window_order() {
        let representation = tokenize("return x * x").unwrap();

        assert!(
            bigrams(representation.tokens(), TokenView::Raw,).eq(RAW_BIGRAMS)
        );
    }

    #[test]
    fn reverse_traversal_preserves_internal_token_order() {
        let representation = tokenize("return x * x").unwrap();

        assert!(
            bigrams(representation.tokens(), TokenView::Raw,)
                .rev()
                .eq(RAW_BIGRAMS.into_iter().rev())
        );
    }

    #[test]
    fn bidirectional_traversal_does_not_duplicate_windows() {
        let representation = tokenize("return x * x").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.next(), Some(RAW_BIGRAMS[0]));

        assert_eq!(iterator.next_back(), Some(RAW_BIGRAMS[2]));

        assert_eq!(iterator.next(), Some(RAW_BIGRAMS[1]));

        assert_eq!(iterator.next(), None);
        assert_eq!(iterator.next_back(), None);
    }

    #[test]
    fn exact_size_is_updated_after_forward_traversal() {
        let representation = tokenize("a b c d").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.len(), 3);

        assert!(iterator.next().is_some());
        assert_eq!(iterator.len(), 2);

        assert!(iterator.next().is_some());
        assert_eq!(iterator.len(), 1);
    }

    #[test]
    fn exact_size_is_updated_after_reverse_traversal() {
        let representation = tokenize("a b c d").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.len(), 3);

        assert!(iterator.next_back().is_some());
        assert_eq!(iterator.len(), 2);

        assert!(iterator.next_back().is_some());
        assert_eq!(iterator.len(), 1);
    }

    #[test]
    fn size_hint_is_always_exact() {
        let representation = tokenize("a b c d").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.size_hint(), (3, Some(3)));

        assert!(iterator.next().is_some());

        assert_eq!(iterator.size_hint(), (2, Some(2)));

        assert!(iterator.next_back().is_some());

        assert_eq!(iterator.size_hint(), (1, Some(1)));

        assert!(iterator.next().is_some());

        assert_eq!(iterator.size_hint(), (0, Some(0)));
    }

    #[test]
    fn remaining_matches_exact_size() {
        let representation = tokenize("a b c d").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.remaining(), iterator.len());

        assert!(iterator.next().is_some());

        assert_eq!(iterator.remaining(), iterator.len());
    }

    #[test]
    fn exhaustion_updates_empty_state() {
        let representation = tokenize("a b").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert!(!iterator.is_empty());

        assert!(iterator.next().is_some());

        assert!(iterator.is_empty());
    }

    #[test]
    fn iterator_exhaustion_is_fused() {
        let representation = tokenize("a b").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert!(iterator.next().is_some());

        for _ in 0..10 {
            assert_eq!(iterator.next(), None);
            assert_eq!(iterator.next_back(), None);
        }
    }

    // -------------------------------------------------------------------------
    // Optimized iterator operations
    // -------------------------------------------------------------------------

    #[test]
    fn nth_returns_requested_window() {
        let representation = tokenize("return x * x").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.nth(1), Some(RAW_BIGRAMS[1]));
        assert_eq!(iterator.len(), 1);

        assert_eq!(iterator.next(), Some(RAW_BIGRAMS[2]));
    }

    #[test]
    #[allow(
        clippy::iter_nth_zero,
        reason = "Explicitly verifies nth(0) and next() equivalence"
    )]
    fn nth_zero_matches_next() {
        let representation = tokenize("return x * x").unwrap();

        let iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.clone().nth(0), iterator.clone().next());
    }

    #[test]
    fn nth_outside_sequence_exhausts_iterator() {
        let representation = tokenize("a b c").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.nth(2), None);
        assert_eq!(iterator.next(), None);
        assert_eq!(iterator.len(), 0);
    }

    #[test]
    fn maximum_nth_index_is_safe() {
        let representation = tokenize("a b c").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.nth(usize::MAX), None);
        assert!(iterator.is_empty());
    }

    #[test]
    fn nth_back_returns_requested_reverse_window() {
        let representation = tokenize("return x * x").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.nth_back(1), Some(RAW_BIGRAMS[1]));

        assert_eq!(iterator.len(), 1);

        assert_eq!(iterator.next_back(), Some(RAW_BIGRAMS[0]));
    }

    #[test]
    fn nth_back_outside_sequence_exhausts_iterator() {
        let representation = tokenize("a b c").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.nth_back(2), None);
        assert_eq!(iterator.next_back(), None);
        assert_eq!(iterator.len(), 0);
    }

    #[test]
    fn maximum_nth_back_index_is_safe() {
        let representation = tokenize("a b c").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.nth_back(usize::MAX), None);

        assert!(iterator.is_empty());
    }

    #[test]
    fn count_reports_remaining_windows() {
        let representation = tokenize("a b c d").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert!(iterator.next().is_some());

        assert_eq!(iterator.count(), 2);
    }

    #[test]
    fn count_after_reverse_traversal_is_exact() {
        let representation = tokenize("a b c d").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert!(iterator.next_back().is_some());

        assert_eq!(iterator.count(), 2);
    }

    #[test]
    fn last_returns_final_remaining_window() {
        let representation = tokenize("return x * x").unwrap();

        let iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.last(), Some(RAW_BIGRAMS[2]));
    }

    #[test]
    fn last_respects_previous_reverse_consumption() {
        let representation = tokenize("return x * x").unwrap();

        let mut iterator = bigrams(representation.tokens(), TokenView::Raw);

        assert_eq!(iterator.next_back(), Some(RAW_BIGRAMS[2]));

        assert_eq!(iterator.last(), Some(RAW_BIGRAMS[1]));
    }

    #[test]
    fn empty_iterator_has_no_last_window() {
        assert_eq!(bigrams(&[], TokenView::Raw).last(), None);
    }

    // -------------------------------------------------------------------------
    // Iterator cloning and state independence
    // -------------------------------------------------------------------------

    #[test]
    fn cloned_iterator_preserves_traversal_state() {
        let representation = tokenize("return x * x").unwrap();

        let mut original = bigrams(representation.tokens(), TokenView::Raw);

        assert!(original.next().is_some());

        let cloned = original.clone();

        assert!(original.eq(cloned));
    }

    #[test]
    fn cloned_iterators_advance_independently() {
        let representation = tokenize("return x * x").unwrap();

        let mut original = bigrams(representation.tokens(), TokenView::Raw);

        let mut cloned = original.clone();

        assert_eq!(original.next(), Some(RAW_BIGRAMS[0]));

        assert_eq!(original.next(), Some(RAW_BIGRAMS[1]));

        assert_eq!(cloned.next(), Some(RAW_BIGRAMS[0]));

        assert_eq!(original.len(), 1);
        assert_eq!(cloned.len(), 2);
    }

    #[test]
    fn cloned_exhausted_iterator_remains_exhausted() {
        let original = bigrams(&[], TokenView::Raw);

        let mut cloned = original.clone();

        assert_eq!(cloned.next(), None);
        assert_eq!(cloned.next_back(), None);
        assert!(cloned.is_empty());
    }

    // -------------------------------------------------------------------------
    // Constructor equivalence
    // -------------------------------------------------------------------------

    #[test]
    fn specialized_unigrams_match_generic_constructor() {
        let representation = tokenize("return x * x").unwrap();

        for view in TOKEN_VIEWS {
            assert!(
                unigrams(representation.tokens(), view).eq(ngrams::<1>(
                    representation.tokens(),
                    view,
                )
                .unwrap())
            );
        }
    }

    #[test]
    fn specialized_bigrams_match_generic_constructor() {
        let representation = tokenize("return x * x").unwrap();

        for view in TOKEN_VIEWS {
            assert!(
                bigrams(representation.tokens(), view).eq(ngrams::<2>(
                    representation.tokens(),
                    view,
                )
                .unwrap())
            );
        }
    }

    #[test]
    fn specialized_trigrams_match_generic_constructor() {
        let representation = tokenize("return x * x").unwrap();

        for view in TOKEN_VIEWS {
            assert!(
                trigrams(representation.tokens(), view).eq(ngrams::<3>(
                    representation.tokens(),
                    view,
                )
                .unwrap())
            );
        }
    }

    #[test]
    fn representation_constructor_matches_token_constructor() {
        let representation = tokenize("a\nb\nc").unwrap();

        for view in TOKEN_VIEWS {
            assert!(
                representation_ngrams::<2>(&representation, view,)
                    .unwrap()
                    .eq(bigrams(representation.tokens(), view,))
            );
        }
    }

    #[test]
    fn representation_constructor_rejects_zero_width() {
        let representation = tokenize("x").unwrap();

        assert!(matches!(
            representation_ngrams::<0>(&representation, TokenView::Raw,),
            Err(LexicalError::InvalidNgramWidth)
        ));
    }

    // -------------------------------------------------------------------------
    // Independent reference parity
    // -------------------------------------------------------------------------

    #[test]
    fn reference_parity_for_representative_sources() {
        let sources = [
            "",
            " ",
            "# comment",
            "x",
            "x + y",
            "return x * x",
            "def f(x):\n    return x + 1",
            "a\nb\nc",
            "a\r\nb\r\nc",
            "café + π",
            "x = 0xFF",
            "x = 3.14e-10",
            "x = '''first\nsecond'''",
            "x = f'{value}'",
            "a # ignored\nb",
            "a **= 2",
            "x 💡 y",
        ];

        for source in sources {
            let representation = tokenize(source).unwrap();

            for view in TOKEN_VIEWS {
                let tokens = representation.tokens();

                assert_reference_parity::<1>(tokens, view);
                assert_reference_parity::<2>(tokens, view);
                assert_reference_parity::<3>(tokens, view);
                assert_reference_parity::<4>(tokens, view);
            }
        }
    }

    #[test]
    fn exhaustive_small_token_sequence_reference_parity() {
        let vocabulary = [
            Token::new(TokenKind::Identifier, b"x"),
            Token::new(TokenKind::Identifier, b"y"),
            Token::new(TokenKind::Operator, b"+"),
            Token::new(TokenKind::Number, b"42"),
        ];

        // Enumerate all sequences of length zero through six
        // over a four-element token alphabet.

        for length in 0..=6_u32 {
            let combinations = vocabulary.len().pow(length);

            for encoded in 0..combinations {
                let mut remaining = encoded;
                let mut tokens = Vec::new();

                for _ in 0..length {
                    let index = remaining % vocabulary.len();

                    tokens.push(vocabulary[index]);

                    remaining /= vocabulary.len();
                }

                for view in TOKEN_VIEWS {
                    assert_reference_parity::<1>(&tokens, view);

                    assert_reference_parity::<2>(&tokens, view);

                    assert_reference_parity::<3>(&tokens, view);
                }
            }
        }
    }

    #[test]
    fn iterator_cardinality_matches_reference_count() {
        let sources = ["", "x", "a b", "a b c", "a b c d", "return x * x"];

        for source in sources {
            let representation = tokenize(source).unwrap();

            let tokens = representation.tokens();

            assert_eq!(
                unigrams(tokens, TokenView::Raw).count(),
                ngram_count(tokens.len(), 1).unwrap()
            );

            assert_eq!(
                bigrams(tokens, TokenView::Raw).count(),
                ngram_count(tokens.len(), 2).unwrap()
            );

            assert_eq!(
                trigrams(tokens, TokenView::Raw).count(),
                ngram_count(tokens.len(), 3).unwrap()
            );
        }
    }

    // -------------------------------------------------------------------------
    // Maximum supported source input
    // -------------------------------------------------------------------------

    #[test]
    fn maximum_source_length_preserves_window_cardinality() {
        let source = ";".repeat(MAX_SOURCE_BYTES);

        let representation = tokenize(&source).unwrap();

        assert_eq!(representation.token_count(), MAX_SOURCE_BYTES);

        assert_eq!(
            bigrams(representation.tokens(), TokenView::Raw,).count(),
            MAX_SOURCE_BYTES - 1
        );

        assert_eq!(
            trigrams(representation.tokens(), TokenView::Raw,).count(),
            MAX_SOURCE_BYTES - 2
        );
    }

    #[test]
    fn maximum_source_length_supports_complete_traversal() {
        let source = ";".repeat(MAX_SOURCE_BYTES);

        let representation = tokenize(&source).unwrap();

        let expected: Trigram<'_> = [b";", b";", b";"];

        let mut count = 0_usize;

        for key in trigrams(representation.tokens(), TokenView::Normalized) {
            assert_eq!(key, expected);
            count += 1;
        }

        assert_eq!(count, MAX_SOURCE_BYTES - 2);
    }

    // -------------------------------------------------------------------------
    // Determinism and diagnostics
    // -------------------------------------------------------------------------

    #[test]
    fn repeated_generation_is_deterministic() {
        let representation = tokenize("def f(x):\n    return x + 1").unwrap();

        let expected: Vec<_> =
            trigrams(representation.tokens(), TokenView::Normalized).collect();

        for _ in 0..32 {
            assert!(
                trigrams(representation.tokens(), TokenView::Normalized,)
                    .eq(expected.iter().copied())
            );
        }
    }

    #[test]
    fn iterator_debug_contains_aggregate_metadata() {
        let representation = tokenize("a b c").unwrap();

        let iterator = bigrams(representation.tokens(), TokenView::Raw);

        let diagnostic = format!("{iterator:?}");

        assert!(diagnostic.contains("NgramIter"));
        assert!(diagnostic.contains("width: 2"));
        assert!(diagnostic.contains("remaining: 2"));
        assert!(diagnostic.contains("Raw"));
    }

    #[test]
    fn iterator_debug_excludes_original_token_contents() {
        let representation =
            tokenize("private_identifier_example + 42").unwrap();

        let iterator = bigrams(representation.tokens(), TokenView::Raw);

        let diagnostic = format!("{iterator:?}");

        assert!(!diagnostic.contains("private_identifier_example"));
    }

    // -------------------------------------------------------------------------
    // Iterator and key type properties
    // -------------------------------------------------------------------------

    #[test]
    fn iterator_implements_required_standard_traits() {
        fn assert_traits<T>()
        where
            T: Iterator
                + DoubleEndedIterator
                + ExactSizeIterator
                + FusedIterator
                + Clone,
        {
        }

        assert_traits::<NgramIter<'static, 'static, 1>>();
        assert_traits::<NgramIter<'static, 'static, 2>>();
        assert_traits::<NgramIter<'static, 'static, 3>>();
    }

    #[test]
    fn iterator_and_keys_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<Bigram<'static>>();
        assert_send_sync::<Trigram<'static>>();

        assert_send_sync::<NgramIter<'static, 'static, 2>>();
    }

    #[test]
    fn ngram_keys_are_copyable_and_orderable() {
        fn assert_traits<T: Copy + Ord + core::hash::Hash>() {}

        assert_traits::<Unigram<'static>>();
        assert_traits::<Bigram<'static>>();
        assert_traits::<Trigram<'static>>();
    }
}
