//! Deterministic lexical frequency distribution construction.
//!
//! This module transforms canonical lexical observations into
//! ordered sparse frequency distributions compatible with the
//! mathematical primitives provided by `aivora-math`.
//!
//! # Architectural Responsibilities
//!
//! This module defines:
//!
//! - Generic ordered frequency distributions.
//! - Checked frequency accumulation.
//! - Normalized and raw token histograms.
//! - Consecutive bigram histograms.
//! - Consecutive trigram histograms.
//! - Normalized lexical line histograms.
//! - Lexical indentation histograms.
//! - Aggregate histogram metadata.
//!
//! This module does not perform:
//!
//! - Independent lexical analysis.
//! - Independent token normalization.
//! - Mathematical similarity calculations.
//! - Numerical feature vector construction.
//! - Predictive classification.
//!
//! # Frequency Representation
//!
//! Frequency distributions are represented using
//! `BTreeMap<K, u64>`, where `K` is an ordered observation key.
//!
//! Every histogram entry constructed by this module has a
//! strictly positive frequency.
//!
//! Repeated observations increment existing frequency counters.
//! Distinct observations create independent histogram entries.
//!
//! Empty observation streams produce empty distributions.
//!
//! # Deterministic Ordering
//!
//! Histogram keys are ordered using Rust's `Ord` contract.
//!
//! Iteration order is independent of observation insertion order
//! when the resulting key-frequency mapping is equivalent.
//!
//! Byte-slice keys compare referenced byte contents rather than
//! memory addresses.
//!
//! Tuple and sequence keys preserve their internal element
//! boundaries and ordering.
//!
//! # Memory Architecture
//!
//! Token and fixed-width n-gram keys borrow existing lexical
//! token bytes without copying their contents.
//!
//! Variable-width lexical line keys own their sequence of
//! borrowed token descriptors.
//!
//! This permits generated distributions to remain valid after
//! the original lexical token descriptor collection is dropped,
//! provided the referenced source bytes remain valid.
//!
//! Histogram construction allocates storage for distinct keys
//! and their associated frequency counters.
//!
//! The implementation does not claim allocation-free
//! histogram construction.
//!
//! # Allocation Policy
//!
//! Standard `BTreeMap` insertion does not expose recoverable
//! allocation failures through a fallible reservation API.
//!
//! Consequently, allocator failures during ordered-map growth
//! cannot be universally converted into typed lexical errors.
//!
//! Explicit vector reservations used during lexical line
//! construction use fallible reservation interfaces.
//!
//! # Numerical Safety
//!
//! Frequency counters use unsigned 64-bit integers.
//!
//! Counter increments and aggregate frequency accumulation use
//! checked arithmetic.
//!
//! Overflow is reported as a typed representation failure
//! rather than producing wrapped or saturated frequencies.
//!
//! Canonical lexer-generated inputs are bounded by the
//! upstream maximum source-size contract and cannot approach
//! the representable frequency limit.
//!
//! # Privacy
//!
//! Raw token and n-gram histograms may retain original
//! identifier spellings.
//!
//! Histogram keys must not be treated as anonymized data.
//!
//! Standard collection debug output can expose key contents.
//! Callers are responsible for appropriate diagnostic logging.
//!
//! # Dependencies
//!
//! This module uses the Rust Standard Library, canonical
//! lexical representations, local n-gram construction, and
//! the lexical feature extraction error contract.

use std::collections::BTreeMap;

use aivora_lexer::{LexicalRepresentation, Token, TokenView};

use crate::error::{LexicalError, LexicalResult};

use crate::ngram::{Bigram, TokenKey, Trigram, bigrams, trigrams};

// -----------------------------------------------------------------------------
// Canonical frequency representation
// -----------------------------------------------------------------------------

/// Numerical representation of an observation frequency.
///
/// Frequencies count occurrences of a representation key.
///
/// Histograms constructed by this module contain only
/// strictly positive frequency values.
pub type Frequency = u64;

/// Ordered sparse frequency distribution.
///
/// The key type determines the identity of individual
/// observations.
///
/// Ordered traversal provides compatibility with the
/// deterministic comparison primitives in `aivora-math`.
///
/// Because this type is an alias for a standard collection,
/// callers can manually insert zero-valued entries.
///
/// The positive-frequency invariant applies to histograms
/// produced by this module, rather than arbitrary manually
/// constructed maps.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::histogram::{
///     Histogram,
///     build_histogram,
/// };
///
/// let histogram: Histogram<&str> =
///     build_histogram(["a", "b", "a"]).unwrap();
///
/// assert_eq!(histogram.get("a"), Some(&2));
/// assert_eq!(histogram.get("b"), Some(&1));
/// ```
pub type Histogram<K> = BTreeMap<K, Frequency>;

// -----------------------------------------------------------------------------
// Canonical lexical histogram keys
// -----------------------------------------------------------------------------

/// Variable-width normalized lexical line signature.
///
/// Each element references the projected bytes of one
/// lexical token.
///
/// The vector owns the ordered sequence of slice descriptors
/// but does not own or copy the referenced token bytes.
///
/// Token boundaries remain explicit.
///
/// Equality and ordering compare the sequence of token byte
/// contents rather than source-buffer addresses.
///
/// Canonical line histograms contain only nonempty lexical
/// line signatures.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::histogram::LineKey;
///
/// let first: LineKey<'_> = vec![b"ab", b"c"];
/// let second: LineKey<'_> = vec![b"a", b"bc"];
///
/// assert_ne!(first, second);
/// ```
pub type LineKey<'src> = Vec<TokenKey<'src>>;

/// Frequency distribution of projected lexical tokens.
pub type TokenHistogram<'src> = Histogram<TokenKey<'src>>;

/// Frequency distribution of consecutive two-token windows.
pub type BigramHistogram<'src> = Histogram<Bigram<'src>>;

/// Frequency distribution of consecutive three-token windows.
pub type TrigramHistogram<'src> = Histogram<Trigram<'src>>;

/// Frequency distribution of normalized lexical lines.
pub type LineHistogram<'src> = Histogram<LineKey<'src>>;

/// Frequency distribution of lexical indentation levels.
///
/// Each key represents the indentation measurement associated
/// with an emitted nonempty lexical line.
pub type IndentationHistogram = Histogram<u32>;

// -----------------------------------------------------------------------------
// Checked frequency arithmetic
// -----------------------------------------------------------------------------

/// Increments a frequency counter without integer wrapping.
///
/// A failed increment preserves the original counter value.
///
/// # Errors
///
/// Returns [`LexicalError::HistogramCountOverflow`] when the
/// counter already contains [`u64::MAX`].
///
/// # Complexity
///
/// Time complexity: `O(1)`.
///
/// Auxiliary space complexity: `O(1)`.
fn checked_increment(frequency: &mut Frequency) -> LexicalResult<()> {
    *frequency = frequency
        .checked_add(1)
        .ok_or(LexicalError::HistogramCountOverflow)?;

    Ok(())
}

/// Adds two frequency counters without integer wrapping.
///
/// # Errors
///
/// Returns [`LexicalError::HistogramCountOverflow`] when the
/// mathematical sum exceeds the unsigned 64-bit range.
fn checked_frequency_sum(
    first: Frequency,
    second: Frequency,
) -> LexicalResult<Frequency> {
    first
        .checked_add(second)
        .ok_or(LexicalError::HistogramCountOverflow)
}

// -----------------------------------------------------------------------------
// Generic frequency accumulation
// -----------------------------------------------------------------------------

/// Records one observation in an ordered frequency distribution.
///
/// Existing keys have their frequency incremented. Previously
/// unseen keys are inserted with frequency one.
///
/// Explicit zero-frequency entries supplied by the caller
/// become positive when observed.
///
/// The observation key is consumed by this operation.
///
/// # Errors
///
/// Returns [`LexicalError::HistogramCountOverflow`] when an
/// existing frequency cannot be incremented.
///
/// On counter overflow, the original frequency is preserved.
///
/// # Allocation
///
/// Inserting a previously unseen key may allocate internal
/// ordered-map storage.
///
/// Standard `BTreeMap` allocation failures are not exposed
/// through this function's recoverable error interface.
///
/// # Complexity
///
/// Time complexity: `O(log(U + 1))` key comparisons, where
/// `U` is the number of distinct stored keys.
///
/// The cost of comparing individual keys depends on their
/// representation.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::histogram::{
///     Histogram,
///     record_observation,
/// };
///
/// let mut histogram = Histogram::new();
///
/// record_observation(&mut histogram, "alpha").unwrap();
/// record_observation(&mut histogram, "alpha").unwrap();
/// record_observation(&mut histogram, "beta").unwrap();
///
/// assert_eq!(histogram.get("alpha"), Some(&2));
/// assert_eq!(histogram.get("beta"), Some(&1));
/// ```
pub fn record_observation<K: Ord>(
    histogram: &mut Histogram<K>,
    key: K,
) -> LexicalResult<()> {
    let frequency = histogram.entry(key).or_insert(0);

    checked_increment(frequency)
}

/// Constructs an ordered histogram from an observation stream.
///
/// Observations are consumed sequentially and accumulated into
/// a sparse ordered frequency distribution.
///
/// No intermediate collection of all observations is required.
///
/// Every resulting frequency is strictly positive.
///
/// Empty observation streams produce empty histograms.
///
/// # Errors
///
/// Returns [`LexicalError::HistogramCountOverflow`] if any
/// individual frequency exceeds the unsigned 64-bit range.
///
/// # Allocation
///
/// Distinct keys require ordered-map storage.
///
/// Standard ordered-map allocation failures are not exposed
/// through this function's recoverable error interface.
///
/// The supplied iterator may independently allocate memory.
///
/// # Complexity
///
/// Time complexity: `O(T * log(U + 1))` key comparisons.
///
/// Storage complexity: `O(U)` histogram entries.
///
/// Here, `T` is the observation count and `U` is the number
/// of distinct observation keys.
///
/// These bounds exclude variable key storage, comparison
/// costs, and costs originating in the supplied iterator.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::histogram::build_histogram;
///
/// let histogram = build_histogram([3, 1, 3, 2]).unwrap();
///
/// let entries: Vec<_> = histogram.into_iter().collect();
///
/// assert_eq!(entries, vec![(1, 1), (2, 1), (3, 2)]);
/// ```
pub fn build_histogram<K, I>(observations: I) -> LexicalResult<Histogram<K>>
where
    K: Ord,
    I: IntoIterator<Item = K>,
{
    let mut histogram = Histogram::new();

    for observation in observations {
        record_observation(&mut histogram, observation)?;
    }

    Ok(histogram)
}

/// Constructs an ordered histogram from fallible observations.
///
/// Each successful observation is recorded in the resulting
/// frequency distribution.
///
/// Processing terminates immediately when the observation
/// stream produces an error or a frequency counter overflows.
///
/// A partially constructed histogram is not returned.
///
/// # Errors
///
/// Returns the first error produced by the observation stream
/// or [`LexicalError::HistogramCountOverflow`] if accumulation
/// cannot represent an observation frequency.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::histogram::try_build_histogram;
/// use aivora_lexical::LexicalError;
///
/// let observations = [
///     Ok("alpha"),
///     Err(LexicalError::InvalidNgramWidth),
///     Ok("beta"),
/// ];
///
/// assert!(matches!(
///     try_build_histogram(observations),
///     Err(LexicalError::InvalidNgramWidth)
/// ));
/// ```
pub fn try_build_histogram<K, I>(observations: I) -> LexicalResult<Histogram<K>>
where
    K: Ord,
    I: IntoIterator<Item = LexicalResult<K>>,
{
    let mut histogram = Histogram::new();

    for observation in observations {
        record_observation(&mut histogram, observation?)?;
    }

    Ok(histogram)
}

// -----------------------------------------------------------------------------
// Aggregate histogram metadata
// -----------------------------------------------------------------------------

/// Returns the total frequency across all histogram entries.
///
/// This operation sums the stored counters rather than
/// counting distinct keys.
///
/// Explicit zero-frequency entries contribute zero.
///
/// Empty histograms produce zero.
///
/// # Errors
///
/// Returns [`LexicalError::HistogramCountOverflow`] if the
/// sum cannot be represented using an unsigned 64-bit integer.
///
/// # Complexity
///
/// Time complexity: `O(U)`.
///
/// Auxiliary space complexity: `O(1)`, excluding the
/// collection iterator's internal traversal state.
///
/// No intermediate collection is constructed.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::histogram::{
///     build_histogram,
///     total_frequency,
/// };
///
/// let histogram = build_histogram([1, 1, 2, 3]).unwrap();
///
/// assert_eq!(histogram.len(), 3);
/// assert_eq!(total_frequency(&histogram).unwrap(), 4);
/// ```
pub fn total_frequency<K>(
    histogram: &Histogram<K>,
) -> LexicalResult<Frequency> {
    histogram
        .values()
        .copied()
        .try_fold(0, checked_frequency_sum)
}

/// Returns the number of keys with positive frequencies.
///
/// Unlike the standard map length, this operation excludes
/// explicitly stored zero-frequency entries.
///
/// For histograms produced by this module, the result equals
/// the number of stored keys.
///
/// # Complexity
///
/// Time complexity: `O(U)`.
///
/// No intermediate collection is constructed.
#[must_use]
pub fn positive_key_count<K>(histogram: &Histogram<K>) -> usize {
    histogram
        .values()
        .filter(|&&frequency| frequency > 0)
        .count()
}

/// Returns whether every stored frequency is strictly positive.
///
/// Empty histograms satisfy this invariant vacuously.
///
/// # Complexity
///
/// Time complexity: `O(U)`.
///
/// No intermediate collection is constructed.
#[must_use]
pub fn has_positive_frequencies<K>(histogram: &Histogram<K>) -> bool {
    histogram.values().all(|&frequency| frequency > 0)
}

// -----------------------------------------------------------------------------
// Token frequency distributions
// -----------------------------------------------------------------------------

/// Constructs a frequency distribution of projected lexical tokens.
///
/// Token projection is delegated to the canonical lexer.
///
/// Individual token byte contents are not copied.
///
/// Both raw and normalized projections are supported.
///
/// The canonical handcrafted token features F01 and F04
/// consume the normalized projection.
///
/// # Errors
///
/// Returns [`LexicalError::HistogramCountOverflow`] if an
/// individual token frequency cannot be represented.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::{TokenView, tokenize};
/// use aivora_lexical::histogram::token_histogram;
///
/// let representation = tokenize("return x * x").unwrap();
///
/// let histogram = token_histogram(
///     representation.tokens(),
///     TokenView::Normalized,
/// ).unwrap();
///
/// assert_eq!(histogram.get(&b"IDENT"[..]), Some(&2));
/// assert_eq!(histogram.get(&b"return"[..]), Some(&1));
/// ```
pub fn token_histogram<'src>(
    tokens: &[Token<'src>],
    view: TokenView,
) -> LexicalResult<TokenHistogram<'src>> {
    build_histogram(tokens.iter().map(|token| token.project(view)))
}

// -----------------------------------------------------------------------------
// Bigram frequency distributions
// -----------------------------------------------------------------------------

/// Constructs a consecutive two-token frequency distribution.
///
/// Overlapping windows are generated lazily by the canonical
/// n-gram module.
///
/// Windows operate over the complete supplied token stream.
/// No lexical line-boundary markers are introduced.
///
/// The normalized distribution supports F02 and F05.
///
/// The raw distribution supports F06.
///
/// # Errors
///
/// Returns [`LexicalError::HistogramCountOverflow`] if an
/// individual bigram frequency cannot be represented.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::{TokenView, tokenize};
/// use aivora_lexical::histogram::bigram_histogram;
/// use aivora_lexical::ngram::Bigram;
///
/// let representation = tokenize("a + b + c").unwrap();
///
/// let histogram = bigram_histogram(
///     representation.tokens(),
///     TokenView::Normalized,
/// ).unwrap();
///
/// let key: Bigram<'_> = [b"IDENT", b"+"];
///
/// assert_eq!(histogram.get(&key), Some(&2));
/// ```
pub fn bigram_histogram<'src>(
    tokens: &[Token<'src>],
    view: TokenView,
) -> LexicalResult<BigramHistogram<'src>> {
    build_histogram(bigrams(tokens, view))
}

// -----------------------------------------------------------------------------
// Trigram frequency distributions
// -----------------------------------------------------------------------------

/// Constructs a consecutive three-token frequency distribution.
///
/// Overlapping windows are generated lazily by the canonical
/// n-gram module.
///
/// The canonical handcrafted trigram feature F03 consumes
/// the normalized projection.
///
/// Inputs containing fewer than three tokens produce
/// empty frequency distributions.
///
/// # Errors
///
/// Returns [`LexicalError::HistogramCountOverflow`] if an
/// individual trigram frequency cannot be represented.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::{TokenView, tokenize};
/// use aivora_lexical::histogram::trigram_histogram;
/// use aivora_lexical::ngram::Trigram;
///
/// let representation = tokenize("a + b + c").unwrap();
///
/// let histogram = trigram_histogram(
///     representation.tokens(),
///     TokenView::Normalized,
/// ).unwrap();
///
/// let key: Trigram<'_> = [b"IDENT", b"+", b"IDENT"];
///
/// assert_eq!(histogram.get(&key), Some(&2));
/// ```
pub fn trigram_histogram<'src>(
    tokens: &[Token<'src>],
    view: TokenView,
) -> LexicalResult<TrigramHistogram<'src>> {
    build_histogram(trigrams(tokens, view))
}

// -----------------------------------------------------------------------------
// Variable-width lexical line construction
// -----------------------------------------------------------------------------

/// Constructs an ordered line signature from lexical tokens.
///
/// The line signature contains borrowed token projections.
///
/// Original token bytes are not copied.
///
/// The vector reserves storage before inserting its slice
/// descriptors, allowing reservation errors to be propagated.
///
/// # Errors
///
/// Returns an allocation error when reservation of the
/// required descriptor storage fails.
///
/// Empty token slices produce empty signatures. Canonical
/// lexical line histograms never supply empty line slices.
///
/// # Complexity
///
/// Time complexity: `O(L)`, where `L` is the line token count.
///
/// Storage complexity: `O(L)` borrowed slice descriptors.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::{TokenView, tokenize};
/// use aivora_lexical::histogram::line_key;
///
/// let representation = tokenize("return x").unwrap();
///
/// let key = line_key(
///     representation.tokens(),
///     TokenView::Normalized,
/// ).unwrap();
///
/// let expected: [&[u8]; 2] = [b"return", b"IDENT"];
///
/// assert_eq!(key, expected);
/// ```
pub fn line_key<'src>(
    tokens: &[Token<'src>],
    view: TokenView,
) -> LexicalResult<LineKey<'src>> {
    let mut key = LineKey::new();

    key.try_reserve_exact(tokens.len())?;

    for token in tokens {
        key.push(token.project(view));
    }

    Ok(key)
}

// -----------------------------------------------------------------------------
// Normalized lexical line frequency distributions
// -----------------------------------------------------------------------------

/// Constructs a frequency distribution of normalized lexical lines.
///
/// Every lexical line is represented by its ordered sequence
/// of normalized token projections.
///
/// Identical normalized line sequences share one histogram
/// entry, independently of their original identifier spellings.
///
/// Indentation does not participate in the line key. It is
/// represented separately by the indentation histogram.
///
/// The canonical line cosine feature F07 consumes this
/// frequency distribution.
///
/// Lexical line descriptors originate from the validated
/// upstream lexical representation.
///
/// # Errors
///
/// Returns an allocation error if line descriptor storage
/// cannot be reserved.
///
/// Returns [`LexicalError::HistogramCountOverflow`] if an
/// individual line frequency cannot be represented.
///
/// Standard ordered-map allocation failures are not exposed
/// through this function's recoverable error interface.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::tokenize;
/// use aivora_lexical::histogram::line_histogram;
///
/// let representation = tokenize(
///     "return x\nreturn y",
/// ).unwrap();
///
/// let histogram = line_histogram(&representation).unwrap();
///
/// let key: [&[u8]; 2] = [b"return", b"IDENT"];
///
/// assert_eq!(histogram.len(), 1);
/// assert_eq!(histogram.get(key.as_slice()), Some(&2));
/// ```
pub fn line_histogram<'src>(
    representation: &LexicalRepresentation<'src>,
) -> LexicalResult<LineHistogram<'src>> {
    let tokens = representation.tokens();

    let observations = representation
        .lines()
        .iter()
        .map(|line| line_key(&tokens[line.range()], TokenView::Normalized));

    try_build_histogram(observations)
}

// -----------------------------------------------------------------------------
// Lexical indentation frequency distributions
// -----------------------------------------------------------------------------

/// Constructs a frequency distribution of lexical indentation.
///
/// Each emitted nonempty lexical line contributes one
/// indentation observation.
///
/// Indentation values are inherited directly from the
/// canonical lexer.
///
/// This module does not independently count whitespace or
/// reinterpret indentation widths.
///
/// The indentation cosine feature F08 consumes this
/// frequency distribution.
///
/// # Errors
///
/// Returns [`LexicalError::HistogramCountOverflow`] if an
/// individual indentation frequency cannot be represented.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::tokenize;
/// use aivora_lexical::histogram::indentation_histogram;
///
/// let representation = tokenize(
///     "x\n    y\n    z",
/// ).unwrap();
///
/// let histogram =
///     indentation_histogram(&representation).unwrap();
///
/// assert_eq!(histogram.get(&0), Some(&1));
/// assert_eq!(histogram.get(&4), Some(&2));
/// ```
pub fn indentation_histogram(
    representation: &LexicalRepresentation<'_>,
) -> LexicalResult<IndentationHistogram> {
    build_histogram(representation.indentation_levels())
}

// -----------------------------------------------------------------------------
// Unit tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use aivora_lexer::{MAX_SOURCE_BYTES, tokenize};

    use aivora_math::{cosine_similarity, jaccard_similarity_from_counts};

    const TOKEN_VIEWS: [TokenView; 2] = [TokenView::Raw, TokenView::Normalized];

    // -------------------------------------------------------------------------
    // Generic histogram construction
    // -------------------------------------------------------------------------

    #[test]
    fn empty_histogram_is_valid() {
        let histogram = build_histogram(core::iter::empty::<u8>()).unwrap();

        assert!(histogram.is_empty());
        assert_eq!(total_frequency(&histogram).unwrap(), 0);
        assert!(has_positive_frequencies(&histogram));
    }

    #[test]
    fn single_observation_has_frequency_one() {
        let histogram = build_histogram([42]).unwrap();

        assert_eq!(histogram.len(), 1);
        assert_eq!(histogram.get(&42), Some(&1));
    }

    #[test]
    fn repeated_observations_share_one_entry() {
        let histogram = build_histogram([1, 1, 1, 1]).unwrap();

        assert_eq!(histogram.len(), 1);
        assert_eq!(histogram.get(&1), Some(&4));
    }

    #[test]
    fn distinct_observations_have_independent_entries() {
        let histogram = build_histogram([1, 2, 3]).unwrap();

        assert_eq!(histogram.len(), 3);

        for key in [1, 2, 3] {
            assert_eq!(histogram.get(&key), Some(&1));
        }
    }

    #[test]
    fn mixed_observation_frequencies_are_exact() {
        let histogram = build_histogram([1, 2, 1, 3, 2, 1]).unwrap();

        let expected = Histogram::from([(1, 3), (2, 2), (3, 1)]);

        assert_eq!(histogram, expected);
    }

    #[test]
    fn histogram_iteration_uses_key_order() {
        let histogram = build_histogram([3, 2, 1]).unwrap();

        assert!(histogram.keys().copied().eq([1, 2, 3]));
    }

    #[test]
    fn insertion_order_does_not_change_histogram() {
        let first = build_histogram([1, 2, 3, 1, 2]).unwrap();

        let second = build_histogram([3, 2, 2, 1, 1]).unwrap();

        assert_eq!(first, second);

        assert!(first.iter().eq(second.iter()));
    }

    #[test]
    fn borrowed_string_keys_are_supported() {
        let histogram = build_histogram(["alpha", "beta", "alpha"]).unwrap();

        assert_eq!(histogram.get("alpha"), Some(&2));
        assert_eq!(histogram.get("beta"), Some(&1));
    }

    #[test]
    fn owned_noncopyable_keys_are_supported() {
        let observations = [
            String::from("alpha"),
            String::from("beta"),
            String::from("alpha"),
        ];

        let histogram = build_histogram(observations).unwrap();

        assert_eq!(histogram.get("alpha"), Some(&2));
        assert_eq!(histogram.get("beta"), Some(&1));
    }

    #[test]
    fn distinct_buffers_with_equal_bytes_share_one_key() {
        let first = Vec::from(&b"alpha"[..]);
        let second = Vec::from(&b"alpha"[..]);

        assert_ne!(first.as_ptr(), second.as_ptr());

        let histogram =
            build_histogram([first.as_slice(), second.as_slice()]).unwrap();

        assert_eq!(histogram.len(), 1);
        assert_eq!(histogram.get(&b"alpha"[..]), Some(&2));
    }

    #[test]
    fn tuple_keys_preserve_element_boundaries() {
        let first: Bigram<'_> = [b"ab", b"c"];
        let second: Bigram<'_> = [b"a", b"bc"];

        let histogram = build_histogram([first, second]).unwrap();

        assert_eq!(histogram.len(), 2);
        assert_eq!(histogram.get(&first), Some(&1));
        assert_eq!(histogram.get(&second), Some(&1));
    }

    #[test]
    fn generic_builder_accepts_lazy_iterators() {
        let histogram =
            build_histogram((0..100).map(|value| value % 5)).unwrap();

        assert_eq!(histogram.len(), 5);

        assert!(histogram.values().all(|&frequency| frequency == 20));
    }

    // -------------------------------------------------------------------------
    // Incremental frequency accumulation
    // -------------------------------------------------------------------------

    #[test]
    fn incremental_recording_inserts_new_key() {
        let mut histogram = Histogram::new();

        record_observation(&mut histogram, 1).unwrap();

        assert_eq!(histogram.get(&1), Some(&1));
    }

    #[test]
    fn incremental_recording_updates_existing_key() {
        let mut histogram = Histogram::from([(1, 4)]);

        record_observation(&mut histogram, 1).unwrap();

        assert_eq!(histogram.get(&1), Some(&5));
    }

    #[test]
    fn incremental_recording_preserves_other_keys() {
        let mut histogram = Histogram::from([(1, 4), (2, 7)]);

        record_observation(&mut histogram, 1).unwrap();

        assert_eq!(histogram.get(&1), Some(&5));
        assert_eq!(histogram.get(&2), Some(&7));
    }

    #[test]
    fn zero_frequency_becomes_positive_when_observed() {
        let mut histogram = Histogram::from([(1, 0)]);

        record_observation(&mut histogram, 1).unwrap();

        assert_eq!(histogram.get(&1), Some(&1));
        assert!(has_positive_frequencies(&histogram));
    }

    // -------------------------------------------------------------------------
    // Frequency arithmetic and overflow protection
    // -------------------------------------------------------------------------

    #[test]
    fn checked_increment_accepts_zero() {
        let mut frequency = 0;

        checked_increment(&mut frequency).unwrap();

        assert_eq!(frequency, 1);
    }

    #[test]
    fn checked_increment_accepts_maximum_minus_one() {
        let mut frequency = u64::MAX - 1;

        checked_increment(&mut frequency).unwrap();

        assert_eq!(frequency, u64::MAX);
    }

    #[test]
    fn checked_increment_rejects_overflow() {
        let mut frequency = u64::MAX;

        assert!(matches!(
            checked_increment(&mut frequency),
            Err(LexicalError::HistogramCountOverflow)
        ));

        assert_eq!(frequency, u64::MAX);
    }

    #[test]
    fn histogram_recording_rejects_counter_overflow() {
        let mut histogram = Histogram::from([(1, u64::MAX)]);

        assert!(matches!(
            record_observation(&mut histogram, 1),
            Err(LexicalError::HistogramCountOverflow)
        ));

        assert_eq!(histogram.get(&1), Some(&u64::MAX));
    }

    #[test]
    fn overflow_does_not_modify_unrelated_entries() {
        let mut histogram = Histogram::from([(1, u64::MAX), (2, 10)]);

        assert!(record_observation(&mut histogram, 1).is_err());

        assert_eq!(histogram.get(&1), Some(&u64::MAX));

        assert_eq!(histogram.get(&2), Some(&10));
        assert_eq!(histogram.len(), 2);
    }

    #[test]
    fn checked_sum_accepts_maximum_representable_result() {
        assert_eq!(checked_frequency_sum(u64::MAX - 1, 1).unwrap(), u64::MAX);
    }

    #[test]
    fn checked_sum_rejects_overflow() {
        assert!(matches!(
            checked_frequency_sum(u64::MAX, 1),
            Err(LexicalError::HistogramCountOverflow)
        ));
    }

    #[test]
    fn overflow_error_has_canonical_identifier() {
        let error = LexicalError::HistogramCountOverflow;

        assert_eq!(error.code(), "histogram_count_overflow");
    }

    #[test]
    fn overflow_error_is_a_representation_error() {
        let error = LexicalError::HistogramCountOverflow;

        assert!(error.is_representation_error());

        assert!(!error.is_input_error());
        assert!(!error.is_resource_error());
        assert!(!error.is_validation_error());
        assert!(!error.is_lexer_error());
    }

    #[test]
    fn overflow_error_has_informative_diagnostic() {
        let message = LexicalError::HistogramCountOverflow.to_string();

        assert!(message.contains("histogram"));
        assert!(message.contains("overflow"));
    }

    #[test]
    fn overflow_error_has_no_underlying_source() {
        use std::error::Error;

        let error = LexicalError::HistogramCountOverflow;

        assert!(error.source().is_none());
    }

    // -------------------------------------------------------------------------
    // Fallible observation streams
    // -------------------------------------------------------------------------

    #[test]
    fn fallible_builder_accepts_empty_stream() {
        let observations = core::iter::empty::<LexicalResult<u8>>();

        let histogram = try_build_histogram(observations).unwrap();

        assert!(histogram.is_empty());
    }

    #[test]
    fn fallible_builder_accumulates_successful_observations() {
        let observations = [Ok(1), Ok(2), Ok(1)];

        let histogram = try_build_histogram(observations).unwrap();

        assert_eq!(histogram.get(&1), Some(&2));
        assert_eq!(histogram.get(&2), Some(&1));
    }

    #[test]
    fn fallible_builder_propagates_initial_error() {
        let observations: [LexicalResult<u8>; 1] =
            [Err(LexicalError::InvalidNgramWidth)];

        assert!(matches!(
            try_build_histogram(observations),
            Err(LexicalError::InvalidNgramWidth)
        ));
    }

    #[test]
    fn fallible_builder_propagates_error_after_observations() {
        let observations =
            [Ok(1), Ok(2), Err(LexicalError::HistogramCountOverflow)];

        assert!(matches!(
            try_build_histogram(observations),
            Err(LexicalError::HistogramCountOverflow)
        ));
    }

    #[test]
    fn fallible_builder_stops_at_first_error() {
        let observations =
            [Ok(1), Err(LexicalError::InvalidNgramWidth), Ok(2), Ok(3)];

        let mut consumed = 0;

        let stream = observations.into_iter().inspect(|_| consumed += 1);

        assert!(try_build_histogram(stream).is_err());

        assert_eq!(consumed, 2);
    }

    #[test]
    fn fallible_and_infallible_streams_produce_same_histogram() {
        let observations = [1, 2, 1, 3, 2];

        let first = build_histogram(observations).unwrap();

        let second =
            try_build_histogram(observations.into_iter().map(Ok)).unwrap();

        assert_eq!(first, second);
    }

    // -------------------------------------------------------------------------
    // Aggregate metadata
    // -------------------------------------------------------------------------

    #[test]
    fn total_frequency_counts_all_observations() {
        let histogram = build_histogram([1, 1, 2, 3, 3]).unwrap();

        assert_eq!(histogram.len(), 3);
        assert_eq!(total_frequency(&histogram).unwrap(), 5);
    }

    #[test]
    fn total_frequency_accepts_empty_histogram() {
        let histogram = Histogram::<u8>::new();

        assert_eq!(total_frequency(&histogram).unwrap(), 0);
    }

    #[test]
    fn total_frequency_ignores_zero_entries() {
        let histogram = Histogram::from([(1, 0), (2, 5), (3, 0)]);

        assert_eq!(total_frequency(&histogram).unwrap(), 5);
    }

    #[test]
    fn total_frequency_accepts_maximum_value() {
        let histogram = Histogram::from([(1, u64::MAX - 1), (2, 1)]);

        assert_eq!(total_frequency(&histogram).unwrap(), u64::MAX);
    }

    #[test]
    fn total_frequency_rejects_aggregate_overflow() {
        let histogram = Histogram::from([(1, u64::MAX), (2, 1)]);

        assert!(matches!(
            total_frequency(&histogram),
            Err(LexicalError::HistogramCountOverflow)
        ));
    }

    #[test]
    fn positive_key_count_excludes_zero_entries() {
        let histogram = Histogram::from([(1, 0), (2, 5), (3, 10)]);

        assert_eq!(histogram.len(), 3);
        assert_eq!(positive_key_count(&histogram), 2);
    }

    #[test]
    fn positive_key_count_accepts_empty_histogram() {
        let histogram = Histogram::<u8>::new();

        assert_eq!(positive_key_count(&histogram), 0);
    }

    #[test]
    fn positive_frequency_invariant_accepts_builder_output() {
        let histogram = build_histogram([1, 1, 2, 3]).unwrap();

        assert!(has_positive_frequencies(&histogram));

        assert_eq!(positive_key_count(&histogram), histogram.len());
    }

    #[test]
    fn positive_frequency_invariant_rejects_zero_entries() {
        let histogram = Histogram::from([(1, 0), (2, 5)]);

        assert!(!has_positive_frequencies(&histogram));
    }

    // -------------------------------------------------------------------------
    // Token histograms
    // -------------------------------------------------------------------------

    #[test]
    fn empty_token_histogram_is_valid() {
        for view in TOKEN_VIEWS {
            let histogram = token_histogram(&[], view).unwrap();

            assert!(histogram.is_empty());
        }
    }

    #[test]
    fn exact_normalized_token_histogram() {
        let representation = tokenize("return x * x").unwrap();

        let histogram =
            token_histogram(representation.tokens(), TokenView::Normalized)
                .unwrap();

        let expected: TokenHistogram<'_> = Histogram::from([
            (&b"*"[..], 1),
            (&b"IDENT"[..], 2),
            (&b"return"[..], 1),
        ]);

        assert_eq!(histogram, expected);
    }

    #[test]
    fn exact_raw_token_histogram() {
        let representation = tokenize("return x * x").unwrap();

        let histogram =
            token_histogram(representation.tokens(), TokenView::Raw).unwrap();

        let expected: TokenHistogram<'_> = Histogram::from([
            (&b"*"[..], 1),
            (&b"return"[..], 1),
            (&b"x"[..], 2),
        ]);

        assert_eq!(histogram, expected);
    }

    #[test]
    fn identifier_renaming_preserves_normalized_histogram() {
        let first = tokenize("x + x").unwrap();
        let second = tokenize("y + y").unwrap();

        let first_histogram =
            token_histogram(first.tokens(), TokenView::Normalized).unwrap();

        let second_histogram =
            token_histogram(second.tokens(), TokenView::Normalized).unwrap();

        assert_eq!(first_histogram, second_histogram);
    }

    #[test]
    fn identifier_renaming_changes_raw_histogram() {
        let first = tokenize("x + x").unwrap();
        let second = tokenize("y + y").unwrap();

        let first_histogram =
            token_histogram(first.tokens(), TokenView::Raw).unwrap();

        let second_histogram =
            token_histogram(second.tokens(), TokenView::Raw).unwrap();

        assert_ne!(first_histogram, second_histogram);
    }

    #[test]
    fn numerical_literals_share_canonical_token_key() {
        let representation = tokenize("1 + 42 + 999").unwrap();

        for view in TOKEN_VIEWS {
            let histogram =
                token_histogram(representation.tokens(), view).unwrap();

            assert_eq!(histogram.get(&b"NUMBER"[..]), Some(&3));
        }
    }

    #[test]
    fn string_literals_share_canonical_token_key() {
        let representation = tokenize("'alpha' + 'beta'").unwrap();

        for view in TOKEN_VIEWS {
            let histogram =
                token_histogram(representation.tokens(), view).unwrap();

            assert_eq!(histogram.get(&b"STRING"[..]), Some(&2));
        }
    }

    #[test]
    fn raw_unicode_token_keys_preserve_original_bytes() {
        let representation = tokenize("café + π").unwrap();

        let histogram =
            token_histogram(representation.tokens(), TokenView::Raw).unwrap();

        assert_eq!(histogram.get("café".as_bytes()), Some(&1));

        assert_eq!(histogram.get("π".as_bytes()), Some(&1));
    }

    #[test]
    fn token_histogram_excludes_ignored_comments() {
        let representation = tokenize("x # private comment").unwrap();

        let histogram =
            token_histogram(representation.tokens(), TokenView::Raw).unwrap();

        assert_eq!(histogram.len(), 1);
        assert_eq!(histogram.get(&b"x"[..]), Some(&1));
    }

    #[test]
    fn token_histogram_cardinality_matches_token_count() {
        let representation = tokenize("def f(x):\n    return x + 42").unwrap();

        for view in TOKEN_VIEWS {
            let histogram =
                token_histogram(representation.tokens(), view).unwrap();

            assert_eq!(
                total_frequency(&histogram).unwrap(),
                representation.token_count() as u64
            );
        }
    }

    #[test]
    fn token_histogram_keys_borrow_original_source_bytes() {
        let source = String::from("alpha + beta");

        let representation = tokenize(&source).unwrap();

        let histogram =
            token_histogram(representation.tokens(), TokenView::Raw).unwrap();

        let (key, _) = histogram.get_key_value(&b"alpha"[..]).unwrap();

        assert_eq!(key.as_ptr(), source.as_bytes().as_ptr());
    }

    #[test]
    fn token_histogram_outlives_descriptor_collection() {
        let source = String::from("alpha + beta");

        let histogram = {
            let representation = tokenize(&source).unwrap();

            token_histogram(representation.tokens(), TokenView::Raw).unwrap()
        };

        assert_eq!(histogram.get(&b"alpha"[..]), Some(&1));
    }

    // -------------------------------------------------------------------------
    // Bigram histograms
    // -------------------------------------------------------------------------

    #[test]
    fn empty_bigram_histogram_is_valid() {
        let histogram = bigram_histogram(&[], TokenView::Raw).unwrap();

        assert!(histogram.is_empty());
    }

    #[test]
    fn single_token_produces_empty_bigram_histogram() {
        let representation = tokenize("x").unwrap();

        let histogram =
            bigram_histogram(representation.tokens(), TokenView::Normalized)
                .unwrap();

        assert!(histogram.is_empty());
    }

    #[test]
    fn exact_normalized_bigram_histogram() {
        let representation = tokenize("a + b + c").unwrap();

        let histogram =
            bigram_histogram(representation.tokens(), TokenView::Normalized)
                .unwrap();

        let expected: BigramHistogram<'_> = Histogram::from([
            ([&b"IDENT"[..], &b"+"[..]], 2),
            ([&b"+"[..], &b"IDENT"[..]], 2),
        ]);

        assert_eq!(histogram, expected);
    }

    #[test]
    fn exact_raw_bigram_histogram() {
        let representation = tokenize("a + b").unwrap();

        let histogram =
            bigram_histogram(representation.tokens(), TokenView::Raw).unwrap();

        let expected: BigramHistogram<'_> = Histogram::from([
            ([&b"a"[..], &b"+"[..]], 1),
            ([&b"+"[..], &b"b"[..]], 1),
        ]);

        assert_eq!(histogram, expected);
    }

    #[test]
    fn repeated_bigram_windows_are_accumulated() {
        let representation = tokenize("x x x x").unwrap();

        let histogram =
            bigram_histogram(representation.tokens(), TokenView::Raw).unwrap();

        let key: Bigram<'_> = [b"x", b"x"];

        assert_eq!(histogram.len(), 1);
        assert_eq!(histogram.get(&key), Some(&3));
    }

    #[test]
    fn bigram_histogram_preserves_internal_token_order() {
        let representation = tokenize("a b a").unwrap();

        let histogram =
            bigram_histogram(representation.tokens(), TokenView::Raw).unwrap();

        let first: Bigram<'_> = [b"a", b"b"];
        let second: Bigram<'_> = [b"b", b"a"];

        assert_eq!(histogram.len(), 2);

        assert_eq!(histogram.get(&first), Some(&1));
        assert_eq!(histogram.get(&second), Some(&1));
    }

    #[test]
    fn bigram_histogram_crosses_lexical_line_boundaries() {
        let representation = tokenize("a\nb").unwrap();

        let histogram =
            bigram_histogram(representation.tokens(), TokenView::Raw).unwrap();

        let key: Bigram<'_> = [b"a", b"b"];

        assert_eq!(histogram.get(&key), Some(&1));
    }

    #[test]
    fn bigram_histogram_crosses_ignored_comments() {
        let representation = tokenize("a # ignored\nb").unwrap();

        let histogram =
            bigram_histogram(representation.tokens(), TokenView::Raw).unwrap();

        let key: Bigram<'_> = [b"a", b"b"];

        assert_eq!(histogram.get(&key), Some(&1));
    }

    #[test]
    fn bigram_frequency_matches_window_cardinality() {
        let representation = tokenize("a b c d e").unwrap();

        for view in TOKEN_VIEWS {
            let histogram =
                bigram_histogram(representation.tokens(), view).unwrap();

            assert_eq!(total_frequency(&histogram).unwrap(), 4);
        }
    }

    #[test]
    fn bigram_histogram_outlives_descriptor_collection() {
        let source = String::from("alpha beta");

        let histogram = {
            let representation = tokenize(&source).unwrap();

            bigram_histogram(representation.tokens(), TokenView::Raw).unwrap()
        };

        let key: Bigram<'_> = [b"alpha", b"beta"];

        assert_eq!(histogram.get(&key), Some(&1));
    }

    // -------------------------------------------------------------------------
    // Trigram histograms
    // -------------------------------------------------------------------------

    #[test]
    fn empty_trigram_histogram_is_valid() {
        let histogram = trigram_histogram(&[], TokenView::Raw).unwrap();

        assert!(histogram.is_empty());
    }

    #[test]
    fn two_tokens_produce_empty_trigram_histogram() {
        let representation = tokenize("return x").unwrap();

        let histogram =
            trigram_histogram(representation.tokens(), TokenView::Normalized)
                .unwrap();

        assert!(histogram.is_empty());
    }

    #[test]
    fn exact_normalized_trigram_histogram() {
        let representation = tokenize("a + b + c").unwrap();

        let histogram =
            trigram_histogram(representation.tokens(), TokenView::Normalized)
                .unwrap();

        let expected: TrigramHistogram<'_> = Histogram::from([
            ([&b"IDENT"[..], &b"+"[..], &b"IDENT"[..]], 2),
            ([&b"+"[..], &b"IDENT"[..], &b"+"[..]], 1),
        ]);

        assert_eq!(histogram, expected);
    }

    #[test]
    fn exact_raw_trigram_histogram() {
        let representation = tokenize("a + b").unwrap();

        let histogram =
            trigram_histogram(representation.tokens(), TokenView::Raw).unwrap();

        let key: Trigram<'_> = [b"a", b"+", b"b"];

        assert_eq!(histogram.len(), 1);
        assert_eq!(histogram.get(&key), Some(&1));
    }

    #[test]
    fn repeated_trigram_windows_are_accumulated() {
        let representation = tokenize("x x x x x").unwrap();

        let histogram =
            trigram_histogram(representation.tokens(), TokenView::Raw).unwrap();

        let key: Trigram<'_> = [b"x", b"x", b"x"];

        assert_eq!(histogram.len(), 1);
        assert_eq!(histogram.get(&key), Some(&3));
    }

    #[test]
    fn trigram_histogram_crosses_multiple_lines() {
        let representation = tokenize("a\nb\nc").unwrap();

        let histogram =
            trigram_histogram(representation.tokens(), TokenView::Raw).unwrap();

        let key: Trigram<'_> = [b"a", b"b", b"c"];

        assert_eq!(histogram.get(&key), Some(&1));
    }

    #[test]
    fn trigram_frequency_matches_window_cardinality() {
        let representation = tokenize("a b c d e").unwrap();

        for view in TOKEN_VIEWS {
            let histogram =
                trigram_histogram(representation.tokens(), view).unwrap();

            assert_eq!(total_frequency(&histogram).unwrap(), 3);
        }
    }

    #[test]
    fn trigram_histogram_outlives_descriptor_collection() {
        let source = String::from("alpha beta gamma");

        let histogram = {
            let representation = tokenize(&source).unwrap();

            trigram_histogram(representation.tokens(), TokenView::Raw).unwrap()
        };

        let key: Trigram<'_> = [b"alpha", b"beta", b"gamma"];

        assert_eq!(histogram.get(&key), Some(&1));
    }

    // -------------------------------------------------------------------------
    // Variable-width lexical line keys
    // -------------------------------------------------------------------------

    #[test]
    fn empty_line_key_is_representable() {
        let key = line_key(&[], TokenView::Normalized).unwrap();

        assert!(key.is_empty());
    }

    #[test]
    fn raw_line_key_preserves_identifier_spelling() {
        let representation = tokenize("return x").unwrap();

        let key = line_key(representation.tokens(), TokenView::Raw).unwrap();

        let expected: [&[u8]; 2] = [b"return", b"x"];

        assert_eq!(key, expected);
    }

    #[test]
    fn normalized_line_key_normalizes_identifiers() {
        let representation = tokenize("return x").unwrap();

        let key =
            line_key(representation.tokens(), TokenView::Normalized).unwrap();

        let expected: [&[u8]; 2] = [b"return", b"IDENT"];

        assert_eq!(key, expected);
    }

    #[test]
    fn line_key_preserves_token_boundaries() {
        let first: LineKey<'_> = vec![b"ab", b"c"];

        let second: LineKey<'_> = vec![b"a", b"bc"];

        assert_ne!(first, second);
    }

    #[test]
    fn line_key_preserves_token_order() {
        let first: LineKey<'_> = vec![b"return", b"IDENT"];

        let second: LineKey<'_> = vec![b"IDENT", b"return"];

        assert_ne!(first, second);
    }

    #[test]
    fn line_key_preserves_variable_sequence_length() {
        let first: LineKey<'_> = vec![b"IDENT"];

        let second: LineKey<'_> = vec![b"IDENT", b"IDENT"];

        assert_ne!(first, second);
    }

    #[test]
    fn line_key_borrows_original_token_bytes() {
        let source = String::from("alpha + beta");

        let representation = tokenize(&source).unwrap();

        let key = line_key(representation.tokens(), TokenView::Raw).unwrap();

        assert_eq!(key[0].as_ptr(), source.as_bytes().as_ptr());

        assert!(core::ptr::eq(key[0], representation.tokens()[0].raw(),));
    }

    #[test]
    fn line_key_outlives_descriptor_collection() {
        let source = String::from("alpha beta");

        let key = {
            let representation = tokenize(&source).unwrap();

            line_key(representation.tokens(), TokenView::Raw).unwrap()
        };

        let expected: [&[u8]; 2] = [b"alpha", b"beta"];

        assert_eq!(key, expected);
    }

    // -------------------------------------------------------------------------
    // Normalized lexical line histograms
    // -------------------------------------------------------------------------

    #[test]
    fn empty_source_has_empty_line_histogram() {
        let representation = tokenize("").unwrap();

        let histogram = line_histogram(&representation).unwrap();

        assert!(histogram.is_empty());
    }

    #[test]
    fn comment_only_source_has_empty_line_histogram() {
        let representation = tokenize("# ignored\n# ignored again").unwrap();

        let histogram = line_histogram(&representation).unwrap();

        assert!(histogram.is_empty());
    }

    #[test]
    fn equivalent_normalized_lines_share_one_entry() {
        let representation = tokenize("return x\nreturn y").unwrap();

        let histogram = line_histogram(&representation).unwrap();

        let key: [&[u8]; 2] = [b"return", b"IDENT"];

        assert_eq!(histogram.len(), 1);

        assert_eq!(histogram.get(key.as_slice()), Some(&2));
    }

    #[test]
    fn structurally_distinct_lines_have_distinct_entries() {
        let representation = tokenize("return x\nx + y").unwrap();

        let histogram = line_histogram(&representation).unwrap();

        assert_eq!(histogram.len(), 2);

        let first: [&[u8]; 2] = [b"return", b"IDENT"];

        let second: [&[u8]; 3] = [b"IDENT", b"+", b"IDENT"];

        assert_eq!(histogram.get(first.as_slice()), Some(&1));

        assert_eq!(histogram.get(second.as_slice()), Some(&1));
    }

    #[test]
    fn indentation_does_not_change_line_signature() {
        let representation = tokenize("return x\n    return y").unwrap();

        let histogram = line_histogram(&representation).unwrap();

        let key: [&[u8]; 2] = [b"return", b"IDENT"];

        assert_eq!(histogram.len(), 1);

        assert_eq!(histogram.get(key.as_slice()), Some(&2));
    }

    #[test]
    fn blank_lines_do_not_contribute_line_keys() {
        let representation = tokenize("x\n\n   \n\n y").unwrap();

        let histogram = line_histogram(&representation).unwrap();

        let key: [&[u8]; 1] = [b"IDENT"];

        assert_eq!(histogram.get(key.as_slice()), Some(&2));

        assert_eq!(total_frequency(&histogram).unwrap(), 2);
    }

    #[test]
    fn comment_only_lines_do_not_contribute_line_keys() {
        let representation =
            tokenize("x\n# ignored\n    # ignored\ny").unwrap();

        let histogram = line_histogram(&representation).unwrap();

        assert_eq!(total_frequency(&histogram).unwrap(), 2);
    }

    #[test]
    fn literal_value_changes_preserve_normalized_lines() {
        let first = tokenize("return 42").unwrap();

        let second = tokenize("return 999").unwrap();

        assert_eq!(
            line_histogram(&first).unwrap(),
            line_histogram(&second).unwrap()
        );
    }

    #[test]
    fn multiline_string_remains_one_line_key_element() {
        let representation = tokenize("x = '''a\nb\nc'''").unwrap();

        let histogram = line_histogram(&representation).unwrap();

        let key: [&[u8]; 3] = [b"IDENT", b"=", b"STRING"];

        assert_eq!(histogram.len(), 1);

        assert_eq!(histogram.get(key.as_slice()), Some(&1));
    }

    #[test]
    fn crlf_and_lf_produce_equivalent_line_histograms() {
        let first = tokenize("x\ny\nz").unwrap();

        let second = tokenize("x\r\ny\r\nz").unwrap();

        assert_eq!(
            line_histogram(&first).unwrap(),
            line_histogram(&second).unwrap()
        );
    }

    #[test]
    fn line_histogram_frequency_matches_lexical_line_count() {
        let representation =
            tokenize("def f(x):\n\n    # ignored\n    return x").unwrap();

        let histogram = line_histogram(&representation).unwrap();

        assert_eq!(
            total_frequency(&histogram).unwrap(),
            representation.line_count() as u64
        );
    }

    #[test]
    fn canonical_line_histogram_contains_no_empty_keys() {
        let representation =
            tokenize("x\n\n# ignored\n    y\nreturn z").unwrap();

        let histogram = line_histogram(&representation).unwrap();

        assert!(histogram.keys().all(|key| !key.is_empty()));
    }

    #[test]
    fn line_histogram_outlives_descriptor_collection() {
        let source = String::from("return alpha");

        let histogram = {
            let representation = tokenize(&source).unwrap();

            line_histogram(&representation).unwrap()
        };

        let key: [&[u8]; 2] = [b"return", b"IDENT"];

        assert_eq!(histogram.get(key.as_slice()), Some(&1));
    }

    // -------------------------------------------------------------------------
    // Lexical indentation histograms
    // -------------------------------------------------------------------------

    #[test]
    fn empty_source_has_empty_indentation_histogram() {
        let representation = tokenize("").unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        assert!(histogram.is_empty());
    }

    #[test]
    fn unindented_line_contributes_zero_level() {
        let representation = tokenize("x").unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        assert_eq!(histogram.get(&0), Some(&1));
    }

    #[test]
    fn repeated_indentation_levels_are_accumulated() {
        let representation = tokenize("x\n    y\n    z").unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        let expected = Histogram::from([(0, 1), (4, 2)]);

        assert_eq!(histogram, expected);
    }

    #[test]
    fn distinct_indentation_levels_are_preserved() {
        let representation = tokenize("x\n    y\n        z").unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        let expected = Histogram::from([(0, 1), (4, 1), (8, 1)]);

        assert_eq!(histogram, expected);
    }

    #[test]
    fn tab_and_four_spaces_share_indentation_level() {
        let representation = tokenize("\tx\n    y").unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        assert_eq!(histogram.len(), 1);
        assert_eq!(histogram.get(&4), Some(&2));
    }

    #[test]
    fn form_feed_contributes_one_indentation_unit() {
        let representation = tokenize("\x0Cx").unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        assert_eq!(histogram.get(&1), Some(&1));
    }

    #[test]
    fn mixed_indentation_uses_canonical_widths() {
        let representation = tokenize(" \t\x0Cx").unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        assert_eq!(histogram.get(&6), Some(&1));
    }

    #[test]
    fn blank_lines_do_not_contribute_indentation() {
        let representation = tokenize("x\n        \n    y").unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        let expected = Histogram::from([(0, 1), (4, 1)]);

        assert_eq!(histogram, expected);
    }

    #[test]
    fn comment_only_lines_do_not_contribute_indentation() {
        let representation = tokenize("x\n        # ignored\n    y").unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        assert_eq!(histogram.get(&8), None);

        assert_eq!(total_frequency(&histogram).unwrap(), 2);
    }

    #[test]
    fn multiline_string_internal_indentation_is_excluded() {
        let representation = tokenize("x = '''a\n        b\n    c'''").unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        assert_eq!(histogram, Histogram::from([(0, 1)]));
    }

    #[test]
    fn indentation_frequency_matches_lexical_line_count() {
        let representation =
            tokenize("x\n    y\n\n# ignored\n        z").unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        assert_eq!(
            total_frequency(&histogram).unwrap(),
            representation.line_count() as u64
        );
    }

    // -------------------------------------------------------------------------
    // Mathematical library integration
    // -------------------------------------------------------------------------

    #[test]
    fn token_histogram_supports_cosine_similarity() {
        let first = tokenize("return x").unwrap();
        let second = tokenize("return y").unwrap();

        let first_histogram =
            token_histogram(first.tokens(), TokenView::Normalized).unwrap();

        let second_histogram =
            token_histogram(second.tokens(), TokenView::Normalized).unwrap();

        let similarity = cosine_similarity(&first_histogram, &second_histogram);

        assert!((similarity - 1.0).abs() <= 1e-12);
    }

    #[test]
    fn token_histogram_supports_jaccard_similarity() {
        let first = build_histogram([1, 1, 2]).unwrap();

        let second = build_histogram([1, 3]).unwrap();

        let similarity = jaccard_similarity_from_counts(&first, &second);

        assert!((similarity - 1.0 / 3.0).abs() <= 1e-12);
    }

    #[test]
    fn bigram_histogram_supports_both_similarity_metrics() {
        let representation = tokenize("a + b + c").unwrap();

        let histogram =
            bigram_histogram(representation.tokens(), TokenView::Normalized)
                .unwrap();

        assert!(
            (cosine_similarity(&histogram, &histogram) - 1.0).abs() <= 1e-12
        );

        assert_eq!(
            jaccard_similarity_from_counts(&histogram, &histogram,),
            1.0
        );
    }

    #[test]
    fn trigram_histogram_supports_cosine_similarity() {
        let representation = tokenize("a + b").unwrap();

        let histogram =
            trigram_histogram(representation.tokens(), TokenView::Normalized)
                .unwrap();

        assert!(
            (cosine_similarity(&histogram, &histogram) - 1.0).abs() <= 1e-12
        );
    }

    #[test]
    fn line_histogram_supports_cosine_similarity() {
        let first = tokenize("return x\nreturn y").unwrap();

        let second = tokenize("return a\nreturn b").unwrap();

        let first_histogram = line_histogram(&first).unwrap();

        let second_histogram = line_histogram(&second).unwrap();

        let similarity = cosine_similarity(&first_histogram, &second_histogram);

        assert!((similarity - 1.0).abs() <= 1e-12);
    }

    #[test]
    fn indentation_histogram_supports_cosine_similarity() {
        let first = tokenize("x\n    y").unwrap();

        let second = tokenize("a\n    b").unwrap();

        let first_histogram = indentation_histogram(&first).unwrap();

        let second_histogram = indentation_histogram(&second).unwrap();

        let similarity = cosine_similarity(&first_histogram, &second_histogram);

        assert!((similarity - 1.0).abs() <= 1e-12);
    }

    #[test]
    fn empty_histograms_preserve_math_conventions() {
        let histogram = Histogram::<u8>::new();

        assert_eq!(cosine_similarity(&histogram, &histogram), 0.0);

        assert_eq!(
            jaccard_similarity_from_counts(&histogram, &histogram,),
            1.0
        );
    }

    // -------------------------------------------------------------------------
    // Independent frequency reference
    // -------------------------------------------------------------------------

    /// Constructs a reference histogram through repeated
    /// independent counting.
    ///
    /// This deliberately avoids the production incremental
    /// frequency accumulation algorithm.
    fn reference_histogram<K>(observations: &[K]) -> Histogram<K>
    where
        K: Ord + Clone,
    {
        let mut result = Histogram::new();

        for key in observations {
            if result.contains_key(key) {
                continue;
            }

            let frequency = observations
                .iter()
                .filter(|observation| *observation == key)
                .count() as u64;

            result.insert(key.clone(), frequency);
        }

        result
    }

    #[test]
    fn exhaustive_small_frequency_reference_parity() {
        let vocabulary = [0_u8, 1, 2, 3];

        for length in 0..=6_u32 {
            let combinations = vocabulary.len().pow(length);

            for encoded in 0..combinations {
                let mut remaining = encoded;
                let mut observations = Vec::new();

                for _ in 0..length {
                    let index = remaining % vocabulary.len();

                    observations.push(vocabulary[index]);

                    remaining /= vocabulary.len();
                }

                let expected = reference_histogram(&observations);

                let actual =
                    build_histogram(observations.iter().copied()).unwrap();

                assert_eq!(actual, expected);

                assert!(has_positive_frequencies(&actual));

                assert_eq!(
                    total_frequency(&actual).unwrap(),
                    u64::from(length)
                );
            }
        }
    }

    #[test]
    fn token_histograms_match_independent_reference() {
        let sources = [
            "",
            "x",
            "a + b + c",
            "return x * x",
            "café + π",
            "x = 42",
            "x = '''first\nsecond'''",
            "a # comment\nb",
        ];

        for source in sources {
            let representation = tokenize(source).unwrap();

            for view in TOKEN_VIEWS {
                let observations: Vec<_> =
                    representation.project(view).collect();

                let expected = reference_histogram(&observations);

                let actual =
                    token_histogram(representation.tokens(), view).unwrap();

                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn ngram_histograms_match_independent_reference() {
        let sources = [
            "",
            "x",
            "x + y",
            "return x * x",
            "a\nb\nc",
            "café + π",
            "x **= 42",
            "x = '''a\nb'''",
        ];

        for source in sources {
            let representation = tokenize(source).unwrap();

            for view in TOKEN_VIEWS {
                let tokens = representation.tokens();

                let observations: Vec<_> =
                    representation.project(view).collect();

                let bigram_keys: Vec<Bigram<'_>> = observations
                    .windows(2)
                    .map(|window| [window[0], window[1]])
                    .collect();

                let trigram_keys: Vec<Trigram<'_>> = observations
                    .windows(3)
                    .map(|window| [window[0], window[1], window[2]])
                    .collect();

                assert_eq!(
                    bigram_histogram(tokens, view).unwrap(),
                    reference_histogram(&bigram_keys)
                );

                assert_eq!(
                    trigram_histogram(tokens, view).unwrap(),
                    reference_histogram(&trigram_keys)
                );
            }
        }
    }

    #[test]
    fn line_histogram_matches_independent_reference() {
        let representation =
            tokenize("return x\n\nreturn y\nx + z\n    x + y").unwrap();

        let observations: Vec<LineKey<'_>> = representation
            .lines()
            .iter()
            .map(|line| {
                representation.tokens()[line.range()]
                    .iter()
                    .map(Token::normalized)
                    .collect()
            })
            .collect();

        assert_eq!(
            line_histogram(&representation).unwrap(),
            reference_histogram(&observations)
        );
    }

    #[test]
    fn indentation_histogram_matches_independent_reference() {
        let representation =
            tokenize("x\n    y\n\tz\n        a\n# ignored").unwrap();

        let observations: Vec<_> = representation
            .lines()
            .iter()
            .map(|line| line.indentation())
            .collect();

        assert_eq!(
            indentation_histogram(&representation).unwrap(),
            reference_histogram(&observations)
        );
    }

    // -------------------------------------------------------------------------
    // Maximum supported source length
    // -------------------------------------------------------------------------

    #[test]
    fn maximum_source_token_histogram_has_exact_frequency() {
        let source = ";".repeat(MAX_SOURCE_BYTES);

        let representation = tokenize(&source).unwrap();

        let histogram =
            token_histogram(representation.tokens(), TokenView::Normalized)
                .unwrap();

        assert_eq!(histogram.len(), 1);

        assert_eq!(histogram.get(&b";"[..]), Some(&(MAX_SOURCE_BYTES as u64)));
    }

    #[test]
    fn maximum_source_bigram_histogram_has_exact_frequency() {
        let source = ";".repeat(MAX_SOURCE_BYTES);

        let representation = tokenize(&source).unwrap();

        let histogram =
            bigram_histogram(representation.tokens(), TokenView::Normalized)
                .unwrap();

        let key: Bigram<'_> = [b";", b";"];

        assert_eq!(histogram.len(), 1);

        assert_eq!(histogram.get(&key), Some(&((MAX_SOURCE_BYTES - 1) as u64)));
    }

    #[test]
    fn maximum_source_trigram_histogram_has_exact_frequency() {
        let source = ";".repeat(MAX_SOURCE_BYTES);

        let representation = tokenize(&source).unwrap();

        let histogram =
            trigram_histogram(representation.tokens(), TokenView::Normalized)
                .unwrap();

        let key: Trigram<'_> = [b";", b";", b";"];

        assert_eq!(histogram.len(), 1);

        assert_eq!(histogram.get(&key), Some(&((MAX_SOURCE_BYTES - 2) as u64)));
    }

    #[test]
    fn maximum_single_line_preserves_all_token_descriptors() {
        let source = ";".repeat(MAX_SOURCE_BYTES);

        let representation = tokenize(&source).unwrap();

        let histogram = line_histogram(&representation).unwrap();

        assert_eq!(histogram.len(), 1);

        let (key, frequency) = histogram.first_key_value().unwrap();

        assert_eq!(key.len(), MAX_SOURCE_BYTES);
        assert_eq!(*frequency, 1);

        assert!(key.iter().all(|&token| token == b";"));
    }

    #[test]
    fn maximum_line_count_preserves_indentation_frequency() {
        let line_count = MAX_SOURCE_BYTES / 2;

        let source = "x\n".repeat(line_count);

        let representation = tokenize(&source).unwrap();

        let histogram = indentation_histogram(&representation).unwrap();

        assert_eq!(histogram.len(), 1);

        assert_eq!(histogram.get(&0), Some(&(line_count as u64)));
    }

    // -------------------------------------------------------------------------
    // Determinism and type properties
    // -------------------------------------------------------------------------

    #[test]
    fn repeated_histogram_construction_is_deterministic() {
        let representation = tokenize("def f(x):\n    return x + 42").unwrap();

        let expected =
            bigram_histogram(representation.tokens(), TokenView::Normalized)
                .unwrap();

        for _ in 0..32 {
            let actual = bigram_histogram(
                representation.tokens(),
                TokenView::Normalized,
            )
            .unwrap();

            assert_eq!(actual, expected);

            assert!(actual.iter().eq(expected.iter()));
        }
    }

    #[test]
    fn frequency_uses_unsigned_64_bit_storage() {
        assert_eq!(core::mem::size_of::<Frequency>(), 8);
    }

    #[test]
    fn histogram_types_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<TokenHistogram<'static>>();
        assert_send_sync::<BigramHistogram<'static>>();
        assert_send_sync::<TrigramHistogram<'static>>();
        assert_send_sync::<LineHistogram<'static>>();
        assert_send_sync::<IndentationHistogram>();
    }
}
