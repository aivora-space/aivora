//! Canonical reusable lexical source profiles.
//!
//! This module consolidates the frequency distributions and scalar
//! measurements required by the handcrafted lexical representation
//! pipeline into a single immutable source-derived profile.
//!
//! # Architectural Responsibilities
//!
//! This module defines:
//!
//! - Canonical source-derived lexical profiles.
//! - Construction from UTF-8 source fragments.
//! - Construction from validated lexical representations.
//! - Construction from validated source byte sequences.
//! - Read-only access to lexical frequency distributions.
//! - Read-only access to scalar source measurements.
//! - Aggregate profile metadata.
//! - Privacy-conscious diagnostic representations.
//!
//! This module does not perform:
//!
//! - Independent lexical analysis.
//! - Independent token normalization.
//! - Pairwise mathematical comparison.
//! - Numerical feature vector construction.
//! - Predictive inference.
//! - Experimental dataset eligibility validation.
//!
//! # Canonical Profile Structure
//!
//! Each lexical profile contains six frequency distributions:
//!
//! | Distribution | Consuming features |
//! |---|---|
//! | Normalized token frequencies | F01, F04 |
//! | Normalized bigram frequencies | F02, F05 |
//! | Normalized trigram frequencies | F03 |
//! | Raw bigram frequencies | F06 |
//! | Normalized lexical line frequencies | F07 |
//! | Lexical indentation frequencies | F08 |
//!
//! Each profile additionally contains three scalar measurements:
//!
//! | Measurement | Consuming feature |
//! |---|---|
//! | Original source byte count | F09 |
//! | Emitted lexical token count | F10 |
//! | Emitted lexical line count | F11 |
//!
//! These observations are sufficient to calculate the complete
//! eleven-dimensional canonical lexical feature representation.
//!
//! # Ownership Architecture
//!
//! A lexical profile owns its frequency distribution collections.
//!
//! Token contents remain borrowed from the original source buffer
//! or canonical static token representations.
//!
//! Variable-width line signatures own their ordered collections of
//! borrowed token slice descriptors.
//!
//! A profile does not retain the upstream lexical token or line
//! descriptor vectors.
//!
//! Consequently, a profile can remain valid after the upstream
//! lexical representation is dropped, provided the original
//! source bytes remain valid.
//!
//! # Immutability
//!
//! All profile fields are private.
//!
//! Public accessors expose shared references or copied scalar
//! metadata.
//!
//! Consumers cannot independently modify frequency distributions
//! or scalar measurements through the public profile interface.
//!
//! This preserves the structural consistency of profiles created
//! through canonical construction paths.
//!
//! # Determinism
//!
//! Profile construction delegates lexical normalization and
//! frequency accumulation to the corresponding canonical modules.
//!
//! Ordered frequency distributions provide deterministic key
//! traversal and content-based comparison.
//!
//! Equivalent source-derived observations produce equivalent
//! profile distributions independently of source-buffer addresses.
//!
//! # Empty Representations
//!
//! Empty lexical representations are valid profile inputs.
//!
//! Source fragments containing only whitespace or comments may
//! produce empty frequency distributions while retaining a
//! nonzero original byte count.
//!
//! Insufficient tokens for a fixed-width n-gram produce empty
//! corresponding frequency distributions.
//!
//! Experimental cohort eligibility remains the responsibility
//! of the external dataset-validation pipeline.
//!
//! # Allocation Policy
//!
//! Profile construction requires allocation for lexical
//! descriptors and frequency distributions.
//!
//! Recoverable allocation failures exposed by the upstream
//! lexer and explicit fallible vector reservations propagate
//! through the canonical lexical error interface.
//!
//! Standard ordered-map insertion does not expose a universally
//! recoverable allocation failure interface.
//!
//! This module therefore does not guarantee recovery from every
//! possible process-level allocation failure.
//!
//! # Privacy
//!
//! Profile distributions may retain original identifier bytes,
//! particularly within the raw bigram representation.
//!
//! Profiles must not be treated as anonymized source data.
//!
//! The custom `Debug` implementation reports aggregate metadata
//! rather than printing histogram keys or source fragments.
//!
//! Explicit inspection of individual histogram collections may
//! nevertheless expose their underlying token contents.
//!
//! # Dependencies
//!
//! This module uses the Rust Standard Library and the canonical
//! Aivora lexical analysis and frequency construction interfaces.

use core::fmt;

use aivora_lexer::{
    LexicalRepresentation, TokenView, tokenize, tokenize_bytes,
};

use crate::error::LexicalResult;

use crate::histogram::{
    BigramHistogram, IndentationHistogram, LineHistogram, TokenHistogram,
    TrigramHistogram, bigram_histogram, indentation_histogram, line_histogram,
    token_histogram, trigram_histogram,
};

// -----------------------------------------------------------------------------
// Canonical scalar measurements
// -----------------------------------------------------------------------------

/// Original source and emitted lexical cardinality measurements.
///
/// These measurements correspond to the scalar observations
/// consumed by the canonical numerical distance features.
///
/// The structure contains no borrowed source data.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::profile::LexicalMeasurements;
///
/// let measurements = LexicalMeasurements::new(12, 4, 1);
///
/// assert_eq!(measurements.source_byte_count(), 12);
/// assert_eq!(measurements.token_count(), 4);
/// assert_eq!(measurements.line_count(), 1);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LexicalMeasurements {
    source_byte_count: u64,
    token_count: u64,
    line_count: u64,
}

impl LexicalMeasurements {
    /// Constructs a scalar lexical measurement collection.
    ///
    /// This constructor stores the supplied observations without
    /// performing source-provenance or consistency validation.
    ///
    /// Canonical profiles derive these measurements directly
    /// from their upstream lexical representations.
    #[must_use]
    pub const fn new(
        source_byte_count: u64,
        token_count: u64,
        line_count: u64,
    ) -> Self {
        Self {
            source_byte_count,
            token_count,
            line_count,
        }
    }

    /// Constructs an all-zero lexical measurement collection.
    #[must_use]
    pub const fn empty() -> Self {
        Self::new(0, 0, 0)
    }

    /// Returns the original source length measured in bytes.
    ///
    /// This measurement includes whitespace, comments and
    /// literal contents present in the original source.
    ///
    /// Consuming feature: F09.
    #[must_use]
    pub const fn source_byte_count(&self) -> u64 {
        self.source_byte_count
    }

    /// Returns the number of emitted lexical tokens.
    ///
    /// Ignored comments and whitespace do not contribute to
    /// the canonical token count.
    ///
    /// Consuming feature: F10.
    #[must_use]
    pub const fn token_count(&self) -> u64 {
        self.token_count
    }

    /// Returns the number of emitted nonempty lexical lines.
    ///
    /// Blank lines and comment-only lines do not contribute
    /// to the canonical lexical line count.
    ///
    /// Consuming feature: F11.
    #[must_use]
    pub const fn line_count(&self) -> u64 {
        self.line_count
    }

    /// Returns whether the original source has zero bytes.
    #[must_use]
    pub const fn is_source_empty(&self) -> bool {
        self.source_byte_count == 0
    }

    /// Returns whether no lexical tokens were emitted.
    #[must_use]
    pub const fn is_token_empty(&self) -> bool {
        self.token_count == 0
    }

    /// Returns whether no lexical lines were emitted.
    #[must_use]
    pub const fn is_line_empty(&self) -> bool {
        self.line_count == 0
    }

    /// Returns whether every scalar measurement equals zero.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.source_byte_count == 0
            && self.token_count == 0
            && self.line_count == 0
    }

    /// Returns the scalar measurements in canonical feature order.
    ///
    /// The returned order corresponds to F09, F10 and F11:
    ///
    /// 1. Original source byte count.
    /// 2. Emitted token count.
    /// 3. Emitted lexical line count.
    ///
    /// This operation performs no heap allocation.
    #[must_use]
    pub const fn as_array(&self) -> [u64; 3] {
        [self.source_byte_count, self.token_count, self.line_count]
    }

    /// Derives measurements from a canonical lexical representation.
    ///
    /// Cardinality measurements use unsigned 64-bit integers.
    ///
    /// Canonical lexer-generated source sizes and descriptor
    /// counts are bounded by the upstream source-size contract.
    #[must_use]
    pub fn from_representation(
        representation: &LexicalRepresentation<'_>,
    ) -> Self {
        Self::new(
            representation.source_byte_len() as u64,
            representation.token_count() as u64,
            representation.line_count() as u64,
        )
    }
}

impl Default for LexicalMeasurements {
    /// Returns an all-zero measurement collection.
    fn default() -> Self {
        Self::empty()
    }
}

// -----------------------------------------------------------------------------
// Aggregate frequency distribution metadata
// -----------------------------------------------------------------------------

/// Distinct-key cardinalities of a canonical lexical profile.
///
/// These values describe the number of stored keys within each
/// frequency distribution.
///
/// They are diagnostic measurements rather than additional
/// canonical machine learning features.
///
/// They must not be appended to the eleven-dimensional
/// handcrafted lexical representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LexicalHistogramSizes {
    normalized_tokens: usize,
    normalized_bigrams: usize,
    normalized_trigrams: usize,
    raw_bigrams: usize,
    normalized_lines: usize,
    indentation: usize,
}

impl LexicalHistogramSizes {
    /// Returns the number of distinct normalized token keys.
    #[must_use]
    pub const fn normalized_tokens(&self) -> usize {
        self.normalized_tokens
    }

    /// Returns the number of distinct normalized bigram keys.
    #[must_use]
    pub const fn normalized_bigrams(&self) -> usize {
        self.normalized_bigrams
    }

    /// Returns the number of distinct normalized trigram keys.
    #[must_use]
    pub const fn normalized_trigrams(&self) -> usize {
        self.normalized_trigrams
    }

    /// Returns the number of distinct raw bigram keys.
    #[must_use]
    pub const fn raw_bigrams(&self) -> usize {
        self.raw_bigrams
    }

    /// Returns the number of distinct normalized line keys.
    #[must_use]
    pub const fn normalized_lines(&self) -> usize {
        self.normalized_lines
    }

    /// Returns the number of distinct indentation levels.
    #[must_use]
    pub const fn indentation(&self) -> usize {
        self.indentation
    }

    /// Returns all six distinct-key cardinalities.
    ///
    /// The order follows the canonical profile declaration order.
    #[must_use]
    pub const fn as_array(&self) -> [usize; 6] {
        [
            self.normalized_tokens,
            self.normalized_bigrams,
            self.normalized_trigrams,
            self.raw_bigrams,
            self.normalized_lines,
            self.indentation,
        ]
    }

    /// Returns whether all six distributions contain zero keys.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.normalized_tokens == 0
            && self.normalized_bigrams == 0
            && self.normalized_trigrams == 0
            && self.raw_bigrams == 0
            && self.normalized_lines == 0
            && self.indentation == 0
    }

    /// Returns the total number of distinct stored histogram entries.
    ///
    /// Identical key contents in separate distributions are
    /// counted independently.
    ///
    /// This value is not a measurement of allocated bytes or
    /// process-level memory consumption.
    ///
    /// Returns `None` if the aggregate cannot be represented
    /// using the platform's unsigned pointer-sized integer.
    #[must_use]
    pub fn checked_total(&self) -> Option<usize> {
        self.as_array()
            .into_iter()
            .try_fold(0_usize, usize::checked_add)
    }
}

// -----------------------------------------------------------------------------
// Canonical lexical profile
// -----------------------------------------------------------------------------

/// Immutable source-derived handcrafted lexical profile.
///
/// A profile owns the frequency distributions and scalar
/// observations required by all eleven canonical lexical
/// features.
///
/// The source lifetime ensures that borrowed token bytes
/// remain valid throughout the profile's lifetime.
///
/// Profiles do not retain the upstream lexical representation
/// itself.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::profile::LexicalProfile;
///
/// let profile = LexicalProfile::from_source(
///     "return x * x",
/// ).unwrap();
///
/// assert_eq!(profile.source_byte_count(), 12);
/// assert_eq!(profile.token_count(), 4);
/// assert_eq!(profile.line_count(), 1);
///
/// assert_eq!(
///     profile.normalized_tokens().get(&b"IDENT"[..]),
///     Some(&2),
/// );
/// ```
///
/// # Independent Representation Lifetime
///
/// ```rust
/// use aivora_lexer::tokenize;
/// use aivora_lexical::profile::LexicalProfile;
///
/// let source = String::from("return alpha");
///
/// let profile = {
///     let representation = tokenize(&source).unwrap();
///
///     LexicalProfile::from_representation(
///         &representation,
///     ).unwrap()
/// };
///
/// assert_eq!(profile.token_count(), 2);
///
/// assert_eq!(
///     profile.normalized_tokens().get(&b"IDENT"[..]),
///     Some(&1),
/// );
/// ```
///
/// # Privacy
///
/// Standard profile debugging reports aggregate metadata
/// without printing source-derived histogram keys.
///
/// Explicit histogram access still exposes borrowed token
/// bytes and must be handled accordingly.
#[derive(PartialEq, Eq)]
pub struct LexicalProfile<'src> {
    normalized_tokens: TokenHistogram<'src>,
    normalized_bigrams: BigramHistogram<'src>,
    normalized_trigrams: TrigramHistogram<'src>,
    raw_bigrams: BigramHistogram<'src>,
    normalized_lines: LineHistogram<'src>,
    indentation: IndentationHistogram,
    measurements: LexicalMeasurements,
}

impl<'src> LexicalProfile<'src> {
    /// Constructs a canonical profile from UTF-8 source text.
    ///
    /// The source is processed by the canonical upstream lexer.
    ///
    /// The temporary lexical representation is released after
    /// profile construction completes.
    ///
    /// Original token bytes remain borrowed from the source.
    ///
    /// # Errors
    ///
    /// Returns a typed lexical error if upstream tokenization
    /// or frequency distribution construction fails.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexical::profile::LexicalProfile;
    ///
    /// let profile = LexicalProfile::from_source(
    ///     "x + x",
    /// ).unwrap();
    ///
    /// assert_eq!(profile.token_count(), 3);
    /// assert_eq!(profile.line_count(), 1);
    /// ```
    pub fn from_source(source: &'src str) -> LexicalResult<Self> {
        let representation = tokenize(source)?;

        Self::from_representation(&representation)
    }

    /// Constructs a canonical profile from source bytes.
    ///
    /// UTF-8 validity and maximum source length are validated
    /// by the canonical upstream lexer.
    ///
    /// Invalid source bytes are not converted using lossy
    /// Unicode replacement.
    ///
    /// # Errors
    ///
    /// Returns a typed lexical error if source validation,
    /// tokenization or frequency construction fails.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexical::profile::LexicalProfile;
    ///
    /// let profile = LexicalProfile::from_source_bytes(
    ///     b"return 42",
    /// ).unwrap();
    ///
    /// assert_eq!(profile.token_count(), 2);
    ///
    /// assert!(
    ///     LexicalProfile::from_source_bytes(&[0xFF])
    ///         .is_err()
    /// );
    /// ```
    pub fn from_source_bytes(source: &'src [u8]) -> LexicalResult<Self> {
        let representation = tokenize_bytes(source)?;

        Self::from_representation(&representation)
    }

    /// Constructs a profile from an existing lexical representation.
    ///
    /// Frequency construction uses the canonical token
    /// projections and lexical line descriptors.
    ///
    /// The original lexical representation is borrowed only
    /// for the duration of this operation.
    ///
    /// The resulting profile retains the source lifetime,
    /// rather than the representation descriptor lifetime.
    ///
    /// # Representation Contract
    ///
    /// The supplied representation is assumed to satisfy the
    /// upstream lexical representation invariants.
    ///
    /// This constructor does not independently establish that
    /// manually constructed descriptors originated from the
    /// canonical scanner.
    ///
    /// # Errors
    ///
    /// Returns the first encountered recoverable frequency
    /// construction failure.
    ///
    /// Partially constructed profiles are not returned.
    ///
    /// # Complexity
    ///
    /// Construction performs a bounded number of traversals
    /// over the emitted token and lexical line collections.
    ///
    /// Ordered-map insertion costs depend on the number of
    /// distinct keys and their comparison costs.
    ///
    /// Profile storage depends on the number and representation
    /// size of distinct frequency distribution keys.
    pub fn from_representation(
        representation: &LexicalRepresentation<'src>,
    ) -> LexicalResult<Self> {
        let measurements =
            LexicalMeasurements::from_representation(representation);

        let tokens = representation.tokens();

        let normalized_tokens = token_histogram(tokens, TokenView::Normalized)?;

        let normalized_bigrams =
            bigram_histogram(tokens, TokenView::Normalized)?;

        let normalized_trigrams =
            trigram_histogram(tokens, TokenView::Normalized)?;

        let raw_bigrams = bigram_histogram(tokens, TokenView::Raw)?;

        let normalized_lines = line_histogram(representation)?;

        let indentation = indentation_histogram(representation)?;

        Ok(Self {
            normalized_tokens,
            normalized_bigrams,
            normalized_trigrams,
            raw_bigrams,
            normalized_lines,
            indentation,
            measurements,
        })
    }

    /// Returns the canonical profile for an empty source fragment.
    ///
    /// All frequency distributions and scalar measurements
    /// are empty.
    ///
    /// Construction does not allocate histogram entries.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexical::profile::LexicalProfile;
    ///
    /// let profile = LexicalProfile::empty();
    ///
    /// assert!(profile.is_source_empty());
    /// assert!(profile.is_empty());
    /// assert_eq!(profile.token_count(), 0);
    /// ```
    #[must_use]
    pub fn empty() -> Self {
        Self {
            normalized_tokens: TokenHistogram::new(),
            normalized_bigrams: BigramHistogram::new(),
            normalized_trigrams: TrigramHistogram::new(),
            raw_bigrams: BigramHistogram::new(),
            normalized_lines: LineHistogram::new(),
            indentation: IndentationHistogram::new(),
            measurements: LexicalMeasurements::empty(),
        }
    }

    // -------------------------------------------------------------------------
    // Frequency distribution accessors
    // -------------------------------------------------------------------------

    /// Returns the normalized token frequency distribution.
    ///
    /// Consuming features: F01 and F04.
    #[must_use]
    pub const fn normalized_tokens(&self) -> &TokenHistogram<'src> {
        &self.normalized_tokens
    }

    /// Returns the normalized bigram frequency distribution.
    ///
    /// Consuming features: F02 and F05.
    #[must_use]
    pub const fn normalized_bigrams(&self) -> &BigramHistogram<'src> {
        &self.normalized_bigrams
    }

    /// Returns the normalized trigram frequency distribution.
    ///
    /// Consuming feature: F03.
    #[must_use]
    pub const fn normalized_trigrams(&self) -> &TrigramHistogram<'src> {
        &self.normalized_trigrams
    }

    /// Returns the raw bigram frequency distribution.
    ///
    /// Consuming feature: F06.
    ///
    /// Raw token projection preserves identifier spellings
    /// while retaining canonical literal normalization.
    #[must_use]
    pub const fn raw_bigrams(&self) -> &BigramHistogram<'src> {
        &self.raw_bigrams
    }

    /// Returns the normalized lexical line frequency distribution.
    ///
    /// Consuming feature: F07.
    ///
    /// Line signatures preserve ordered token boundaries but
    /// exclude indentation measurements.
    #[must_use]
    pub const fn normalized_lines(&self) -> &LineHistogram<'src> {
        &self.normalized_lines
    }

    /// Returns the lexical indentation frequency distribution.
    ///
    /// Consuming feature: F08.
    #[must_use]
    pub const fn indentation(&self) -> &IndentationHistogram {
        &self.indentation
    }

    // -------------------------------------------------------------------------
    // Scalar measurement accessors
    // -------------------------------------------------------------------------

    /// Returns a copy of all scalar source measurements.
    ///
    /// Consuming features: F09, F10 and F11.
    ///
    /// This operation performs no heap allocation.
    #[must_use]
    pub const fn measurements(&self) -> LexicalMeasurements {
        self.measurements
    }

    /// Returns the original source length measured in bytes.
    ///
    /// Consuming feature: F09.
    #[must_use]
    pub const fn source_byte_count(&self) -> u64 {
        self.measurements.source_byte_count()
    }

    /// Returns the number of emitted lexical tokens.
    ///
    /// Consuming feature: F10.
    #[must_use]
    pub const fn token_count(&self) -> u64 {
        self.measurements.token_count()
    }

    /// Returns the number of emitted nonempty lexical lines.
    ///
    /// Consuming feature: F11.
    #[must_use]
    pub const fn line_count(&self) -> u64 {
        self.measurements.line_count()
    }

    // -------------------------------------------------------------------------
    // Aggregate metadata
    // -------------------------------------------------------------------------

    /// Returns whether the profile contains no lexical tokens.
    ///
    /// Whitespace-only and comment-only source fragments can
    /// produce lexically empty profiles while retaining a
    /// nonzero original source byte count.
    ///
    /// This predicate does not establish experimental dataset
    /// eligibility.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.measurements.is_token_empty()
    }

    /// Returns whether the original source contained zero bytes.
    #[must_use]
    pub const fn is_source_empty(&self) -> bool {
        self.measurements.is_source_empty()
    }

    /// Returns whether at least one lexical token was emitted.
    #[must_use]
    pub const fn has_tokens(&self) -> bool {
        !self.measurements.is_token_empty()
    }

    /// Returns whether at least one lexical line was emitted.
    #[must_use]
    pub const fn has_lines(&self) -> bool {
        !self.measurements.is_line_empty()
    }

    /// Returns distinct-key cardinalities for all distributions.
    ///
    /// Cardinalities are diagnostic metadata rather than
    /// canonical numerical feature values.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use aivora_lexical::profile::LexicalProfile;
    ///
    /// let profile = LexicalProfile::from_source(
    ///     "x + x",
    /// ).unwrap();
    ///
    /// let sizes = profile.histogram_sizes();
    ///
    /// assert_eq!(sizes.normalized_tokens(), 2);
    /// assert_eq!(sizes.normalized_bigrams(), 2);
    /// assert_eq!(sizes.normalized_trigrams(), 1);
    /// ```
    #[must_use]
    pub fn histogram_sizes(&self) -> LexicalHistogramSizes {
        LexicalHistogramSizes {
            normalized_tokens: self.normalized_tokens.len(),
            normalized_bigrams: self.normalized_bigrams.len(),
            normalized_trigrams: self.normalized_trigrams.len(),
            raw_bigrams: self.raw_bigrams.len(),
            normalized_lines: self.normalized_lines.len(),
            indentation: self.indentation.len(),
        }
    }
}

impl Default for LexicalProfile<'_> {
    /// Returns the canonical empty-source profile.
    fn default() -> Self {
        Self::empty()
    }
}

// -----------------------------------------------------------------------------
// Privacy-conscious diagnostic representation
// -----------------------------------------------------------------------------

impl fmt::Debug for LexicalProfile<'_> {
    /// Formats aggregate profile metadata without source keys.
    ///
    /// The diagnostic representation includes scalar source
    /// measurements and distinct histogram cardinalities.
    ///
    /// Individual token bytes and line signatures are not
    /// intentionally reproduced.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("LexicalProfile")
            .field("measurements", &self.measurements)
            .field("histogram_sizes", &self.histogram_sizes())
            .finish()
    }
}

// -----------------------------------------------------------------------------
// Canonical construction functions
// -----------------------------------------------------------------------------

/// Builds a canonical lexical profile from UTF-8 source text.
///
/// This function delegates to [`LexicalProfile::from_source`].
///
/// # Errors
///
/// Propagates upstream lexical analysis and recoverable
/// frequency distribution construction failures.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::profile::build_profile;
///
/// let profile = build_profile("return x").unwrap();
///
/// assert_eq!(profile.token_count(), 2);
/// assert_eq!(profile.line_count(), 1);
/// ```
pub fn build_profile(source: &str) -> LexicalResult<LexicalProfile<'_>> {
    LexicalProfile::from_source(source)
}

/// Builds a canonical lexical profile from source bytes.
///
/// This function delegates to
/// [`LexicalProfile::from_source_bytes`].
///
/// # Errors
///
/// Propagates source validation, upstream lexical analysis
/// and recoverable frequency construction failures.
///
/// # Examples
///
/// ```rust
/// use aivora_lexical::profile::build_profile_bytes;
///
/// let profile = build_profile_bytes(b"x + y").unwrap();
///
/// assert_eq!(profile.token_count(), 3);
/// ```
pub fn build_profile_bytes(source: &[u8]) -> LexicalResult<LexicalProfile<'_>> {
    LexicalProfile::from_source_bytes(source)
}

/// Builds a canonical profile from an existing representation.
///
/// This function delegates to
/// [`LexicalProfile::from_representation`].
///
/// # Errors
///
/// Propagates recoverable frequency construction failures.
///
/// # Examples
///
/// ```rust
/// use aivora_lexer::tokenize;
/// use aivora_lexical::profile::build_profile_from_representation;
///
/// let representation = tokenize("return x").unwrap();
///
/// let profile = build_profile_from_representation(
///     &representation,
/// ).unwrap();
///
/// assert_eq!(profile.token_count(), 2);
/// ```
pub fn build_profile_from_representation<'src>(
    representation: &LexicalRepresentation<'src>,
) -> LexicalResult<LexicalProfile<'src>> {
    LexicalProfile::from_representation(representation)
}

// -----------------------------------------------------------------------------
// Unit tests
// -----------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    use aivora_lexer::{LexerError, MAX_SOURCE_BYTES};

    use crate::error::LexicalError;

    use crate::histogram::{
        Histogram, has_positive_frequencies, total_frequency,
    };

    use crate::ngram::{Bigram, Trigram};

    // -------------------------------------------------------------------------
    // Scalar measurement construction
    // -------------------------------------------------------------------------

    #[test]
    fn measurements_preserve_supplied_values() {
        let measurements = LexicalMeasurements::new(100, 25, 5);

        assert_eq!(measurements.source_byte_count(), 100,);

        assert_eq!(measurements.token_count(), 25);
        assert_eq!(measurements.line_count(), 5);
    }

    #[test]
    fn measurements_accept_zero_values() {
        let measurements = LexicalMeasurements::new(0, 0, 0);

        assert!(measurements.is_empty());
    }

    #[test]
    fn empty_measurements_are_all_zero() {
        let measurements = LexicalMeasurements::empty();

        assert_eq!(measurements.as_array(), [0, 0, 0],);
    }

    #[test]
    fn default_measurements_are_empty() {
        assert_eq!(
            LexicalMeasurements::default(),
            LexicalMeasurements::empty(),
        );
    }

    #[test]
    fn measurements_preserve_maximum_unsigned_values() {
        let measurements =
            LexicalMeasurements::new(u64::MAX, u64::MAX, u64::MAX);

        assert_eq!(measurements.as_array(), [u64::MAX; 3],);
    }

    #[test]
    fn measurements_use_canonical_array_order() {
        let measurements = LexicalMeasurements::new(100, 20, 4);

        assert_eq!(measurements.as_array(), [100, 20, 4],);
    }

    #[test]
    fn source_empty_predicate_uses_byte_count() {
        assert!(LexicalMeasurements::empty().is_source_empty());

        assert!(!LexicalMeasurements::new(1, 0, 0).is_source_empty());
    }

    #[test]
    fn token_empty_predicate_uses_token_count() {
        assert!(LexicalMeasurements::new(10, 0, 0).is_token_empty());

        assert!(!LexicalMeasurements::new(10, 1, 1).is_token_empty());
    }

    #[test]
    fn line_empty_predicate_uses_line_count() {
        assert!(LexicalMeasurements::new(10, 0, 0).is_line_empty());

        assert!(!LexicalMeasurements::new(10, 1, 1).is_line_empty());
    }

    #[test]
    fn nonzero_source_measurement_is_not_empty() {
        let measurements = LexicalMeasurements::new(1, 0, 0);

        assert!(!measurements.is_empty());
    }

    #[test]
    fn nonzero_token_measurement_is_not_empty() {
        let measurements = LexicalMeasurements::new(0, 1, 0);

        assert!(!measurements.is_empty());
    }

    #[test]
    fn nonzero_line_measurement_is_not_empty() {
        let measurements = LexicalMeasurements::new(0, 0, 1);

        assert!(!measurements.is_empty());
    }

    #[test]
    fn measurements_are_copyable() {
        let first = LexicalMeasurements::new(10, 3, 1);

        let second = first;

        assert_eq!(first, second);
    }

    #[test]
    fn measurements_use_twenty_four_bytes() {
        assert_eq!(core::mem::size_of::<LexicalMeasurements>(), 24,);
    }
    #[test]
    fn measurements_support_const_access() {
        const MEASUREMENTS: LexicalMeasurements =
            LexicalMeasurements::new(12, 4, 1);

        const VALUES: [u64; 3] = MEASUREMENTS.as_array();

        const EMPTY: bool = MEASUREMENTS.is_empty();

        const {
            assert!(!EMPTY);
        }

        assert_eq!(VALUES, [12, 4, 1]);
    }

    #[test]
    fn measurements_are_derived_from_representation() {
        let source = "return x * x";

        let representation = tokenize(source).unwrap();

        let measurements =
            LexicalMeasurements::from_representation(&representation);

        assert_eq!(measurements.as_array(), [12, 4, 1],);
    }

    #[test]
    fn measurements_preserve_utf8_byte_length() {
        let source = "π";

        let representation = tokenize(source).unwrap();

        let measurements =
            LexicalMeasurements::from_representation(&representation);

        assert_eq!(measurements.source_byte_count(), source.len() as u64,);

        assert_eq!(measurements.token_count(), 1);
        assert_eq!(measurements.line_count(), 1);
    }

    // -------------------------------------------------------------------------
    // Canonical empty profiles
    // -------------------------------------------------------------------------

    #[test]
    fn empty_profile_has_zero_measurements() {
        let profile = LexicalProfile::empty();

        assert_eq!(profile.measurements(), LexicalMeasurements::empty(),);
    }

    #[test]
    fn empty_profile_has_empty_distributions() {
        let profile = LexicalProfile::empty();

        assert!(profile.normalized_tokens().is_empty());
        assert!(profile.normalized_bigrams().is_empty());
        assert!(profile.normalized_trigrams().is_empty());
        assert!(profile.raw_bigrams().is_empty());
        assert!(profile.normalized_lines().is_empty());
        assert!(profile.indentation().is_empty());
    }

    #[test]
    fn empty_profile_metadata_is_consistent() {
        let profile = LexicalProfile::empty();

        assert!(profile.is_empty());
        assert!(profile.is_source_empty());
        assert!(!profile.has_tokens());
        assert!(!profile.has_lines());
    }

    #[test]
    fn default_profile_matches_empty_profile() {
        assert_eq!(LexicalProfile::default(), LexicalProfile::empty(),);
    }

    #[test]
    fn empty_source_matches_explicit_empty_profile() {
        let profile = LexicalProfile::from_source("").unwrap();

        assert_eq!(profile, LexicalProfile::empty(),);
    }

    #[test]
    fn empty_source_bytes_match_empty_profile() {
        let profile = LexicalProfile::from_source_bytes(b"").unwrap();

        assert_eq!(profile, LexicalProfile::empty(),);
    }

    #[test]
    fn whitespace_only_source_preserves_byte_count() {
        let source = " \t\n\r\n";

        let profile = LexicalProfile::from_source(source).unwrap();

        assert_eq!(profile.source_byte_count(), source.len() as u64,);

        assert!(profile.is_empty());
        assert!(!profile.is_source_empty());
    }

    #[test]
    fn whitespace_only_source_has_empty_histograms() {
        let profile = LexicalProfile::from_source(" \t\n").unwrap();

        assert!(profile.histogram_sizes().is_empty());
    }

    #[test]
    fn comment_only_source_preserves_byte_count() {
        let source = "# ignored source";

        let profile = LexicalProfile::from_source(source).unwrap();

        assert_eq!(profile.source_byte_count(), source.len() as u64,);

        assert_eq!(profile.token_count(), 0);
        assert_eq!(profile.line_count(), 0);
    }

    #[test]
    fn comment_only_source_has_empty_distributions() {
        let profile =
            LexicalProfile::from_source("# first\n    # second\n").unwrap();

        assert!(profile.is_empty());

        assert!(profile.histogram_sizes().is_empty());
    }

    // -------------------------------------------------------------------------
    // Source construction paths
    // -------------------------------------------------------------------------

    #[test]
    fn source_constructor_preserves_exact_measurements() {
        let profile = LexicalProfile::from_source("return x * x").unwrap();

        assert_eq!(profile.source_byte_count(), 12);
        assert_eq!(profile.token_count(), 4);
        assert_eq!(profile.line_count(), 1);
    }

    #[test]
    fn byte_constructor_matches_text_constructor() {
        let source = "return café";

        let from_text = LexicalProfile::from_source(source).unwrap();

        let from_bytes =
            LexicalProfile::from_source_bytes(source.as_bytes()).unwrap();

        assert_eq!(from_text, from_bytes);
    }

    #[test]
    fn representation_constructor_matches_source_constructor() {
        let source = "def f(x):\n    return x";

        let representation = tokenize(source).unwrap();

        let from_representation =
            LexicalProfile::from_representation(&representation).unwrap();

        let from_source = LexicalProfile::from_source(source).unwrap();

        assert_eq!(from_representation, from_source,);
    }

    #[test]
    fn build_profile_matches_associated_constructor() {
        let source = "x + y";

        assert_eq!(
            build_profile(source).unwrap(),
            LexicalProfile::from_source(source).unwrap(),
        );
    }

    #[test]
    fn byte_builder_matches_associated_constructor() {
        let source = b"x + y";

        assert_eq!(
            build_profile_bytes(source).unwrap(),
            LexicalProfile::from_source_bytes(source).unwrap(),
        );
    }

    #[test]
    fn representation_builder_matches_constructor() {
        let representation = tokenize("x + y").unwrap();

        assert_eq!(
            build_profile_from_representation(&representation,).unwrap(),
            LexicalProfile::from_representation(&representation,).unwrap(),
        );
    }

    #[test]
    fn all_construction_paths_match() {
        let source = "def f(x):\n    return x + 42";

        let representation = tokenize(source).unwrap();

        let expected = build_profile(source).unwrap();

        assert_eq!(expected, build_profile_bytes(source.as_bytes()).unwrap(),);

        assert_eq!(
            expected,
            build_profile_from_representation(&representation,).unwrap(),
        );
    }

    // -------------------------------------------------------------------------
    // Upstream source error propagation
    // -------------------------------------------------------------------------

    #[test]
    fn invalid_utf8_is_rejected() {
        let error = LexicalProfile::from_source_bytes(&[0xFF]).unwrap_err();

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::InvalidUtf8(_))
        ));
    }

    #[test]
    fn invalid_utf8_retains_input_error_classification() {
        let error = build_profile_bytes(&[0xFF]).unwrap_err();

        assert!(error.is_lexer_error());
        assert!(error.is_input_error());
        assert!(!error.is_resource_error());
    }

    #[test]
    fn invalid_utf8_retains_original_error_identifier() {
        let error = build_profile_bytes(&[0xFF]).unwrap_err();

        assert_eq!(
            error.lexer_error().map(LexerError::code),
            Some("invalid_utf8"),
        );
    }

    #[test]
    fn oversized_text_source_is_rejected() {
        let source = "x".repeat(MAX_SOURCE_BYTES + 1);

        let error = LexicalProfile::from_source(&source).unwrap_err();

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::SourceTooLarge { .. })
        ));
    }

    #[test]
    fn oversized_byte_source_is_rejected() {
        let source = vec![b'x'; MAX_SOURCE_BYTES + 1];

        let error = LexicalProfile::from_source_bytes(&source).unwrap_err();

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::SourceTooLarge { .. })
        ));
    }

    #[test]
    fn oversized_source_preserves_error_metadata() {
        let source = "x".repeat(MAX_SOURCE_BYTES + 1);

        let error = build_profile(&source).unwrap_err();

        match error.lexer_error() {
            Some(LexerError::SourceTooLarge {
                actual_bytes,
                max_bytes,
            }) => {
                assert_eq!(*actual_bytes, MAX_SOURCE_BYTES + 1,);

                assert_eq!(*max_bytes, MAX_SOURCE_BYTES,);
            }

            other => {
                panic!("unexpected upstream error: {other:?}");
            }
        }
    }

    #[test]
    fn size_validation_precedes_utf8_validation() {
        let source = vec![0xFF; MAX_SOURCE_BYTES + 1];

        let error = build_profile_bytes(&source).unwrap_err();

        assert!(matches!(
            error,
            LexicalError::Lexer(LexerError::SourceTooLarge { .. })
        ));
    }

    // -------------------------------------------------------------------------
    // Exact canonical distribution construction
    // -------------------------------------------------------------------------

    #[test]
    fn normalized_token_distribution_is_exact() {
        let profile = build_profile("return x * x").unwrap();

        let expected: TokenHistogram<'_> = Histogram::from([
            (&b"*"[..], 1),
            (&b"IDENT"[..], 2),
            (&b"return"[..], 1),
        ]);

        assert_eq!(profile.normalized_tokens(), &expected,);
    }

    #[test]
    fn normalized_bigram_distribution_is_exact() {
        let profile = build_profile("return x * x").unwrap();

        let expected: BigramHistogram<'_> = Histogram::from([
            ([&b"return"[..], &b"IDENT"[..]], 1),
            ([&b"IDENT"[..], &b"*"[..]], 1),
            ([&b"*"[..], &b"IDENT"[..]], 1),
        ]);

        assert_eq!(profile.normalized_bigrams(), &expected,);
    }

    #[test]
    fn normalized_trigram_distribution_is_exact() {
        let profile = build_profile("return x * x").unwrap();

        let expected: TrigramHistogram<'_> = Histogram::from([
            ([&b"return"[..], &b"IDENT"[..], &b"*"[..]], 1),
            ([&b"IDENT"[..], &b"*"[..], &b"IDENT"[..]], 1),
        ]);

        assert_eq!(profile.normalized_trigrams(), &expected,);
    }

    #[test]
    fn raw_bigram_distribution_is_exact() {
        let profile = build_profile("return x * x").unwrap();

        let expected: BigramHistogram<'_> = Histogram::from([
            ([&b"return"[..], &b"x"[..]], 1),
            ([&b"x"[..], &b"*"[..]], 1),
            ([&b"*"[..], &b"x"[..]], 1),
        ]);

        assert_eq!(profile.raw_bigrams(), &expected,);
    }

    #[test]
    fn normalized_line_distribution_is_exact() {
        let profile = build_profile("return x\nreturn y").unwrap();

        let key: Vec<&[u8]> = vec![b"return", b"IDENT"];

        let expected = Histogram::from([(key, 2)]);

        assert_eq!(profile.normalized_lines(), &expected,);
    }

    #[test]
    fn indentation_distribution_is_exact() {
        let profile = build_profile("x\n    y\n    z").unwrap();

        let expected = Histogram::from([(0, 1), (4, 2)]);

        assert_eq!(profile.indentation(), &expected,);
    }

    // -------------------------------------------------------------------------
    // Short source representations
    // -------------------------------------------------------------------------

    #[test]
    fn single_token_profile_has_no_ngrams() {
        let profile = build_profile("x").unwrap();

        assert_eq!(profile.token_count(), 1);

        assert!(profile.normalized_bigrams().is_empty());

        assert!(profile.normalized_trigrams().is_empty());

        assert!(profile.raw_bigrams().is_empty());
    }

    #[test]
    fn single_token_profile_has_one_line() {
        let profile = build_profile("x").unwrap();

        assert_eq!(profile.line_count(), 1);
        assert_eq!(profile.normalized_lines().len(), 1);
    }

    #[test]
    fn two_token_profile_has_one_bigram() {
        let profile = build_profile("return x").unwrap();

        assert_eq!(total_frequency(profile.normalized_bigrams(),).unwrap(), 1,);

        assert_eq!(total_frequency(profile.raw_bigrams()).unwrap(), 1,);
    }

    #[test]
    fn two_token_profile_has_no_trigrams() {
        let profile = build_profile("return x").unwrap();

        assert!(profile.normalized_trigrams().is_empty());
    }

    #[test]
    fn three_token_profile_has_one_trigram() {
        let profile = build_profile("x + y").unwrap();

        assert_eq!(total_frequency(profile.normalized_trigrams(),).unwrap(), 1,);
    }

    #[test]
    fn single_token_profile_has_zero_indentation_level() {
        let profile = build_profile("x").unwrap();

        assert_eq!(profile.indentation().get(&0), Some(&1),);
    }

    // -------------------------------------------------------------------------
    // Distribution cardinality invariants
    // -------------------------------------------------------------------------

    fn assert_cardinality_invariants(profile: &LexicalProfile<'_>) {
        let tokens = profile.token_count();
        let lines = profile.line_count();

        assert_eq!(
            total_frequency(profile.normalized_tokens(),).unwrap(),
            tokens,
        );

        assert_eq!(
            total_frequency(profile.normalized_bigrams(),).unwrap(),
            tokens.saturating_sub(1),
        );

        assert_eq!(
            total_frequency(profile.normalized_trigrams(),).unwrap(),
            tokens.saturating_sub(2),
        );

        assert_eq!(
            total_frequency(profile.raw_bigrams()).unwrap(),
            tokens.saturating_sub(1),
        );

        assert_eq!(
            total_frequency(profile.normalized_lines(),).unwrap(),
            lines,
        );

        assert_eq!(total_frequency(profile.indentation()).unwrap(), lines,);
    }

    fn assert_positive_frequency_invariants(profile: &LexicalProfile<'_>) {
        assert!(has_positive_frequencies(profile.normalized_tokens(),));

        assert!(has_positive_frequencies(profile.normalized_bigrams(),));

        assert!(has_positive_frequencies(profile.normalized_trigrams(),));

        assert!(has_positive_frequencies(profile.raw_bigrams(),));

        assert!(has_positive_frequencies(profile.normalized_lines(),));

        assert!(has_positive_frequencies(profile.indentation(),));
    }

    #[test]
    fn empty_profile_satisfies_cardinality_invariants() {
        let profile = LexicalProfile::empty();

        assert_cardinality_invariants(&profile);
    }

    #[test]
    fn single_token_satisfies_cardinality_invariants() {
        let profile = build_profile("x").unwrap();

        assert_cardinality_invariants(&profile);
    }

    #[test]
    fn two_tokens_satisfy_cardinality_invariants() {
        let profile = build_profile("return x").unwrap();

        assert_cardinality_invariants(&profile);
    }

    #[test]
    fn multiline_source_satisfies_cardinality_invariants() {
        let profile = build_profile("def f(x):\n    return x + 42").unwrap();

        assert_cardinality_invariants(&profile);
    }

    #[test]
    fn canonical_profiles_have_positive_frequencies() {
        let sources = [
            "",
            "x",
            "return x",
            "return x * x",
            "a\nb\nc",
            "def f(x):\n    return x",
            "# ignored\n\n",
            "x = '''a\nb\nc'''",
            "café + π",
        ];

        for source in sources {
            let profile = build_profile(source).unwrap();

            assert_positive_frequency_invariants(&profile);

            assert_cardinality_invariants(&profile);
        }
    }

    #[test]
    fn normalized_line_keys_are_never_empty() {
        let profile = build_profile("x\n\n# ignored\n    y").unwrap();

        assert!(profile.normalized_lines().keys().all(|key| !key.is_empty()));
    }

    // -------------------------------------------------------------------------
    // Identifier and literal normalization
    // -------------------------------------------------------------------------

    #[test]
    fn identifier_renaming_preserves_normalized_tokens() {
        let first = build_profile("return x * x").unwrap();

        let second = build_profile("return n * n").unwrap();

        assert_eq!(first.normalized_tokens(), second.normalized_tokens(),);
    }

    #[test]
    fn identifier_renaming_preserves_normalized_bigrams() {
        let first = build_profile("return x * x").unwrap();

        let second = build_profile("return n * n").unwrap();

        assert_eq!(first.normalized_bigrams(), second.normalized_bigrams(),);
    }

    #[test]
    fn identifier_renaming_preserves_normalized_trigrams() {
        let first = build_profile("return x * x").unwrap();

        let second = build_profile("return n * n").unwrap();

        assert_eq!(first.normalized_trigrams(), second.normalized_trigrams(),);
    }

    #[test]
    fn identifier_renaming_preserves_normalized_lines() {
        let first = build_profile("return x * x").unwrap();

        let second = build_profile("return n * n").unwrap();

        assert_eq!(first.normalized_lines(), second.normalized_lines(),);
    }

    #[test]
    fn identifier_renaming_changes_raw_bigrams() {
        let first = build_profile("return x * x").unwrap();

        let second = build_profile("return n * n").unwrap();

        assert_ne!(first.raw_bigrams(), second.raw_bigrams(),);
    }

    #[test]
    fn equal_length_identifier_renaming_preserves_measurements() {
        let first = build_profile("return x").unwrap();

        let second = build_profile("return y").unwrap();

        assert_eq!(first.measurements(), second.measurements(),);
    }

    #[test]
    fn unequal_identifier_lengths_change_source_byte_count() {
        let first = build_profile("return x").unwrap();

        let second = build_profile("return identifier").unwrap();

        assert_ne!(first.source_byte_count(), second.source_byte_count(),);

        assert_eq!(first.token_count(), second.token_count(),);
    }

    #[test]
    fn numeric_literal_changes_preserve_raw_bigrams() {
        let first = build_profile("return 42").unwrap();

        let second = build_profile("return 99").unwrap();

        assert_eq!(first.raw_bigrams(), second.raw_bigrams(),);
    }

    #[test]
    fn string_literal_changes_preserve_raw_bigrams() {
        let first = build_profile("return 'a'").unwrap();

        let second = build_profile("return 'b'").unwrap();

        assert_eq!(first.raw_bigrams(), second.raw_bigrams(),);
    }

    #[test]
    fn literal_type_changes_affect_normalized_distributions() {
        let first = build_profile("return 42").unwrap();

        let second = build_profile("return '42'").unwrap();

        assert_ne!(first.normalized_tokens(), second.normalized_tokens(),);
    }

    // -------------------------------------------------------------------------
    // Line boundary and indentation semantics
    // -------------------------------------------------------------------------

    #[test]
    fn bigrams_cross_lexical_line_boundaries() {
        let profile = build_profile("a\nb").unwrap();

        let key: Bigram<'_> = [b"a", b"b"];

        assert_eq!(profile.raw_bigrams().get(&key), Some(&1),);
    }

    #[test]
    fn trigrams_cross_multiple_lexical_lines() {
        let profile = build_profile("a\nb\nc").unwrap();

        let key: Trigram<'_> = [b"IDENT", b"IDENT", b"IDENT"];

        assert_eq!(profile.normalized_trigrams().get(&key), Some(&1),);
    }

    #[test]
    fn comments_do_not_interrupt_ngram_windows() {
        let profile = build_profile("a # ignored\nb").unwrap();

        let key: Bigram<'_> = [b"a", b"b"];

        assert_eq!(profile.raw_bigrams().get(&key), Some(&1),);
    }

    #[test]
    fn blank_lines_do_not_increase_lexical_line_count() {
        let profile = build_profile("x\n\n\n y").unwrap();

        assert_eq!(profile.line_count(), 2);
    }

    #[test]
    fn comment_only_lines_do_not_increase_line_count() {
        let profile = build_profile("x\n# ignored\ny").unwrap();

        assert_eq!(profile.line_count(), 2);
    }

    #[test]
    fn indentation_changes_preserve_line_signatures() {
        let first = build_profile("x\ny").unwrap();

        let second = build_profile("x\n    y").unwrap();

        assert_eq!(first.normalized_lines(), second.normalized_lines(),);

        assert_ne!(first.indentation(), second.indentation(),);
    }

    #[test]
    fn tab_and_four_spaces_produce_equal_indentation() {
        let first = build_profile("\tx").unwrap();

        let second = build_profile("    x").unwrap();

        assert_eq!(first.indentation(), second.indentation(),);
    }

    #[test]
    fn form_feed_contributes_one_indentation_unit() {
        let profile = build_profile("\x0Cx").unwrap();

        assert_eq!(profile.indentation().get(&1), Some(&1),);
    }

    #[test]
    fn mixed_indentation_preserves_canonical_width() {
        let profile = build_profile(" \t\x0Cx").unwrap();

        assert_eq!(profile.indentation().get(&6), Some(&1),);
    }

    #[test]
    fn multiline_string_does_not_create_internal_lines() {
        let profile = build_profile("x = '''a\nb\nc'''").unwrap();

        assert_eq!(profile.token_count(), 3);
        assert_eq!(profile.line_count(), 1);

        assert_eq!(profile.indentation(), &Histogram::from([(0, 1)]),);
    }

    #[test]
    fn crlf_preserves_lexical_distributions() {
        let first = build_profile("x\n    y").unwrap();

        let second = build_profile("x\r\n    y").unwrap();

        assert_eq!(first.normalized_tokens(), second.normalized_tokens(),);

        assert_eq!(first.normalized_bigrams(), second.normalized_bigrams(),);

        assert_eq!(first.normalized_trigrams(), second.normalized_trigrams(),);

        assert_eq!(first.raw_bigrams(), second.raw_bigrams(),);

        assert_eq!(first.normalized_lines(), second.normalized_lines(),);

        assert_eq!(first.indentation(), second.indentation(),);

        assert_ne!(first.source_byte_count(), second.source_byte_count(),);
    }

    // -------------------------------------------------------------------------
    // Unicode source representations
    // -------------------------------------------------------------------------

    #[test]
    fn unicode_source_measurement_uses_bytes() {
        let source = "café + π";

        let profile = build_profile(source).unwrap();

        assert_eq!(profile.source_byte_count(), source.len() as u64,);

        assert_ne!(profile.source_byte_count(), source.chars().count() as u64,);
    }

    #[test]
    fn unicode_identifiers_are_normalized() {
        let profile = build_profile("café + π").unwrap();

        assert_eq!(profile.normalized_tokens().get(&b"IDENT"[..]), Some(&2),);
    }

    #[test]
    fn raw_bigrams_preserve_unicode_identifier_bytes() {
        let profile = build_profile("café + π").unwrap();

        let first: Bigram<'_> = ["café".as_bytes(), b"+"];

        let second: Bigram<'_> = [b"+", "π".as_bytes()];

        assert_eq!(profile.raw_bigrams().get(&first), Some(&1),);

        assert_eq!(profile.raw_bigrams().get(&second), Some(&1),);
    }

    // -------------------------------------------------------------------------
    // Histogram cardinality metadata
    // -------------------------------------------------------------------------

    #[test]
    fn empty_profile_has_zero_histogram_sizes() {
        let profile = LexicalProfile::empty();

        let sizes = profile.histogram_sizes();

        assert_eq!(sizes.as_array(), [0; 6]);
        assert_eq!(sizes.checked_total(), Some(0));
        assert!(sizes.is_empty());
    }

    #[test]
    fn histogram_sizes_match_actual_distributions() {
        let profile = build_profile("return x * x").unwrap();

        let sizes = profile.histogram_sizes();

        assert_eq!(
            sizes.normalized_tokens(),
            profile.normalized_tokens().len(),
        );

        assert_eq!(
            sizes.normalized_bigrams(),
            profile.normalized_bigrams().len(),
        );

        assert_eq!(
            sizes.normalized_trigrams(),
            profile.normalized_trigrams().len(),
        );

        assert_eq!(sizes.raw_bigrams(), profile.raw_bigrams().len(),);

        assert_eq!(sizes.normalized_lines(), profile.normalized_lines().len(),);

        assert_eq!(sizes.indentation(), profile.indentation().len(),);
    }

    #[test]
    fn analytical_fixture_has_expected_histogram_sizes() {
        let profile = build_profile("return x * x").unwrap();

        let sizes = profile.histogram_sizes();

        assert_eq!(sizes.as_array(), [3, 3, 2, 3, 1, 1],);
    }

    #[test]
    fn histogram_size_total_counts_all_distributions() {
        let profile = build_profile("return x * x").unwrap();

        assert_eq!(profile.histogram_sizes().checked_total(), Some(13),);
    }

    #[test]
    fn histogram_size_total_rejects_overflow() {
        let sizes = LexicalHistogramSizes {
            normalized_tokens: usize::MAX,
            normalized_bigrams: 1,
            normalized_trigrams: 0,
            raw_bigrams: 0,
            normalized_lines: 0,
            indentation: 0,
        };

        assert_eq!(sizes.checked_total(), None);
    }

    #[test]
    fn histogram_size_total_accepts_maximum_value() {
        let sizes = LexicalHistogramSizes {
            normalized_tokens: usize::MAX - 1,
            normalized_bigrams: 1,
            normalized_trigrams: 0,
            raw_bigrams: 0,
            normalized_lines: 0,
            indentation: 0,
        };

        assert_eq!(sizes.checked_total(), Some(usize::MAX),);
    }

    #[test]
    fn nonempty_histogram_sizes_are_not_empty() {
        let profile = build_profile("x").unwrap();

        assert!(!profile.histogram_sizes().is_empty());
    }

    #[test]
    fn histogram_size_metadata_is_copyable() {
        let profile = build_profile("x").unwrap();

        let first = profile.histogram_sizes();
        let second = first;

        assert_eq!(first, second);
    }

    // -------------------------------------------------------------------------
    // Public scalar and emptiness accessors
    // -------------------------------------------------------------------------

    #[test]
    fn scalar_accessors_match_measurements() {
        let profile = build_profile("return x").unwrap();

        let measurements = profile.measurements();

        assert_eq!(
            profile.source_byte_count(),
            measurements.source_byte_count(),
        );

        assert_eq!(profile.token_count(), measurements.token_count(),);

        assert_eq!(profile.line_count(), measurements.line_count(),);
    }

    #[test]
    fn nonempty_profile_reports_token_presence() {
        let profile = build_profile("x").unwrap();

        assert!(profile.has_tokens());
        assert!(!profile.is_empty());
    }

    #[test]
    fn nonempty_profile_reports_line_presence() {
        let profile = build_profile("x").unwrap();

        assert!(profile.has_lines());
    }

    #[test]
    fn whitespace_profile_distinguishes_lexical_emptiness() {
        let profile = build_profile(" ").unwrap();

        assert!(profile.is_empty());
        assert!(!profile.is_source_empty());
        assert!(!profile.has_tokens());
        assert!(!profile.has_lines());
    }

    // -------------------------------------------------------------------------
    // Borrowing and lifetime independence
    // -------------------------------------------------------------------------

    #[test]
    fn profile_outlives_upstream_descriptor_collection() {
        let source = String::from("return alpha");

        let profile = {
            let representation = tokenize(&source).unwrap();

            LexicalProfile::from_representation(&representation).unwrap()
        };

        assert_eq!(profile.token_count(), 2);

        let key: Bigram<'_> = [b"return", b"alpha"];

        assert_eq!(profile.raw_bigrams().get(&key), Some(&1),);
    }

    #[test]
    fn raw_bigram_keys_borrow_original_source_bytes() {
        let source = String::from("alpha + beta");

        let profile = build_profile(&source).unwrap();

        let key: Bigram<'_> = [b"alpha", b"+"];

        let (stored_key, _) =
            profile.raw_bigrams().get_key_value(&key).unwrap();

        assert_eq!(stored_key[0].as_ptr(), source.as_bytes().as_ptr(),);
    }

    #[test]
    fn equivalent_sources_in_distinct_buffers_compare_equal() {
        let first_source = String::from("return alpha");

        let second_source = String::from("return alpha");

        assert_ne!(first_source.as_ptr(), second_source.as_ptr(),);

        let first = build_profile(&first_source).unwrap();

        let second = build_profile(&second_source).unwrap();

        assert_eq!(first, second);
    }

    #[test]
    fn profile_can_be_reused_for_multiple_observations() {
        let profile = build_profile("return x * x").unwrap();

        for _ in 0..32 {
            assert_eq!(profile.token_count(), 4);

            assert_eq!(
                profile.normalized_tokens().get(&b"IDENT"[..]),
                Some(&2),
            );
        }
    }

    // -------------------------------------------------------------------------
    // Profile equality and determinism
    // -------------------------------------------------------------------------

    #[test]
    fn identical_sources_produce_equal_profiles() {
        let source = "return x * x";

        assert_eq!(
            build_profile(source).unwrap(),
            build_profile(source).unwrap(),
        );
    }

    #[test]
    fn different_raw_identifiers_change_profile_equality() {
        let first = build_profile("return x").unwrap();

        let second = build_profile("return y").unwrap();

        assert_ne!(first, second);
    }

    #[test]
    fn different_source_lengths_change_profile_equality() {
        let first = build_profile("x").unwrap();

        let second = build_profile("x ").unwrap();

        assert_ne!(first, second);
    }

    #[test]
    fn repeated_profile_construction_is_deterministic() {
        let source = "def f(x):\n    return x + 42";

        let expected = build_profile(source).unwrap();

        for _ in 0..32 {
            let actual = build_profile(source).unwrap();

            assert_eq!(actual, expected);

            assert!(
                actual
                    .normalized_tokens()
                    .iter()
                    .eq(expected.normalized_tokens().iter())
            );

            assert!(
                actual
                    .raw_bigrams()
                    .iter()
                    .eq(expected.raw_bigrams().iter())
            );
        }
    }

    // -------------------------------------------------------------------------
    // Diagnostic privacy
    // -------------------------------------------------------------------------

    #[test]
    fn debug_representation_contains_profile_type() {
        let profile = build_profile("x").unwrap();

        let diagnostic = format!("{profile:?}");

        assert!(diagnostic.contains("LexicalProfile"));
    }

    #[test]
    fn debug_representation_contains_scalar_metadata() {
        let profile = build_profile("x").unwrap();

        let diagnostic = format!("{profile:?}");

        assert!(diagnostic.contains("source_byte_count"));

        assert!(diagnostic.contains("token_count"));

        assert!(diagnostic.contains("line_count"));
    }

    #[test]
    fn debug_representation_contains_histogram_sizes() {
        let profile = build_profile("return x").unwrap();

        let diagnostic = format!("{profile:?}");

        assert!(diagnostic.contains("histogram_sizes"));

        assert!(diagnostic.contains("normalized_tokens"));
    }

    #[test]
    fn debug_representation_excludes_identifier_spellings() {
        let source = "return private_identifier_example";

        let profile = build_profile(source).unwrap();

        let diagnostic = format!("{profile:?}");

        assert!(!diagnostic.contains("private_identifier_example"));
    }

    #[test]
    fn alternate_debug_excludes_identifier_spellings() {
        let source = "return private_identifier_example";

        let profile = build_profile(source).unwrap();

        let diagnostic = format!("{profile:#?}");

        assert!(!diagnostic.contains("private_identifier_example"));
    }

    #[test]
    fn debug_does_not_print_raw_histogram_key_contents() {
        let profile = build_profile("x + y").unwrap();

        let diagnostic = format!("{profile:?}");

        let raw_keys = format!("{:?}", profile.raw_bigrams(),);

        assert!(!diagnostic.contains(&raw_keys));
    }

    // -------------------------------------------------------------------------
    // Independent histogram construction parity
    // -------------------------------------------------------------------------

    #[test]
    fn profile_distributions_match_direct_construction() {
        let sources = [
            "",
            "x",
            "return x",
            "return x * x",
            "a\nb\nc",
            "x = '''a\nb'''",
            "café + π",
            "def f(x):\n    return x",
            "# ignored",
        ];

        for source in sources {
            let representation = tokenize(source).unwrap();

            let profile =
                build_profile_from_representation(&representation).unwrap();

            let tokens = representation.tokens();

            assert_eq!(
                profile.normalized_tokens(),
                &token_histogram(tokens, TokenView::Normalized,).unwrap(),
            );

            assert_eq!(
                profile.normalized_bigrams(),
                &bigram_histogram(tokens, TokenView::Normalized,).unwrap(),
            );

            assert_eq!(
                profile.normalized_trigrams(),
                &trigram_histogram(tokens, TokenView::Normalized,).unwrap(),
            );

            assert_eq!(
                profile.raw_bigrams(),
                &bigram_histogram(tokens, TokenView::Raw,).unwrap(),
            );

            assert_eq!(
                profile.normalized_lines(),
                &line_histogram(&representation,).unwrap(),
            );

            assert_eq!(
                profile.indentation(),
                &indentation_histogram(&representation,).unwrap(),
            );
        }
    }

    #[test]
    fn exhaustive_small_sources_preserve_profile_invariants() {
        let vocabulary = ["x", "y", "+", "42"];

        for length in 0..=5_u32 {
            let combinations = vocabulary.len().pow(length);

            for encoded in 0..combinations {
                let mut remaining = encoded;

                let mut source = String::new();

                for position in 0..length {
                    if position > 0 {
                        source.push(' ');
                    }

                    let index = remaining % vocabulary.len();

                    source.push_str(vocabulary[index]);

                    remaining /= vocabulary.len();
                }

                let profile = build_profile(&source).unwrap();

                assert_eq!(profile.token_count(), u64::from(length),);

                assert_eq!(profile.source_byte_count(), source.len() as u64,);

                assert_cardinality_invariants(&profile);

                assert_positive_frequency_invariants(&profile);
            }
        }
    }

    // -------------------------------------------------------------------------
    // Maximum supported source sizes
    // -------------------------------------------------------------------------

    #[test]
    fn maximum_source_length_is_accepted() {
        let source = "x".repeat(MAX_SOURCE_BYTES);

        let profile = build_profile(&source).unwrap();

        assert_eq!(profile.source_byte_count(), MAX_SOURCE_BYTES as u64,);

        assert_eq!(profile.token_count(), 1);

        assert_cardinality_invariants(&profile);
    }

    #[test]
    fn maximum_token_count_preserves_all_distributions() {
        let source = ";".repeat(MAX_SOURCE_BYTES);

        let profile = build_profile(&source).unwrap();

        assert_eq!(profile.token_count(), MAX_SOURCE_BYTES as u64,);

        assert_eq!(profile.line_count(), 1);

        assert_cardinality_invariants(&profile);

        assert_positive_frequency_invariants(&profile);
    }

    #[test]
    fn maximum_line_count_preserves_all_distributions() {
        let count = MAX_SOURCE_BYTES / 2;

        let source = "x\n".repeat(count);

        let profile = build_profile(&source).unwrap();

        assert_eq!(profile.token_count(), count as u64,);

        assert_eq!(profile.line_count(), count as u64,);

        assert_cardinality_invariants(&profile);
    }

    #[test]
    fn maximum_whitespace_source_remains_lexically_empty() {
        let source = " ".repeat(MAX_SOURCE_BYTES);

        let profile = build_profile(&source).unwrap();

        assert!(profile.is_empty());

        assert_eq!(profile.source_byte_count(), MAX_SOURCE_BYTES as u64,);

        assert!(profile.histogram_sizes().is_empty());
    }

    // -------------------------------------------------------------------------
    // Type properties and concurrency
    // -------------------------------------------------------------------------

    #[test]
    fn lexical_measurements_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<LexicalMeasurements>();
    }

    #[test]
    fn histogram_sizes_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<LexicalHistogramSizes>();
    }

    #[test]
    fn lexical_profile_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<LexicalProfile<'static>>();
    }

    #[test]
    fn immutable_profile_supports_scoped_thread_sharing() {
        let profile = build_profile("return x * x").unwrap();

        std::thread::scope(|scope| {
            let token_worker = scope.spawn(|| profile.token_count());

            let line_worker = scope.spawn(|| profile.line_count());

            assert_eq!(token_worker.join().unwrap(), 4,);

            assert_eq!(line_worker.join().unwrap(), 1,);
        });
    }
}
