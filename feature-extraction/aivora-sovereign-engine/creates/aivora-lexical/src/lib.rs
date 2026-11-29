#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

// ================================================================
// AIVORA AI
// Sovereign Engine / Research Division
//
// Canonical Lexical Feature Extraction
// ================================================================

pub mod error;
pub mod extractor;
pub mod features;
pub mod histogram;
pub mod ngram;
pub mod profile;
pub mod schema;

// ================================================================
// Public API / Error Contract
// ================================================================

pub use error::{
    ALLOCATION_FAILED_CODE, HISTOGRAM_COUNT_OVERFLOW_CODE,
    INVALID_FEATURE_COUNT_CODE, INVALID_FEATURE_VALUE_CODE,
    INVALID_NGRAM_WIDTH_CODE, LEXER_ERROR_CODE, LexicalError, LexicalResult,
    validate_feature_count, validate_feature_value, validate_feature_values,
    validate_ngram_width,
};

// ================================================================
// Public API / End-to-End Feature Extraction
// ================================================================

pub use extractor::{
    extract_features, extract_features_bytes, extract_features_from_profiles,
    extract_features_from_representations,
};

// ================================================================
// Public API / Numerical Feature Representation
// ================================================================

pub use features::{LexicalFeatures, compute_features};

// ================================================================
// Public API / Frequency Distributions
// ================================================================

pub use histogram::{
    BigramHistogram, Frequency, Histogram, IndentationHistogram, LineHistogram,
    LineKey, TokenHistogram, TrigramHistogram, bigram_histogram,
    build_histogram, has_positive_frequencies, indentation_histogram,
    line_histogram, line_key, positive_key_count, record_observation,
    token_histogram, total_frequency, trigram_histogram, try_build_histogram,
};

// ================================================================
// Public API / N-gram Representations
// ================================================================

pub use ngram::{
    BIGRAM_WIDTH, Bigram, Ngram, NgramIter, TRIGRAM_WIDTH, TokenKey, Trigram,
    UNIGRAM_WIDTH, Unigram, bigrams, fixed_ngram_count, ngram_count, ngrams,
    representation_ngrams, trigrams, unigrams,
};

// ================================================================
// Public API / Canonical Lexical Profiles
// ================================================================

pub use profile::{
    LexicalHistogramSizes, LexicalMeasurements, LexicalProfile, build_profile,
    build_profile_bytes, build_profile_from_representation,
};

// ================================================================
// Public API / Canonical Feature Schema
// ================================================================

pub use schema::{
    COSINE_FEATURE_COUNT, DIFFERENCE_FEATURE_COUNT, DISTANCE_FEATURE_COUNT,
    FEATURE_COUNT, FEATURE_IDS, FEATURE_MAX_VALUE, FEATURE_MIN_VALUE,
    FEATURE_NAMES, FEATURE_PARITY_TOLERANCE, FEATURE_PAYLOAD_BYTES,
    FEATURE_VALUE_BYTES, FEATURES, FeatureOperation, FeatureOrientation,
    JACCARD_FEATURE_COUNT, LexicalFeature, SIMILARITY_FEATURE_COUNT,
};
