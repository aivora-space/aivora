#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

// ================================================================
// AIVORA AI
// Sovereign Engine / Research Division
//
// Canonical Model Representation
// ================================================================

// ================================================================
// Public Representation Modules
// ================================================================

pub mod error;
pub mod representation;
pub mod schema;

#[cfg(feature = "hybrid")]
pub mod hybrid;

#[cfg(feature = "lexical")]
pub mod lexical;

#[cfg(feature = "sequence")]
pub mod mask;

#[cfg(feature = "sequence")]
pub mod sequence;

#[cfg(feature = "structural")]
pub mod structural;

#[cfg(feature = "sequence")]
pub mod vocabulary;

// ================================================================
// Public API / Representation Error Contract
// ================================================================

pub use error::{
    ALLOCATION_FAILED_CODE, ARTIFACT_IO_CODE, ArtifactKind,
    DISABLED_ROUTE_CODE, DUPLICATE_VOCABULARY_ID_CODE,
    DUPLICATE_VOCABULARY_TOKEN_CODE, EMPTY_VOCABULARY_TOKEN_CODE,
    ErrorCategory, FEATURE_NOT_IN_REPRESENTATION_CODE, INTEGRITY_MISMATCH_CODE,
    INVALID_ARTIFACT_CODE, INVALID_EXPERIMENT_CODE, INVALID_FEATURE_COUNT_CODE,
    INVALID_FEATURE_VALUE_CODE, INVALID_MASK_LENGTH_CODE,
    INVALID_MASK_VALUE_CODE, INVALID_SEQUENCE_LENGTH_CODE,
    INVALID_SEQUENCE_METADATA_CODE, INVALID_TOKEN_ID_CODE,
    INVALID_VOCABULARY_ID_CODE, INVALID_VOCABULARY_ORDER_CODE,
    INVALID_WINDOW_INDEX_CODE, LEXER_ERROR_CODE, LEXICAL_ERROR_CODE,
    MISSING_PADDING_CODE, MISSING_VOCABULARY_CODE,
    REPRESENTATION_MISMATCH_CODE, RepresentationError, RepresentationResult,
    SPECIFICATION_MISMATCH_CODE, STRUCTURAL_ERROR_CODE, SequenceField,
    SpecificationKind, UNASSIGNED_VOCABULARY_ID_CODE, UNEXPECTED_PADDING_CODE,
    VOCABULARY_CAPACITY_CODE, validate_experiment_id,
    validate_experiment_route, validate_feature_count,
    validate_feature_membership, validate_feature_value,
    validate_feature_values, validate_integrity, validate_learned_token_id,
    validate_mask_length, validate_mask_value, validate_representation_kind,
    validate_retained_count, validate_route, validate_sequence_length,
    validate_sequence_metadata_value, validate_specification,
    validate_token_id, validate_truncation_status,
    validate_vocabulary_capacity, validate_vocabulary_token,
    validate_window_count, validate_window_index,
};

// ================================================================
// Public API / Canonical Model Representation Schema
// ================================================================

pub use schema::{
    CanonicalFeature, ExperimentId, FeatureOperation, FeatureOrientation,
    HybridVector, LexicalVector, ModelFamily, RepresentationKind,
    StructuralVector, TokenId, TokenSequence,
};

// ================================================================
// Public API / Schema Constants
// ================================================================

pub use schema::{
    BOOSTING_PARITY_TOLERANCE, CANONICAL_FEATURE_COUNT, CNN_CONV_BIAS_COUNT,
    CNN_CONV_PARAMETER_COUNT, CNN_CONV_WEIGHT_COUNT, CNN_EMBEDDING_DIM,
    CNN_EMBEDDING_PARAMETER_COUNT, CNN_FILTER_COUNT, CNN_FIRST_SEAM_WINDOW,
    CNN_HEAD_BIAS_COUNT, CNN_HEAD_INPUT_DIM, CNN_HEAD_PARAMETER_COUNT,
    CNN_HEAD_WEIGHT_COUNT, CNN_KERNEL_WIDTH, CNN_LAST_SEAM_WINDOW,
    CNN_OUTPUT_DIM, CNN_PARAMETER_COUNT, CNN_PARAMETER_PAYLOAD_BYTES,
    CNN_PARITY_TOLERANCE, CNN_POOLED_DIM, CNN_SEAM_WINDOW_COUNT, CNN_STRIDE,
    CNN_TRUNCATED_VALID_WINDOWS, CNN_WINDOW_COUNT, COSINE_FEATURE_COUNT,
    DIFFERENCE_FEATURE_COUNT, DISTANCE_FEATURE_COUNT, EXPERIMENT_COUNT,
    FEATURE_IDS, FEATURE_MAX_VALUE, FEATURE_MIN_VALUE, FEATURE_NAMES,
    FEATURE_PARITY_TOLERANCE, FEATURE_VALUE_BYTES, FEATURES,
    FIRST_LEARNED_TOKEN_ID, HANDCRAFTED_EXPERIMENT_COUNT, HYBRID_FEATURE_COUNT,
    HYBRID_PAYLOAD_BYTES, JACCARD_FEATURE_COUNT, LEARNED_EXPERIMENT_COUNT,
    LEXICAL_FEATURE_COUNT, LEXICAL_FEATURE_OFFSET, LEXICAL_FEATURES,
    LEXICAL_PAYLOAD_BYTES, LOGISTIC_PARITY_TOLERANCE, MAX_LEARNED_TOKENS,
    MAX_SEGMENT_COUNT, MAX_TOKEN_ID, MLP_HIDDEN_ONE_DIM, MLP_HIDDEN_TWO_DIM,
    MLP_OUTPUT_DIM, MLP_PARITY_TOLERANCE, MODEL_FAMILY_COUNT,
    NEURAL_PARAMETER_BYTES, PAD_TOKEN_ID, PAIR_TOKEN_PAYLOAD_BYTES,
    REPRESENTATION_COUNT, REPRESENTATION_SCHEMA_ID,
    REPRESENTATION_SCHEMA_VERSION, SEQUENCE_LENGTH,
    SEQUENCE_TOKEN_PAYLOAD_BYTES, SIMILARITY_FEATURE_COUNT,
    SPECIAL_TOKEN_COUNT, STRUCTURAL_FEATURE_COUNT, STRUCTURAL_FEATURE_OFFSET,
    STRUCTURAL_FEATURES, STRUCTURAL_PAYLOAD_BYTES, TOKEN_ID_BYTES,
    TRUNCATED_SEGMENT_COUNT, TRUNCATION_PREFIX_LENGTH, TRUNCATION_SEAM_INDEX,
    TRUNCATION_SUFFIX_LENGTH, UNK_TOKEN_ID, UNTRUNCATED_SEGMENT_COUNT,
    VOCABULARY_SIZE,
};

// ================================================================
// Public API / Schema Operations
// ================================================================

pub use schema::{
    crosses_truncation_seam, discarded_token_count, enabled_experiments,
    enabled_representations, feature_ids_for, feature_names_for, features_for,
    fixed_parameter_count, fixed_parameter_payload_bytes, is_learned_token_id,
    is_padding_id, is_real_token_id, is_special_token_id, is_unknown_id,
    is_valid_token_id, logistic_parameter_count, mlp_parameter_count,
    padding_token_count, requires_truncation, retained_segment_count,
    retained_token_count, valid_window_count,
};

// ================================================================
// Public API / Canonical Lexical Model Input
// ================================================================

#[cfg(feature = "lexical")]
pub use lexical::{
    LexicalInput, represent_lexical, represent_lexical_bytes,
    represent_lexical_from_profiles,
};

// ================================================================
// Public API / Canonical Structural Model Input
// ================================================================

#[cfg(feature = "structural")]
pub use structural::{
    StructuralInput, represent_structural, represent_structural_bytes,
    represent_structural_from_features,
};

// ================================================================
// Public API / Canonical Hybrid Model Input
// ================================================================

#[cfg(feature = "hybrid")]
pub use hybrid::{
    HybridInput, represent_hybrid, represent_hybrid_bytes,
    represent_hybrid_from_components,
};

// ================================================================
// Public API / Canonical Neural Vocabulary Types
// ================================================================

#[cfg(feature = "sequence")]
pub use vocabulary::{
    TokenFrequency, Vocabulary, VocabularyDigest, VocabularyEntry,
    VocabularyError, VocabularyResult, VocabularySlot,
};

// ================================================================
// Public API / Neural Vocabulary Constants
// ================================================================

#[cfg(feature = "sequence")]
pub use vocabulary::{
    MAX_VOCABULARY_ARTIFACT_BYTES, MAX_VOCABULARY_TOKEN_BYTES,
    VOCABULARY_DIGEST_BYTES, VOCABULARY_DIGEST_HEX_LENGTH,
    VOCABULARY_HASH_DOMAIN, VOCABULARY_LEXICAL_SPEC, VOCABULARY_SCHEMA_VERSION,
};

// ================================================================
// Public API / Vocabulary Serialization Utilities
// ================================================================

#[cfg(feature = "sequence")]
pub use vocabulary::{decode_digest, decode_hex, encode_hex};

// ================================================================
// Public API / Canonical Sequence Layout and Mask Types
// ================================================================

#[cfg(feature = "sequence")]
pub use mask::{
    BinaryTokenMask, BinaryWindowMask, SegmentId, SegmentMask, SequenceLayout,
    SequenceSegment, TokenMask, WindowMask, WindowStatus,
};

// ================================================================
// Public API / Canonical Mask Constants
// ================================================================

#[cfg(feature = "sequence")]
pub use mask::{
    FIRST_SEGMENT_ID, MASK_INVALID, MASK_VALID, PADDING_SEGMENT_ID,
    SECOND_SEGMENT_ID, SEGMENT_MASK_PAYLOAD_BYTES, SEQUENCE_LAYOUT_BYTES,
    TOKEN_MASK_LENGTH, TOKEN_MASK_PAYLOAD_BYTES, WINDOW_MASK_LENGTH,
    WINDOW_MASK_PAYLOAD_BYTES,
};

// ================================================================
// Public API / Canonical Mask Construction
// ================================================================

#[cfg(feature = "sequence")]
pub use mask::{
    build_binary_token_mask, build_binary_window_mask, build_segment_mask,
    build_sequence_layout, build_token_mask, build_window_mask,
};

// ================================================================
// Public API / Canonical Neural Sequence Types
// ================================================================

#[cfg(feature = "sequence")]
pub use sequence::{
    ConvolutionTokenWindow, EncodedPair, EncodedSequence, PairSide,
};

// ================================================================
// Public API / Neural Sequence Constants
// ================================================================

#[cfg(feature = "sequence")]
pub use sequence::{
    CONVOLUTION_TOKEN_WINDOW_BYTES, ENCODED_PAIR_NATIVE_BYTES,
    ENCODED_PAIR_SEQUENCE_COUNT, ENCODED_SEQUENCE_NATIVE_BYTES,
};

// ================================================================
// Public API / Canonical Neural Sequence Encoding
// ================================================================

#[cfg(feature = "sequence")]
pub use sequence::{
    encode_normalized_tokens, encode_sequence, encode_sequence_bytes,
    encode_sequence_from_representation, represent_sequence_pair,
    represent_sequence_pair_bytes,
    represent_sequence_pair_from_representations,
};

// ================================================================
// Public API / Unified Model Representation
// ================================================================

pub use representation::{ModelInput, RepresentationContext};

// ================================================================
// Public API / Native Representation Metadata
// ================================================================

pub use representation::{
    MODEL_INPUT_NATIVE_ALIGNMENT, MODEL_INPUT_NATIVE_BYTES,
};

// ================================================================
// Public API / Unified Representation Dispatch
// ================================================================

pub use representation::{
    represent_experiment, represent_experiment_bytes,
    represent_experiment_features, represent_experiment_id,
    represent_experiment_id_bytes, represent_experiment_id_features,
    represent_features, represent_pair, represent_pair_bytes,
};
