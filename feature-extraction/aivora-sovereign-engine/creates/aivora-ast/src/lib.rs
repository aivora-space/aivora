#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

#[doc = "Canonical structural feature identities and metadata."]
pub mod schema;

pub use schema::{
    AST_SPEC_ID, AstFeature, COSINE_FEATURE_COUNT, DIFFERENCE_FEATURE_COUNT,
    DISTANCE_FEATURE_COUNT, FEATURE_COUNT, FEATURE_IDS, FEATURE_MAX_VALUE,
    FEATURE_MIN_VALUE, FEATURE_NAMES, FEATURE_PARITY_TOLERANCE,
    FEATURE_PAYLOAD_BYTES, FEATURE_VALUE_BYTES, FEATURES, FeatureOperation,
    FeatureOrientation, GLOBAL_FEATURE_OFFSET, JACCARD_FEATURE_COUNT,
    SIMILARITY_FEATURE_COUNT,
};

#[doc = "Typed structural representation errors."]
pub mod error;

#[doc = "Validated Python syntax parsing."]
pub mod parser;

pub use error::{AstError, AstResult};

pub use parser::{
    MAX_CANONICAL_DEPTH, MAX_CANONICAL_NODES, PARSER_VERSION, parse_python,
    parse_python_bytes,
};

pub use aivora_lexer::MAX_SOURCE_BYTES;

#[doc = "Arena-backed canonical structural tree representation."]
pub mod node;

pub use node::{CanonicalEdge, CanonicalNode, CanonicalTree, NodeId};

#[doc = "Iterative projection of RustPython AST structures."]
pub mod traversal;

pub use traversal::project_suite;

pub use parser::{parse_module, parse_module_bytes};

#[doc = "Deterministic SHA-256 structural subtree fingerprints."]
pub mod fingerprint;

pub use fingerprint::{
    FINGERPRINT_BYTES, FINGERPRINT_DOMAIN, Fingerprint, compute_fingerprints,
    root_fingerprint,
};

#[doc = "Canonical structural distributions and signatures."]
pub mod histogram;

#[doc = "Complete structural statistical profiles."]
pub mod profile;

pub use histogram::{
    BranchHistogram, DepthHistogram, EdgeHistogram, EdgeSignature, Histogram,
    LocalSignature, LoopHistogram, NodeHistogram, OperatorHistogram,
    PathHistogram, PathSignature, increment, is_branch, is_loop, is_operator,
    total_frequency,
};

pub use profile::{
    StructuralProfile, build_profile, build_profile_from_bytes,
    build_profile_from_source,
};

#[doc = "Validated numerical structural features and comparison operations."]
pub mod features;

pub use features::{AstFeatures, compute_features};

#[doc = "Public structural feature extraction entry points."]
pub mod extractor;

pub use extractor::{
    extract_features, extract_features_bytes, extract_features_from_profiles,
    extract_features_from_trees,
};
