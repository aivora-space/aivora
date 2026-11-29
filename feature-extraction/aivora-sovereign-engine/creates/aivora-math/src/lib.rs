#![doc = include_str!("../README.md")]
#![forbid(unsafe_code)]
#![deny(missing_docs)]

// ================================================================
// AIVORA AI
// Sovereign Engine / Research Division
//
// Mathematical Foundation
// ================================================================

// Public mathematical modules.
//
// Each module encapsulates an independent mathematical primitive,
// including its theoretical specification, numerical conventions,
// implementation details, and validation suite.

pub mod cosine;
pub mod difference;
pub mod jaccard;

// ================================================================
// Public API
// ================================================================

// Frequency-based similarity.
pub use cosine::cosine_similarity;

// Count-based numerical distance.
pub use difference::normalized_difference;

// Set-based similarity.
pub use jaccard::{jaccard_similarity, jaccard_similarity_from_counts};
