//! Cosine similarity for sparse frequency representations.
//!
//! Aivora AI - Sovereign Engine / Research Division
//!
//! This module provides a dependency-free implementation of cosine
//! similarity for nonnegative frequency distributions.
//!
//! The implementation supports lexical and structural representations
//! of source code without requiring a predefined feature vocabulary.
//! Frequency distributions are traversed in sorted order to provide
//! consistent floating-point accumulation and avoid constructing
//! intermediate dense vectors.
//!
//! # Research Context
//!
//! Cosine similarity is a shared mathematical primitive in the
//! experimental study of resource-constrained code clone detection.
//!
//! Applications include:
//!
//! - Normalized token frequencies.
//! - Raw and normalized n-gram frequencies.
//! - Tokenized source-code lines.
//! - Indentation-level distributions.
//! - Abstract syntax tree node and edge frequencies.
//! - Structural paths and operator distributions.
//!
//! # Implementation Guarantees
//!
//! - No third-party dependencies.
//! - No additional heap allocations during comparison.
//! - No unsafe code.
//! - Deterministic traversal of ordered frequency maps.
//! - Double-precision floating-point arithmetic.

use std::cmp::Ordering;
use std::collections::BTreeMap;

/// Computes cosine similarity between two sparse frequency maps.
///
/// Cosine similarity measures the directional correspondence between
/// two nonnegative frequency vectors, independently of their absolute
/// magnitudes.
///
/// # Mathematical Definition
///
/// ```text
///                    sum(a_i * b_i)
/// cos(A, B) = -------------------------------
///             sqrt(sum(a_i^2) * sum(b_i^2))
/// ```
///
/// The vectors are implicitly indexed by the union of all keys.
/// Missing keys are interpreted as having a frequency of zero.
///
/// # Type Parameters
///
/// - `K`: An ordered key identifying a feature or observation.
///
/// Keys may represent tokens, n-grams, structural signatures, numeric
/// identifiers, or any other type implementing `Ord`.
///
/// # Arguments
///
/// - `a`: The first sparse frequency distribution.
/// - `b`: The second sparse frequency distribution.
///
/// Both distributions are borrowed. Neither input is modified.
///
/// # Returns
///
/// A finite `f64` value within the inclusive interval `[0.0, 1.0]`.
///
/// - `0.0`: No directional overlap, or at least one zero-norm vector.
/// - `1.0`: Identical directions in feature space, up to rounding.
/// - Intermediate values: Partial directional correspondence.
///
/// Results are clamped to the valid interval to compensate for
/// floating-point rounding near its boundaries.
///
/// # Numerical Conventions
///
/// Following the Aivora V2 experimental protocol:
///
/// - If either vector has zero magnitude, the result is `0.0`.
/// - Two empty distributions therefore produce `0.0`.
/// - Missing keys contribute zero to the scalar product.
/// - Frequencies are converted to `f64` before multiplication,
///   preventing integer overflow during squared-norm accumulation.
///
/// Floating-point arithmetic is approximate. Numerical results are
/// not guaranteed to be bitwise identical across all architectures
/// or compiler configurations.
///
/// # Algorithm
///
/// Both ordered maps are traversed simultaneously using a merge
/// strategy. The traversal accumulates the scalar product and the
/// squared Euclidean norms.
///
/// Matching keys contribute to the scalar product and both norms.
/// Unmatched keys contribute only to their respective squared norm.
///
/// # Complexity
///
/// Let `n` and `m` denote the number of entries in the input maps.
///
/// - Time: `O(n + m)` key comparisons.
/// - Auxiliary space: `O(1)`.
/// - Additional heap allocations: none.
///
/// The cost of comparing individual keys depends on their type.
/// Construction of the input frequency maps is not included in
/// these complexity bounds.
///
/// # Panics
///
/// This function contains no explicit panic paths. Custom key types
/// are expected to provide a valid, non-panicking `Ord` implementation.
///
/// # Examples
///
/// ## Identical directional distributions
///
/// ```
/// use std::collections::BTreeMap;
/// use aivora_math::cosine_similarity;
///
/// let a = BTreeMap::from([("IDENT", 2_u64), ("return", 1)]);
/// let b = BTreeMap::from([("IDENT", 4_u64), ("return", 2)]);
///
/// let similarity = cosine_similarity(&a, &b);
///
/// assert!((similarity - 1.0).abs() <= 1e-12);
/// ```
///
/// ## Orthogonal distributions
///
/// ```
/// use std::collections::BTreeMap;
/// use aivora_math::cosine_similarity;
///
/// let a = BTreeMap::from([("return", 3_u64)]);
/// let b = BTreeMap::from([("while", 5_u64)]);
///
/// assert_eq!(cosine_similarity(&a, &b), 0.0);
/// ```
///
/// ## Structural feature identifiers
///
/// ```
/// use std::collections::BTreeMap;
/// use aivora_math::cosine_similarity;
///
/// let a = BTreeMap::from([(1_u16, 3_u64), (2, 4)]);
/// let b = BTreeMap::from([(1_u16, 4_u64), (2, 3)]);
///
/// let similarity = cosine_similarity(&a, &b);
///
/// assert!((similarity - 0.96).abs() <= 1e-12);
/// ```
#[must_use]
pub fn cosine_similarity<K: Ord>(
    a: &BTreeMap<K, u64>,
    b: &BTreeMap<K, u64>,
) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }

    let mut iter_a = a.iter();
    let mut iter_b = b.iter();

    let mut current_a = iter_a.next();
    let mut current_b = iter_b.next();

    let mut dot_product = 0.0_f64;
    let mut norm_a_squared = 0.0_f64;
    let mut norm_b_squared = 0.0_f64;

    // Traverse both ordered distributions without constructing
    // an intermediate union of feature keys.
    while let (Some((key_a, count_a)), Some((key_b, count_b))) =
        (current_a, current_b)
    {
        match key_a.cmp(key_b) {
            Ordering::Less => {
                let value = *count_a as f64;

                norm_a_squared += value * value;
                current_a = iter_a.next();
            }

            Ordering::Greater => {
                let value = *count_b as f64;

                norm_b_squared += value * value;
                current_b = iter_b.next();
            }

            Ordering::Equal => {
                let value_a = *count_a as f64;
                let value_b = *count_b as f64;

                dot_product += value_a * value_b;

                norm_a_squared += value_a * value_a;
                norm_b_squared += value_b * value_b;

                current_a = iter_a.next();
                current_b = iter_b.next();
            }
        }
    }

    // Accumulate any remaining entries in the first distribution.
    if let Some((_, count)) = current_a {
        let value = *count as f64;

        norm_a_squared += value * value;

        for (_, count) in iter_a {
            let value = *count as f64;

            norm_a_squared += value * value;
        }
    }

    // Accumulate any remaining entries in the second distribution.
    if let Some((_, count)) = current_b {
        let value = *count as f64;

        norm_b_squared += value * value;

        for (_, count) in iter_b {
            let value = *count as f64;

            norm_b_squared += value * value;
        }
    }

    // Zero-magnitude vectors have no defined directional similarity.
    // The experimental protocol explicitly assigns a result of zero.
    if norm_a_squared == 0.0 || norm_b_squared == 0.0 {
        return 0.0;
    }

    let denominator = norm_a_squared.sqrt() * norm_b_squared.sqrt();

    // Restrict the result to the mathematical domain, compensating
    // for floating-point rounding at the boundaries.
    (dot_product / denominator).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Absolute numerical tolerance defined by the V2 protocol.
    const EPSILON: f64 = 1e-12;

    /// Validates numerical accuracy and the supported output domain.
    fn assert_similarity(actual: f64, expected: f64) {
        assert!(
            actual.is_finite(),
            "Expected finite similarity, received {actual}"
        );

        assert!(
            (0.0..=1.0).contains(&actual),
            "Similarity outside valid range: {actual}"
        );

        assert!(
            (actual - expected).abs() <= EPSILON,
            "Expected {expected}, received {actual}"
        );
    }

    #[test]
    fn identical_distributions() {
        let a =
            BTreeMap::from([("IDENT", 3_u64), ("return", 1), ("NUMBER", 2)]);

        assert_similarity(cosine_similarity(&a, &a), 1.0);
    }

    #[test]
    fn proportional_distributions() {
        let a = BTreeMap::from([("a", 2_u64), ("b", 3)]);
        let b = BTreeMap::from([("a", 4_u64), ("b", 6)]);

        assert_similarity(cosine_similarity(&a, &b), 1.0);
    }

    #[test]
    fn disjoint_distributions() {
        let a = BTreeMap::from([("a", 2_u64)]);
        let b = BTreeMap::from([("b", 3_u64)]);

        assert_similarity(cosine_similarity(&a, &b), 0.0);
    }

    #[test]
    fn partially_overlapping_distributions() {
        let a = BTreeMap::from([("a", 1_u64), ("b", 1)]);
        let b = BTreeMap::from([("b", 1_u64), ("c", 1)]);

        assert_similarity(cosine_similarity(&a, &b), 0.5);
    }

    #[test]
    fn known_analytical_result() {
        let a = BTreeMap::from([("a", 3_u64), ("b", 4)]);
        let b = BTreeMap::from([("a", 4_u64), ("b", 3)]);

        assert_similarity(cosine_similarity(&a, &b), 0.96);
    }

    #[test]
    fn both_distributions_empty() {
        let a: BTreeMap<&str, u64> = BTreeMap::new();
        let b: BTreeMap<&str, u64> = BTreeMap::new();

        assert_similarity(cosine_similarity(&a, &b), 0.0);
    }

    #[test]
    fn one_distribution_empty() {
        let a: BTreeMap<&str, u64> = BTreeMap::new();
        let b = BTreeMap::from([("IDENT", 5_u64)]);

        assert_similarity(cosine_similarity(&a, &b), 0.0);
        assert_similarity(cosine_similarity(&b, &a), 0.0);
    }

    #[test]
    fn zero_magnitude_distributions() {
        let a = BTreeMap::from([("a", 0_u64), ("b", 0)]);
        let b = BTreeMap::from([("a", 3_u64), ("b", 5)]);

        assert_similarity(cosine_similarity(&a, &a), 0.0);
        assert_similarity(cosine_similarity(&a, &b), 0.0);
        assert_similarity(cosine_similarity(&b, &a), 0.0);
    }

    #[test]
    fn explicit_zero_entries() {
        let a = BTreeMap::from([("a", 3_u64), ("b", 0)]);
        let b = BTreeMap::from([("a", 3_u64)]);

        assert_similarity(cosine_similarity(&a, &b), 1.0);
    }

    #[test]
    fn symmetry() {
        let a = BTreeMap::from([("a", 2_u64), ("b", 4), ("c", 8)]);

        let b = BTreeMap::from([("b", 3_u64), ("c", 5), ("d", 7)]);

        let forward = cosine_similarity(&a, &b);
        let reverse = cosine_similarity(&b, &a);

        assert_similarity(forward, reverse);
    }

    #[test]
    fn remaining_entries_in_first_distribution() {
        let a = BTreeMap::from([("a", 1_u64), ("b", 1), ("c", 1)]);

        let b = BTreeMap::from([("a", 1_u64)]);

        let expected = 1.0 / 3.0_f64.sqrt();

        assert_similarity(cosine_similarity(&a, &b), expected);
    }

    #[test]
    fn remaining_entries_in_second_distribution() {
        let a = BTreeMap::from([("a", 1_u64)]);

        let b = BTreeMap::from([("a", 1_u64), ("b", 1), ("c", 1)]);

        let expected = 1.0 / 3.0_f64.sqrt();

        assert_similarity(cosine_similarity(&a, &b), expected);
    }

    #[test]
    fn large_frequency_counts() {
        let a = BTreeMap::from([("a", u64::MAX), ("b", u64::MAX)]);

        let b = BTreeMap::from([("a", u64::MAX), ("b", u64::MAX)]);

        assert_similarity(cosine_similarity(&a, &b), 1.0);
    }

    #[test]
    fn numeric_feature_identifiers() {
        let a = BTreeMap::from([(1_u16, 3_u64), (2, 4)]);
        let b = BTreeMap::from([(1_u16, 4_u64), (2, 3)]);

        assert_similarity(cosine_similarity(&a, &b), 0.96);
    }

    #[test]
    fn tuple_feature_identifiers() {
        let a =
            BTreeMap::from([(("return", "IDENT"), 1_u64), (("IDENT", "*"), 1)]);

        let b =
            BTreeMap::from([(("return", "IDENT"), 1_u64), (("IDENT", "+"), 1)]);

        assert_similarity(cosine_similarity(&a, &b), 0.5);
    }
}
