//! Jaccard similarity for sparse feature representations.
//!
//! Aivora AI - Sovereign Engine / Research Division
//!
//! This module provides dependency-free implementations of Jaccard
//! similarity for ordered sets and sparse frequency distributions.
//!
//! Unlike cosine similarity, Jaccard similarity measures the
//! correspondence between unique elements rather than their
//! relative frequencies.
//!
//! # Research Context
//!
//! Jaccard similarity is a shared mathematical primitive used in
//! lexical and structural source-code representations.
//!
//! The Aivora V2 experimental protocol uses this metric for:
//!
//! - F04: Normalized token vocabulary similarity.
//! - F05: Normalized bigram vocabulary similarity.
//! - F13: Abstract syntax tree node similarity.
//! - F15: Structural subtree signature similarity.
//!
//! # Implementation Guarantees
//!
//! - No third-party dependencies.
//! - No additional heap allocations during comparison.
//! - No unsafe code.
//! - Deterministic traversal of ordered collections.
//! - Double-precision floating-point output.
//! - Shared implementation for sets and frequency maps.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};

/// Computes Jaccard similarity between two ordered sets.
///
/// Jaccard similarity measures the proportion of unique elements
/// shared by two collections relative to their combined vocabulary.
///
/// # Mathematical Definition
///
/// ```text
///              |A intersection B|
/// J(A, B) = ------------------------
///                |A union B|
/// ```
///
/// Each unique element contributes equally to the result.
///
/// # Type Parameters
///
/// - `K`: An ordered key representing a unique feature.
///
/// Keys may represent tokens, n-grams, AST node identifiers,
/// structural signatures, or other types implementing `Ord`.
///
/// # Arguments
///
/// - `a`: The first ordered set.
/// - `b`: The second ordered set.
///
/// Both collections are borrowed and remain unchanged.
///
/// # Returns
///
/// A finite `f64` value within the inclusive interval `[0.0, 1.0]`.
///
/// - `0.0`: No shared elements.
/// - `1.0`: Identical sets, including two empty sets.
/// - Intermediate values: Partial overlap.
///
/// # Numerical Conventions
///
/// Following the Aivora V2 experimental protocol:
///
/// - Two empty sets produce `1.0`.
/// - An empty and a nonempty set produce `0.0`.
/// - Element multiplicity does not affect the result.
/// - The intersection and union are counted using integers.
/// - Floating-point conversion occurs only during final division.
///
/// The empty-set convention represents mathematical equality.
/// It must not be interpreted as positive evidence of code cloning.
///
/// # Algorithm
///
/// Both sets are traversed simultaneously in sorted order.
///
/// Matching elements increment the intersection and union counts.
/// Unmatched elements increment only the union count.
///
/// No intermediate intersection or union collection is allocated.
///
/// # Complexity
///
/// Let `n` and `m` denote the cardinalities of the input sets.
///
/// - Time: `O(n + m)` element traversal and key comparisons.
/// - Auxiliary space: `O(1)`.
/// - Additional heap allocations: none.
///
/// The cost of individual key comparisons depends on the key type.
/// Construction of the input sets is excluded from these bounds.
///
/// # Panics
///
/// No explicit panic paths are present. Custom key types must
/// provide a valid, non-panicking `Ord` implementation.
///
/// # Examples
///
/// ## Partially overlapping vocabularies
///
/// ```
/// use std::collections::BTreeSet;
/// use aivora_math::jaccard_similarity;
///
/// let a = BTreeSet::from(["def", "return", "IDENT"]);
/// let b = BTreeSet::from(["if", "return", "IDENT"]);
///
/// let similarity = jaccard_similarity(&a, &b);
///
/// assert!((similarity - 0.5).abs() <= 1e-12);
/// ```
///
/// ## Identical structural representations
///
/// ```
/// use std::collections::BTreeSet;
/// use aivora_math::jaccard_similarity;
///
/// let a = BTreeSet::from([1_u16, 2, 3]);
/// let b = BTreeSet::from([1_u16, 2, 3]);
///
/// assert_eq!(jaccard_similarity(&a, &b), 1.0);
/// ```
///
/// ## Empty representations
///
/// ```
/// use std::collections::BTreeSet;
/// use aivora_math::jaccard_similarity;
///
/// let a: BTreeSet<u16> = BTreeSet::new();
/// let b: BTreeSet<u16> = BTreeSet::new();
///
/// assert_eq!(jaccard_similarity(&a, &b), 1.0);
/// ```
#[must_use]
pub fn jaccard_similarity<K: Ord>(a: &BTreeSet<K>, b: &BTreeSet<K>) -> f64 {
    ordered_jaccard(a.iter(), b.iter())
}

/// Computes Jaccard similarity directly from sparse frequency maps.
///
/// This function interprets each positive-frequency key as a member
/// of the corresponding implicit set.
///
/// It allows lexical and structural feature extractors to reuse
/// existing frequency maps without constructing additional sets.
///
/// # Arguments
///
/// - `a`: The first sparse frequency distribution.
/// - `b`: The second sparse frequency distribution.
///
/// # Numerical Conventions
///
/// - Positive frequencies indicate membership.
/// - Zero-frequency entries are treated as absent.
/// - Frequency magnitude does not affect similarity.
/// - Two distributions without positive-frequency keys return `1.0`.
///
/// These conventions make explicit zero-frequency entries
/// equivalent to missing keys.
///
/// # Returns
///
/// A finite similarity value within `[0.0, 1.0]`.
///
/// # Complexity
///
/// Let `n` and `m` denote the numbers of entries in both maps,
/// including explicitly stored zero-frequency entries.
///
/// - Time: `O(n + m)`.
/// - Auxiliary space: `O(1)`.
/// - Additional heap allocations: none.
///
/// # Panics
///
/// No explicit panic paths are present. Custom key types must
/// provide a valid, non-panicking `Ord` implementation.
///
/// # Examples
///
/// ```
/// use std::collections::BTreeMap;
/// use aivora_math::jaccard_similarity_from_counts;
///
/// let a = BTreeMap::from([("IDENT", 10_u64), ("return", 1)]);
/// let b = BTreeMap::from([("IDENT", 1_u64), ("return", 9)]);
///
/// // Frequency magnitude is irrelevant to set membership.
/// assert_eq!(jaccard_similarity_from_counts(&a, &b), 1.0);
/// ```
///
/// ```
/// use std::collections::BTreeMap;
/// use aivora_math::jaccard_similarity_from_counts;
///
/// let a = BTreeMap::from([("IDENT", 2_u64), ("return", 0)]);
/// let b = BTreeMap::from([("IDENT", 5_u64)]);
///
/// // A zero-frequency entry does not belong to the implicit set.
/// assert_eq!(jaccard_similarity_from_counts(&a, &b), 1.0);
/// ```
#[must_use]
pub fn jaccard_similarity_from_counts<K: Ord>(
    a: &BTreeMap<K, u64>,
    b: &BTreeMap<K, u64>,
) -> f64 {
    let keys_a = a
        .iter()
        .filter(|(_, count)| **count > 0)
        .map(|(key, _)| key);

    let keys_b = b
        .iter()
        .filter(|(_, count)| **count > 0)
        .map(|(key, _)| key);

    ordered_jaccard(keys_a, keys_b)
}

/// Computes Jaccard similarity over two ordered key iterators.
///
/// # Internal Contract
///
/// Both iterators must yield unique keys in ascending order.
///
/// This contract is satisfied by the public interfaces consuming
/// `BTreeSet` and filtered `BTreeMap` iterators.
///
/// # Implementation
///
/// The merge traversal counts the intersection and union directly.
/// The input collections are neither cloned nor modified.
fn ordered_jaccard<'a, K, A, B>(mut iter_a: A, mut iter_b: B) -> f64
where
    K: Ord + 'a,
    A: Iterator<Item = &'a K>,
    B: Iterator<Item = &'a K>,
{
    let mut current_a = iter_a.next();
    let mut current_b = iter_b.next();

    let mut intersection = 0_u64;
    let mut union = 0_u64;

    // Traverse both collections in ascending key order.
    while let (Some(key_a), Some(key_b)) = (current_a, current_b) {
        match key_a.cmp(key_b) {
            Ordering::Less => {
                union += 1;
                current_a = iter_a.next();
            }

            Ordering::Greater => {
                union += 1;
                current_b = iter_b.next();
            }

            Ordering::Equal => {
                intersection += 1;
                union += 1;

                current_a = iter_a.next();
                current_b = iter_b.next();
            }
        }
    }

    // Remaining elements belong exclusively to the union.
    if current_a.is_some() {
        union += 1 + iter_a.count() as u64;
    }

    if current_b.is_some() {
        union += 1 + iter_b.count() as u64;
    }

    // The protocol defines two empty sets as identical.
    if union == 0 {
        return 1.0;
    }

    intersection as f64 / union as f64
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
    fn identical_sets() {
        let a = BTreeSet::from(["def", "return", "IDENT"]);

        assert_similarity(jaccard_similarity(&a, &a), 1.0);
    }

    #[test]
    fn disjoint_sets() {
        let a = BTreeSet::from(["a", "b"]);
        let b = BTreeSet::from(["c", "d"]);

        assert_similarity(jaccard_similarity(&a, &b), 0.0);
    }

    #[test]
    fn partially_overlapping_sets() {
        let a = BTreeSet::from(["a", "b", "c"]);
        let b = BTreeSet::from(["b", "c", "d"]);

        assert_similarity(jaccard_similarity(&a, &b), 0.5);
    }

    #[test]
    fn both_sets_empty() {
        let a: BTreeSet<&str> = BTreeSet::new();
        let b: BTreeSet<&str> = BTreeSet::new();

        assert_similarity(jaccard_similarity(&a, &b), 1.0);
    }

    #[test]
    fn one_set_empty() {
        let a: BTreeSet<&str> = BTreeSet::new();
        let b = BTreeSet::from(["IDENT"]);

        assert_similarity(jaccard_similarity(&a, &b), 0.0);
        assert_similarity(jaccard_similarity(&b, &a), 0.0);
    }

    #[test]
    fn strict_subset() {
        let a = BTreeSet::from(["a", "b"]);
        let b = BTreeSet::from(["a", "b", "c", "d"]);

        assert_similarity(jaccard_similarity(&a, &b), 0.5);
    }

    #[test]
    fn symmetry() {
        let a = BTreeSet::from(["a", "b", "c"]);
        let b = BTreeSet::from(["b", "d", "e"]);

        assert_similarity(
            jaccard_similarity(&a, &b),
            jaccard_similarity(&b, &a),
        );
    }

    #[test]
    fn remaining_entries_in_first_set() {
        let a = BTreeSet::from(["a", "b", "c"]);
        let b = BTreeSet::from(["a"]);

        assert_similarity(jaccard_similarity(&a, &b), 1.0 / 3.0);
    }

    #[test]
    fn remaining_entries_in_second_set() {
        let a = BTreeSet::from(["a"]);
        let b = BTreeSet::from(["a", "b", "c"]);

        assert_similarity(jaccard_similarity(&a, &b), 1.0 / 3.0);
    }

    #[test]
    fn numeric_feature_identifiers() {
        let a = BTreeSet::from([1_u16, 2, 3]);
        let b = BTreeSet::from([2_u16, 3, 4]);

        assert_similarity(jaccard_similarity(&a, &b), 0.5);
    }

    #[test]
    fn tuple_feature_identifiers() {
        let a = BTreeSet::from([("return", "IDENT"), ("IDENT", "*")]);

        let b = BTreeSet::from([("return", "IDENT"), ("IDENT", "+")]);

        assert_similarity(jaccard_similarity(&a, &b), 1.0 / 3.0);
    }

    #[test]
    fn duplicate_input_elements() {
        let a = BTreeSet::from(["a", "a", "b"]);
        let b = BTreeSet::from(["a", "b"]);

        assert_similarity(jaccard_similarity(&a, &b), 1.0);
    }

    #[test]
    fn frequency_magnitude_is_ignored() {
        let a = BTreeMap::from([("a", 2_u64), ("b", 100)]);
        let b = BTreeMap::from([("a", 100_u64), ("b", 2)]);

        assert_similarity(jaccard_similarity_from_counts(&a, &b), 1.0);
    }

    #[test]
    fn partially_overlapping_frequency_maps() {
        let a = BTreeMap::from([("a", 3_u64), ("b", 4)]);
        let b = BTreeMap::from([("b", 5_u64), ("c", 6)]);

        assert_similarity(jaccard_similarity_from_counts(&a, &b), 1.0 / 3.0);
    }

    #[test]
    fn zero_frequency_entries_are_excluded() {
        let a = BTreeMap::from([("a", 3_u64), ("b", 0)]);
        let b = BTreeMap::from([("a", 5_u64)]);

        assert_similarity(jaccard_similarity_from_counts(&a, &b), 1.0);
    }

    #[test]
    fn zero_frequency_maps_are_empty_sets() {
        let a = BTreeMap::from([("a", 0_u64)]);
        let b = BTreeMap::from([("b", 0_u64)]);

        assert_similarity(jaccard_similarity_from_counts(&a, &b), 1.0);
    }

    #[test]
    fn zero_frequency_and_nonempty_maps() {
        let a = BTreeMap::from([("a", 0_u64)]);
        let b = BTreeMap::from([("a", 5_u64)]);

        assert_similarity(jaccard_similarity_from_counts(&a, &b), 0.0);
    }

    #[test]
    fn large_frequency_counts() {
        let a = BTreeMap::from([("a", u64::MAX)]);
        let b = BTreeMap::from([("a", 1_u64)]);

        assert_similarity(jaccard_similarity_from_counts(&a, &b), 1.0);
    }

    #[test]
    fn set_and_frequency_map_equivalence() {
        let set_a = BTreeSet::from(["a", "b"]);
        let set_b = BTreeSet::from(["b", "c"]);

        let map_a = BTreeMap::from([("a", 7_u64), ("b", 3), ("d", 0)]);

        let map_b = BTreeMap::from([("b", 5_u64), ("c", 9)]);

        assert_similarity(
            jaccard_similarity_from_counts(&map_a, &map_b),
            jaccard_similarity(&set_a, &set_b),
        );
    }

    #[test]
    fn exhaustive_small_set_comparison() {
        // Compare every pair of subsets of a four-element universe.
        // The standard set operations serve as an independent
        // reference implementation.
        for mask_a in 0_u8..16 {
            for mask_b in 0_u8..16 {
                let a: BTreeSet<u8> =
                    (0_u8..4).filter(|&i| mask_a & (1_u8 << i) != 0).collect();

                let b: BTreeSet<u8> =
                    (0_u8..4).filter(|&i| mask_b & (1_u8 << i) != 0).collect();

                let intersection = a.intersection(&b).count();
                let union = a.union(&b).count();

                let expected = if union == 0 {
                    1.0
                } else {
                    intersection as f64 / union as f64
                };

                assert_similarity(jaccard_similarity(&a, &b), expected);

                assert_similarity(jaccard_similarity(&b, &a), expected);
            }
        }
    }
}
