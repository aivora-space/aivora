//! Normalized difference for nonnegative numerical observations.
//!
//! Aivora AI - Sovereign Engine / Research Division
//!
//! This module provides a dependency-free implementation of normalized
//! absolute difference for unsigned integer observations.
//!
//! The operation expresses the relative discrepancy between two counts
//! independently of their absolute magnitude, producing a bounded
//! numerical distance suitable for machine learning feature vectors.
//!
//! # Research Context
//!
//! Normalized difference is a shared mathematical primitive used in
//! lexical and structural source-code representations.
//!
//! The Aivora V2 experimental protocol uses this metric for:
//!
//! - F09: Source-code byte count difference.
//! - F10: Normalized token count difference.
//! - F11: Tokenized source-code line count difference.
//! - F18: Abstract syntax tree node count difference.
//! - F19: Maximum abstract syntax tree depth difference.
//!
//! Unlike cosine and Jaccard similarity, normalized difference
//! represents a distance rather than a similarity.
//!
//! Consequently, smaller values indicate greater numerical agreement.
//!
//! # Implementation Guarantees
//!
//! - No third-party dependencies.
//! - No heap allocations.
//! - No unsafe code.
//! - Constant-time arithmetic complexity.
//! - Constant auxiliary space complexity.
//! - Double-precision floating-point output.
//! - Explicit handling of zero-valued observations.
//! - Overflow-safe unsigned integer subtraction.

/// Computes the normalized absolute difference between two counts.
///
/// The operation measures the relative discrepancy between two
/// nonnegative integer observations, using the larger observation
/// as the normalization factor.
///
/// # Mathematical Definition
///
/// ```text
///                 |a - b|
/// D(a, b) = -------------------
///              max(1, a, b)
/// ```
///
/// The denominator is bounded below by one, ensuring that the
/// operation remains defined when both observations are zero.
///
/// # Arguments
///
/// - `a`: The first nonnegative integer observation.
/// - `b`: The second nonnegative integer observation.
///
/// Both observations are represented as unsigned 64-bit integers.
///
/// Typical observations include source-code byte counts, token
/// counts, line counts, AST node counts, and structural depths.
///
/// # Returns
///
/// A finite `f64` value within the inclusive interval `[0.0, 1.0]`.
///
/// - `0.0`: Identical numerical observations.
/// - `1.0`: Maximum relative discrepancy, up to rounding.
/// - Intermediate values: Partial relative discrepancy.
///
/// This function returns a distance. Its interpretation is therefore
/// different from cosine and Jaccard similarity.
///
/// # Numerical Conventions
///
/// Following the Aivora V2 experimental protocol:
///
/// - Identical observations produce `0.0`.
/// - Two zero-valued observations produce `0.0`.
/// - One zero and one positive observation produce `1.0`.
/// - The result is symmetric with respect to its arguments.
/// - Negative observations are excluded by the input type.
///
/// # Numerical Stability
///
/// The absolute difference is computed using unsigned integer
/// arithmetic before conversion to double-precision floating point.
///
/// This prevents integer subtraction underflow and preserves small
/// integer differences between large observations.
///
/// Converting both observations to floating point before subtraction
/// could erase small differences due to the finite precision of
/// the `f64` representation.
///
/// Floating-point conversion and division remain approximate.
/// Integers above the exact integer precision of `f64` may be
/// rounded during conversion.
///
/// # Algorithm
///
/// 1. Compute the unsigned absolute difference.
/// 2. Select the largest observation as the normalization factor.
/// 3. Bound the normalization factor below by one.
/// 4. Convert both values to double precision.
/// 5. Return the normalized quotient.
///
/// # Complexity
///
/// - Time: `O(1)` arithmetic operations.
/// - Auxiliary space: `O(1)`.
/// - Heap allocations: none.
///
/// Constant-time complexity refers to the fixed number of arithmetic
/// operations, not to cryptographic timing guarantees.
///
/// # Panics
///
/// This function does not panic for any valid `u64` arguments.
///
/// The subtraction cannot underflow, and the normalization factor
/// is guaranteed to be greater than or equal to one.
///
/// # Examples
///
/// ## Identical observations
///
/// ```
/// use aivora_math::normalized_difference;
///
/// assert_eq!(normalized_difference(100, 100), 0.0);
/// ```
///
/// ## Relative token count discrepancy
///
/// ```
/// use aivora_math::normalized_difference;
///
/// let distance = normalized_difference(100, 75);
///
/// assert!((distance - 0.25).abs() <= 1e-12);
/// ```
///
/// ## Empty and nonempty representations
///
/// ```
/// use aivora_math::normalized_difference;
///
/// assert_eq!(normalized_difference(0, 100), 1.0);
/// assert_eq!(normalized_difference(0, 0), 0.0);
/// ```
///
/// ## Large integer observations
///
/// ```
/// use aivora_math::normalized_difference;
///
/// let a = u64::MAX;
/// let b = u64::MAX - 1;
///
/// // Integer subtraction preserves the difference of one.
/// assert!(normalized_difference(a, b) > 0.0);
/// ```
#[must_use]
pub fn normalized_difference(a: u64, b: u64) -> f64 {
    // Compute the absolute difference before floating-point conversion
    // to preserve integer precision and prevent subtraction underflow.
    let difference = a.abs_diff(b);

    // Bound the denominator below by one to preserve a defined
    // numerical result when both observations are zero.
    let scale = a.max(b).max(1);

    difference as f64 / scale as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Absolute numerical tolerance defined by the V2 protocol.
    const EPSILON: f64 = 1e-12;

    /// Validates numerical accuracy and the supported output domain.
    fn assert_distance(actual: f64, expected: f64) {
        assert!(
            actual.is_finite(),
            "Expected finite distance, received {actual}"
        );

        assert!(
            (0.0..=1.0).contains(&actual),
            "Distance outside valid range: {actual}"
        );

        assert!(
            (actual - expected).abs() <= EPSILON,
            "Expected {expected}, received {actual}"
        );
    }

    #[test]
    fn identical_observations() {
        assert_distance(normalized_difference(100, 100), 0.0);
    }

    #[test]
    fn both_observations_zero() {
        assert_distance(normalized_difference(0, 0), 0.0);
    }

    #[test]
    fn first_observation_zero() {
        assert_distance(normalized_difference(0, 100), 1.0);
    }

    #[test]
    fn second_observation_zero() {
        assert_distance(normalized_difference(100, 0), 1.0);
    }

    #[test]
    fn partially_different_observations() {
        assert_distance(normalized_difference(100, 75), 0.25);
    }

    #[test]
    fn half_magnitude_difference() {
        assert_distance(normalized_difference(100, 50), 0.5);
    }

    #[test]
    fn symmetry() {
        let forward = normalized_difference(125, 50);
        let reverse = normalized_difference(50, 125);

        assert_distance(forward, reverse);
    }

    #[test]
    fn scale_invariance() {
        let original = normalized_difference(100, 75);
        let scaled = normalized_difference(1000, 750);

        assert_distance(original, scaled);
    }

    #[test]
    fn small_relative_difference() {
        assert_distance(normalized_difference(1000, 975), 0.025);
    }

    #[test]
    fn minimum_nonzero_observation() {
        assert_distance(normalized_difference(1, 0), 1.0);
        assert_distance(normalized_difference(1, 1), 0.0);
    }

    #[test]
    fn maximum_identical_observations() {
        assert_distance(normalized_difference(u64::MAX, u64::MAX), 0.0);
    }

    #[test]
    fn maximum_relative_difference() {
        assert_distance(normalized_difference(u64::MAX, 0), 1.0);

        assert_distance(normalized_difference(0, u64::MAX), 1.0);
    }

    #[test]
    fn adjacent_large_integers_preserve_difference() {
        let a = u64::MAX;
        let b = u64::MAX - 1;

        let actual = normalized_difference(a, b);
        let expected = 1.0 / u64::MAX as f64;

        // A general absolute tolerance would incorrectly allow
        // zero here. Verify the small positive result explicitly.
        assert!(actual > 0.0);
        assert_eq!(actual, expected);
    }

    #[test]
    fn integer_precision_boundary() {
        let a = (1_u64 << 53) + 1;
        let b = 1_u64 << 53;

        let actual = normalized_difference(a, b);

        // These adjacent integers can map to the same f64 value.
        // Subtraction must therefore occur before conversion.
        assert!(actual > 0.0);
        assert_eq!(actual, 1.0 / a as f64);
    }

    #[test]
    fn monotonic_relative_discrepancy() {
        let reference = 100;

        let small = normalized_difference(reference, 90);
        let medium = normalized_difference(reference, 50);
        let large = normalized_difference(reference, 10);

        assert!(small < medium);
        assert!(medium < large);
    }

    #[test]
    fn exhaustive_small_integer_comparison() {
        // Validate all pairs of observations in the interval [0, 255]
        // against a direct mathematical reference implementation.
        for a in 0_u64..=255 {
            for b in 0_u64..=255 {
                let numerator = (a as f64 - b as f64).abs();

                let denominator = (a as f64).max(b as f64).max(1.0);

                let expected = numerator / denominator;

                assert_distance(normalized_difference(a, b), expected);

                assert_distance(normalized_difference(b, a), expected);
            }
        }
    }
}
