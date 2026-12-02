//! Numerically stable activation functions for native inference.
//!
//! This module implements the canonical activation functions used by
//! the supported mathematical model families.
//!
//! # Supported Activations
//!
//! - Double-precision sigmoid.
//! - Single-precision sigmoid.
//! - Double-precision rectified linear unit.
//! - Single-precision rectified linear unit.
//!
//! # Numerical Contract
//!
//! All activation inputs must be finite.
//!
//! Non-finite values are rejected before applying an activation.
//! This prevents numerical failures from being silently converted
//! into apparently valid classification scores or hidden activations.
//!
//! Sigmoid uses a sign-dependent formulation that avoids unnecessary
//! exponential overflow.
//!
//! ReLU preserves strictly positive finite values and maps all
//! nonpositive finite values to positive zero.
//!
//! Both numerical precisions are implemented directly. Single-
//! precision operations do not pass through double-precision
//! intermediate calculations.
//!
//! # Runtime Characteristics
//!
//! Activation functions require no heap allocation, external model
//! runtime or mutable global state.
//!
//! Results are deterministic within the same numerical environment.
//! Bitwise equivalence across architectures and mathematical library
//! implementations is not guaranteed.

use crate::error::{ComputationStage, InferenceError, InferenceResult};

// ================================================================
// Double-Precision Sigmoid
// ================================================================

/// Computes the numerically stable double-precision sigmoid.
///
/// The sigmoid maps a finite scalar logit into the inclusive
/// interval from zero to one.
///
/// A sign-dependent formulation ensures that the exponential
/// argument is never positive.
///
/// Extremely large finite logits may saturate to zero or one
/// through ordinary floating-point rounding.
///
/// # Errors
///
/// Returns [`InferenceError::NonFiniteComputation`] if the supplied
/// logit is NaN or infinite.
///
/// # Examples
///
/// ```
/// use aivora_inference::activation::sigmoid_f64;
///
/// assert_eq!(sigmoid_f64(0.0).unwrap(), 0.5);
/// assert!(sigmoid_f64(2.0).unwrap() > 0.5);
/// assert!(sigmoid_f64(-2.0).unwrap() < 0.5);
/// assert!(sigmoid_f64(f64::NAN).is_err());
/// ```
#[inline]
pub fn sigmoid_f64(value: f64) -> InferenceResult<f64> {
    if !value.is_finite() {
        return Err(InferenceError::NonFiniteComputation {
            stage: ComputationStage::Sigmoid,
            index: None,
        });
    }

    let result = if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();

        exponential / (1.0 + exponential)
    };

    Ok(result)
}

// ================================================================
// Single-Precision Sigmoid
// ================================================================

/// Computes the numerically stable single-precision sigmoid.
///
/// All arithmetic is performed using single-precision floating-point
/// values.
///
/// This function is intended for neural architectures whose canonical
/// parameters and intermediate activations use `f32`.
///
/// The result belongs to the inclusive interval from zero to one.
///
/// # Errors
///
/// Returns [`InferenceError::NonFiniteComputation`] if the supplied
/// logit is NaN or infinite.
///
/// # Examples
///
/// ```
/// use aivora_inference::activation::sigmoid_f32;
///
/// assert_eq!(sigmoid_f32(0.0).unwrap(), 0.5);
/// assert_eq!(sigmoid_f32(1000.0).unwrap(), 1.0);
/// assert_eq!(sigmoid_f32(-1000.0).unwrap(), 0.0);
/// assert!(sigmoid_f32(f32::INFINITY).is_err());
/// ```
#[inline]
pub fn sigmoid_f32(value: f32) -> InferenceResult<f32> {
    if !value.is_finite() {
        return Err(InferenceError::NonFiniteComputation {
            stage: ComputationStage::Sigmoid,
            index: None,
        });
    }

    let result = if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();

        exponential / (1.0 + exponential)
    };

    Ok(result)
}

// ================================================================
// Double-Precision Rectified Linear Unit
// ================================================================

/// Computes the double-precision rectified linear activation.
///
/// Strictly positive finite values are preserved exactly.
///
/// Negative values and both signed zero representations produce
/// positive zero.
///
/// The implementation explicitly validates the input before applying
/// the activation. In particular, NaN is not silently replaced
/// with zero.
///
/// # Errors
///
/// Returns [`InferenceError::NonFiniteComputation`] if the supplied
/// value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use aivora_inference::activation::relu_f64;
///
/// assert_eq!(relu_f64(-3.0).unwrap(), 0.0);
/// assert_eq!(relu_f64(0.0).unwrap(), 0.0);
/// assert_eq!(relu_f64(3.0).unwrap(), 3.0);
/// assert!(relu_f64(f64::NAN).is_err());
/// ```
#[inline]
pub fn relu_f64(value: f64) -> InferenceResult<f64> {
    if !value.is_finite() {
        return Err(InferenceError::NonFiniteComputation {
            stage: ComputationStage::Relu,
            index: None,
        });
    }

    if value > 0.0 { Ok(value) } else { Ok(0.0) }
}

// ================================================================
// Single-Precision Rectified Linear Unit
// ================================================================

/// Computes the single-precision rectified linear activation.
///
/// Strictly positive finite values are preserved exactly, including
/// positive subnormal values.
///
/// Negative values and both signed zero representations produce
/// positive zero.
///
/// This activation is used by the canonical multilayer perceptron
/// and Siamese convolutional neural network architectures.
///
/// # Errors
///
/// Returns [`InferenceError::NonFiniteComputation`] if the supplied
/// value is NaN or infinite.
///
/// # Examples
///
/// ```
/// use aivora_inference::activation::relu_f32;
///
/// assert_eq!(relu_f32(-2.5).unwrap(), 0.0);
/// assert_eq!(relu_f32(2.5).unwrap(), 2.5);
/// assert_eq!(relu_f32(-0.0).unwrap().to_bits(), 0);
/// assert!(relu_f32(f32::NEG_INFINITY).is_err());
/// ```
#[inline]
pub fn relu_f32(value: f32) -> InferenceResult<f32> {
    if !value.is_finite() {
        return Err(InferenceError::NonFiniteComputation {
            stage: ComputationStage::Relu,
            index: None,
        });
    }

    if value > 0.0 { Ok(value) } else { Ok(0.0) }
}

// ================================================================
// Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    // ============================================================
    // Numerical Fixtures
    // ============================================================

    const F64_TOLERANCE: f64 = 1e-14;

    const F32_TOLERANCE: f32 = 2e-7;

    const SIGMOID_REFERENCE: [(f64, f64); 13] = [
        (-12.0, 0.000_006_144_174_602_214_718),
        (-8.0, 0.000_335_350_130_466_478_1),
        (-4.0, 0.017_986_209_962_091_56),
        (-2.0, 0.119_202_922_022_117_55),
        (-1.0, 0.268_941_421_369_995_1),
        (-0.5, 0.377_540_668_798_145_4),
        (0.0, 0.5),
        (0.5, 0.622_459_331_201_854_6),
        (1.0, 0.731_058_578_630_004_9),
        (2.0, 0.880_797_077_977_882_3),
        (4.0, 0.982_013_790_037_908_5),
        (8.0, 0.999_664_649_869_533_6),
        (12.0, 0.999_993_855_825_397_8),
    ];

    fn assert_close_f64(actual: f64, expected: f64, tolerance: f64) {
        let difference = (actual - expected).abs();

        assert!(
            difference <= tolerance,
            "actual={actual}, expected={expected}, \
             difference={difference}, tolerance={tolerance}"
        );
    }

    fn assert_close_f32(actual: f32, expected: f32, tolerance: f32) {
        let difference = (actual - expected).abs();

        assert!(
            difference <= tolerance,
            "actual={actual}, expected={expected}, \
             difference={difference}, tolerance={tolerance}"
        );
    }

    // ============================================================
    // Double-Precision Sigmoid / Basic Behavior
    // ============================================================

    #[test]
    fn sigmoid_f64_zero_returns_half() {
        assert_eq!(sigmoid_f64(0.0).unwrap(), 0.5);
    }

    #[test]
    fn sigmoid_f64_negative_zero_returns_half() {
        assert_eq!(sigmoid_f64(-0.0).unwrap(), 0.5);
    }

    #[test]
    fn sigmoid_f64_signed_zero_results_are_identical() {
        let positive = sigmoid_f64(0.0).unwrap();
        let negative = sigmoid_f64(-0.0).unwrap();

        assert_eq!(positive.to_bits(), negative.to_bits());
    }

    #[test]
    fn sigmoid_f64_positive_logit_exceeds_half() {
        assert!(sigmoid_f64(1.0).unwrap() > 0.5);
    }

    #[test]
    fn sigmoid_f64_negative_logit_is_below_half() {
        assert!(sigmoid_f64(-1.0).unwrap() < 0.5);
    }

    #[test]
    fn sigmoid_f64_matches_reference_values() {
        for (input, expected) in SIGMOID_REFERENCE {
            assert_close_f64(
                sigmoid_f64(input).unwrap(),
                expected,
                F64_TOLERANCE,
            );
        }
    }

    #[test]
    fn sigmoid_f64_matches_closed_form_at_log_two() {
        let value = sigmoid_f64(2.0_f64.ln()).unwrap();

        assert_close_f64(value, 2.0 / 3.0, F64_TOLERANCE);
    }

    #[test]
    fn sigmoid_f64_matches_negative_log_two() {
        let value = sigmoid_f64(-2.0_f64.ln()).unwrap();

        assert_close_f64(value, 1.0 / 3.0, F64_TOLERANCE);
    }

    #[test]
    fn sigmoid_f64_matches_closed_form_at_log_three() {
        let value = sigmoid_f64(3.0_f64.ln()).unwrap();

        assert_close_f64(value, 0.75, F64_TOLERANCE);
    }

    #[test]
    fn sigmoid_f64_matches_negative_log_three() {
        let value = sigmoid_f64(-3.0_f64.ln()).unwrap();

        assert_close_f64(value, 0.25, F64_TOLERANCE);
    }

    // ============================================================
    // Single-Precision Sigmoid / Basic Behavior
    // ============================================================

    #[test]
    fn sigmoid_f32_zero_returns_half() {
        assert_eq!(sigmoid_f32(0.0).unwrap(), 0.5);
    }

    #[test]
    fn sigmoid_f32_negative_zero_returns_half() {
        assert_eq!(sigmoid_f32(-0.0).unwrap(), 0.5);
    }

    #[test]
    fn sigmoid_f32_signed_zero_results_are_identical() {
        let positive = sigmoid_f32(0.0).unwrap();
        let negative = sigmoid_f32(-0.0).unwrap();

        assert_eq!(positive.to_bits(), negative.to_bits());
    }

    #[test]
    fn sigmoid_f32_positive_logit_exceeds_half() {
        assert!(sigmoid_f32(1.0).unwrap() > 0.5);
    }

    #[test]
    fn sigmoid_f32_negative_logit_is_below_half() {
        assert!(sigmoid_f32(-1.0).unwrap() < 0.5);
    }

    #[test]
    fn sigmoid_f32_matches_reference_values() {
        for (input, expected) in SIGMOID_REFERENCE {
            assert_close_f32(
                sigmoid_f32(input as f32).unwrap(),
                expected as f32,
                F32_TOLERANCE,
            );
        }
    }

    #[test]
    fn sigmoid_f32_matches_closed_form_at_log_two() {
        let value = sigmoid_f32(2.0_f32.ln()).unwrap();

        assert_close_f32(value, 2.0 / 3.0, F32_TOLERANCE);
    }

    #[test]
    fn sigmoid_f32_matches_negative_log_two() {
        let value = sigmoid_f32(-2.0_f32.ln()).unwrap();

        assert_close_f32(value, 1.0 / 3.0, F32_TOLERANCE);
    }

    #[test]
    fn sigmoid_f32_matches_closed_form_at_log_three() {
        let value = sigmoid_f32(3.0_f32.ln()).unwrap();

        assert_close_f32(value, 0.75, F32_TOLERANCE);
    }

    #[test]
    fn sigmoid_f32_matches_negative_log_three() {
        let value = sigmoid_f32(-3.0_f32.ln()).unwrap();

        assert_close_f32(value, 0.25, F32_TOLERANCE);
    }

    // ============================================================
    // Sigmoid / Saturation and Extreme Values
    // ============================================================

    #[test]
    fn sigmoid_f64_maximum_finite_value_saturates_to_one() {
        assert_eq!(sigmoid_f64(f64::MAX).unwrap(), 1.0);
    }

    #[test]
    fn sigmoid_f64_minimum_finite_value_saturates_to_zero() {
        assert_eq!(sigmoid_f64(f64::MIN).unwrap(), 0.0);
    }

    #[test]
    fn sigmoid_f32_maximum_finite_value_saturates_to_one() {
        assert_eq!(sigmoid_f32(f32::MAX).unwrap(), 1.0);
    }

    #[test]
    fn sigmoid_f32_minimum_finite_value_saturates_to_zero() {
        assert_eq!(sigmoid_f32(f32::MIN).unwrap(), 0.0);
    }

    #[test]
    fn sigmoid_f64_large_positive_logit_remains_finite() {
        for value in [100.0, 500.0, 1000.0, 10000.0] {
            let result = sigmoid_f64(value).unwrap();

            assert!(result.is_finite());
            assert_eq!(result, 1.0);
        }
    }

    #[test]
    fn sigmoid_f32_large_positive_logit_remains_finite() {
        for value in [100.0, 500.0, 1000.0, 10000.0] {
            let result = sigmoid_f32(value).unwrap();

            assert!(result.is_finite());
            assert_eq!(result, 1.0);
        }
    }

    #[test]
    fn sigmoid_f64_large_negative_logit_remains_finite() {
        for value in [-100.0, -500.0, -1000.0, -10000.0] {
            let result = sigmoid_f64(value).unwrap();

            assert!(result.is_finite());
            assert!((0.0..=1.0).contains(&result));
        }
    }

    #[test]
    fn sigmoid_f32_large_negative_logit_remains_finite() {
        for value in [-100.0, -500.0, -1000.0, -10000.0] {
            let result = sigmoid_f32(value).unwrap();

            assert!(result.is_finite());
            assert!((0.0..=1.0).contains(&result));
        }
    }

    #[test]
    fn sigmoid_f64_avoids_negative_logit_exponential_overflow() {
        let value = sigmoid_f64(-710.0).unwrap();

        assert!(value.is_finite());
        assert!(value > 0.0);
        assert!(value < f64::MIN_POSITIVE);
    }

    #[test]
    fn sigmoid_f32_avoids_negative_logit_exponential_overflow() {
        let value = sigmoid_f32(-90.0).unwrap();

        assert!(value.is_finite());
        assert!(value > 0.0);
        assert!(value < f32::MIN_POSITIVE);
    }

    #[test]
    fn sigmoid_f64_negative_saturation_is_positive_zero() {
        let value = sigmoid_f64(f64::MIN).unwrap();

        assert_eq!(value.to_bits(), 0);
    }

    #[test]
    fn sigmoid_f32_negative_saturation_is_positive_zero() {
        let value = sigmoid_f32(f32::MIN).unwrap();

        assert_eq!(value.to_bits(), 0);
    }

    #[test]
    fn sigmoid_f64_smallest_positive_subnormal_is_supported() {
        let value = f64::from_bits(1);

        assert_eq!(sigmoid_f64(value).unwrap(), 0.5);
    }

    #[test]
    fn sigmoid_f32_smallest_positive_subnormal_is_supported() {
        let value = f32::from_bits(1);

        assert_eq!(sigmoid_f32(value).unwrap(), 0.5);
    }

    #[test]
    fn sigmoid_f64_smallest_negative_subnormal_is_supported() {
        let value = -f64::from_bits(1);

        assert_eq!(sigmoid_f64(value).unwrap(), 0.5);
    }

    #[test]
    fn sigmoid_f32_smallest_negative_subnormal_is_supported() {
        let value = -f32::from_bits(1);

        assert_eq!(sigmoid_f32(value).unwrap(), 0.5);
    }

    // ============================================================
    // Sigmoid / Numerical Properties
    // ============================================================

    #[test]
    fn sigmoid_f64_output_remains_in_canonical_domain() {
        for step in -20000..=20000 {
            let input = f64::from(step) / 10.0;
            let result = sigmoid_f64(input).unwrap();

            assert!(result.is_finite());
            assert!((0.0..=1.0).contains(&result));
        }
    }

    #[test]
    fn sigmoid_f32_output_remains_in_canonical_domain() {
        for step in -20000..=20000 {
            let input = step as f32 / 10.0;
            let result = sigmoid_f32(input).unwrap();

            assert!(result.is_finite());
            assert!((0.0..=1.0).contains(&result));
        }
    }

    #[test]
    fn sigmoid_f64_is_monotonic() {
        let mut previous = 0.0;

        for step in -10000..=10000 {
            let input = f64::from(step) / 100.0;
            let current = sigmoid_f64(input).unwrap();

            assert!(current >= previous);

            previous = current;
        }
    }

    #[test]
    fn sigmoid_f32_is_monotonic() {
        let mut previous = 0.0;

        for step in -10000..=10000 {
            let input = step as f32 / 100.0;
            let current = sigmoid_f32(input).unwrap();

            assert!(current >= previous);

            previous = current;
        }
    }

    #[test]
    fn sigmoid_f64_preserves_complement_symmetry() {
        for step in -1000..=1000 {
            let input = f64::from(step) / 10.0;

            let positive = sigmoid_f64(input).unwrap();
            let negative = sigmoid_f64(-input).unwrap();

            assert_close_f64(positive + negative, 1.0, F64_TOLERANCE);
        }
    }

    #[test]
    fn sigmoid_f32_preserves_complement_symmetry() {
        for step in -1000..=1000 {
            let input = step as f32 / 10.0;

            let positive = sigmoid_f32(input).unwrap();
            let negative = sigmoid_f32(-input).unwrap();

            assert_close_f32(positive + negative, 1.0, F32_TOLERANCE);
        }
    }

    #[test]
    fn sigmoid_f64_matches_direct_formula_in_safe_domain() {
        for step in -400..=400 {
            let input = f64::from(step) / 10.0;
            let expected = 1.0 / (1.0 + (-input).exp());

            assert_close_f64(
                sigmoid_f64(input).unwrap(),
                expected,
                F64_TOLERANCE,
            );
        }
    }

    #[test]
    fn sigmoid_f32_matches_direct_formula_in_safe_domain() {
        for step in -400..=400 {
            let input = step as f32 / 10.0;
            let expected = 1.0 / (1.0 + (-input).exp());

            assert_close_f32(
                sigmoid_f32(input).unwrap(),
                expected,
                F32_TOLERANCE,
            );
        }
    }

    #[test]
    fn sigmoid_f64_is_strictly_increasing_in_central_domain() {
        let mut previous = sigmoid_f64(-5.0).unwrap();

        for step in -499..=500 {
            let input = f64::from(step) / 100.0;
            let current = sigmoid_f64(input).unwrap();

            assert!(current > previous);

            previous = current;
        }
    }

    #[test]
    fn sigmoid_f32_is_strictly_increasing_in_central_domain() {
        let mut previous = sigmoid_f32(-5.0).unwrap();

        for step in -499..=500 {
            let input = step as f32 / 100.0;
            let current = sigmoid_f32(input).unwrap();

            assert!(current > previous);

            previous = current;
        }
    }

    #[test]
    fn sigmoid_precisions_agree_within_single_precision_tolerance() {
        for step in -1000..=1000 {
            let input = step as f32 / 10.0;

            let single = sigmoid_f32(input).unwrap();

            let double = sigmoid_f64(f64::from(input)).unwrap();

            assert_close_f64(
                f64::from(single),
                double,
                f64::from(F32_TOLERANCE),
            );
        }
    }

    // ============================================================
    // Sigmoid / Non-Finite Input Rejection
    // ============================================================

    #[test]
    fn sigmoid_f64_rejects_nan() {
        assert!(matches!(
            sigmoid_f64(f64::NAN),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Sigmoid,
                index: None,
            })
        ));
    }

    #[test]
    fn sigmoid_f64_rejects_positive_infinity() {
        assert!(matches!(
            sigmoid_f64(f64::INFINITY),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Sigmoid,
                index: None,
            })
        ));
    }

    #[test]
    fn sigmoid_f64_rejects_negative_infinity() {
        assert!(matches!(
            sigmoid_f64(f64::NEG_INFINITY),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Sigmoid,
                index: None,
            })
        ));
    }

    #[test]
    fn sigmoid_f32_rejects_nan() {
        assert!(matches!(
            sigmoid_f32(f32::NAN),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Sigmoid,
                index: None,
            })
        ));
    }

    #[test]
    fn sigmoid_f32_rejects_positive_infinity() {
        assert!(matches!(
            sigmoid_f32(f32::INFINITY),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Sigmoid,
                index: None,
            })
        ));
    }

    #[test]
    fn sigmoid_f32_rejects_negative_infinity() {
        assert!(matches!(
            sigmoid_f32(f32::NEG_INFINITY),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Sigmoid,
                index: None,
            })
        ));
    }

    #[test]
    fn sigmoid_f64_rejects_distinct_nan_encodings() {
        let encodings = [
            0x7ff8_0000_0000_0001_u64,
            0x7ff0_0000_0000_0001_u64,
            0x7fff_ffff_ffff_ffff_u64,
            0xfff8_0000_0000_0001_u64,
            0xfff0_0000_0000_0001_u64,
        ];

        for bits in encodings {
            let value = f64::from_bits(bits);

            assert!(value.is_nan());
            assert!(sigmoid_f64(value).is_err());
        }
    }

    #[test]
    fn sigmoid_f32_rejects_distinct_nan_encodings() {
        let encodings = [
            0x7fc0_0001_u32,
            0x7f80_0001_u32,
            0x7fff_ffff_u32,
            0xffc0_0001_u32,
            0xff80_0001_u32,
        ];

        for bits in encodings {
            let value = f32::from_bits(bits);

            assert!(value.is_nan());
            assert!(sigmoid_f32(value).is_err());
        }
    }

    // ============================================================
    // Double-Precision ReLU / Basic Behavior
    // ============================================================

    #[test]
    fn relu_f64_positive_value_is_preserved() {
        assert_eq!(relu_f64(3.0).unwrap(), 3.0);
    }

    #[test]
    fn relu_f64_negative_value_is_suppressed() {
        assert_eq!(relu_f64(-3.0).unwrap(), 0.0);
    }

    #[test]
    fn relu_f64_positive_zero_is_preserved() {
        assert_eq!(relu_f64(0.0).unwrap().to_bits(), 0);
    }

    #[test]
    fn relu_f64_negative_zero_becomes_positive_zero() {
        assert_eq!(relu_f64(-0.0).unwrap().to_bits(), 0);
    }

    #[test]
    fn relu_f64_maximum_finite_value_is_preserved() {
        assert_eq!(relu_f64(f64::MAX).unwrap(), f64::MAX);
    }

    #[test]
    fn relu_f64_minimum_finite_value_is_suppressed() {
        assert_eq!(relu_f64(f64::MIN).unwrap(), 0.0);
    }

    #[test]
    fn relu_f64_minimum_positive_normal_is_preserved() {
        let value = f64::MIN_POSITIVE;

        assert_eq!(relu_f64(value).unwrap().to_bits(), value.to_bits(),);
    }

    #[test]
    fn relu_f64_minimum_positive_subnormal_is_preserved() {
        let value = f64::from_bits(1);

        assert_eq!(relu_f64(value).unwrap().to_bits(), value.to_bits(),);
    }

    #[test]
    fn relu_f64_negative_subnormal_is_suppressed() {
        let value = -f64::from_bits(1);

        assert_eq!(relu_f64(value).unwrap().to_bits(), 0);
    }

    #[test]
    fn relu_f64_positive_fraction_is_preserved_bitwise() {
        let value = 0.123_456_789_012_345_f64;

        assert_eq!(relu_f64(value).unwrap().to_bits(), value.to_bits(),);
    }

    // ============================================================
    // Single-Precision ReLU / Basic Behavior
    // ============================================================

    #[test]
    fn relu_f32_positive_value_is_preserved() {
        assert_eq!(relu_f32(3.0).unwrap(), 3.0);
    }

    #[test]
    fn relu_f32_negative_value_is_suppressed() {
        assert_eq!(relu_f32(-3.0).unwrap(), 0.0);
    }

    #[test]
    fn relu_f32_positive_zero_is_preserved() {
        assert_eq!(relu_f32(0.0).unwrap().to_bits(), 0);
    }

    #[test]
    fn relu_f32_negative_zero_becomes_positive_zero() {
        assert_eq!(relu_f32(-0.0).unwrap().to_bits(), 0);
    }

    #[test]
    fn relu_f32_maximum_finite_value_is_preserved() {
        assert_eq!(relu_f32(f32::MAX).unwrap(), f32::MAX);
    }

    #[test]
    fn relu_f32_minimum_finite_value_is_suppressed() {
        assert_eq!(relu_f32(f32::MIN).unwrap(), 0.0);
    }

    #[test]
    fn relu_f32_minimum_positive_normal_is_preserved() {
        let value = f32::MIN_POSITIVE;

        assert_eq!(relu_f32(value).unwrap().to_bits(), value.to_bits(),);
    }

    #[test]
    fn relu_f32_minimum_positive_subnormal_is_preserved() {
        let value = f32::from_bits(1);

        assert_eq!(relu_f32(value).unwrap().to_bits(), value.to_bits(),);
    }

    #[test]
    fn relu_f32_negative_subnormal_is_suppressed() {
        let value = -f32::from_bits(1);

        assert_eq!(relu_f32(value).unwrap().to_bits(), 0);
    }

    #[test]
    fn relu_f32_positive_fraction_is_preserved_bitwise() {
        let value = 0.123_456_7_f32;

        assert_eq!(relu_f32(value).unwrap().to_bits(), value.to_bits(),);
    }

    // ============================================================
    // ReLU / Numerical Properties
    // ============================================================

    #[test]
    fn relu_f64_never_returns_negative_values() {
        for step in -10000..=10000 {
            let input = f64::from(step) / 10.0;
            let output = relu_f64(input).unwrap();

            assert!(output.is_finite());
            assert!(output >= 0.0);
            assert!(!output.is_sign_negative());
        }
    }

    #[test]
    fn relu_f32_never_returns_negative_values() {
        for step in -10000..=10000 {
            let input = step as f32 / 10.0;
            let output = relu_f32(input).unwrap();

            assert!(output.is_finite());
            assert!(output >= 0.0);
            assert!(!output.is_sign_negative());
        }
    }

    #[test]
    fn relu_f64_matches_independent_maximum_reference() {
        for step in -10000..=10000 {
            let input = f64::from(step) / 10.0;

            assert_eq!(relu_f64(input).unwrap(), input.max(0.0),);
        }
    }

    #[test]
    fn relu_f32_matches_independent_maximum_reference() {
        for step in -10000..=10000 {
            let input = step as f32 / 10.0;

            assert_eq!(relu_f32(input).unwrap(), input.max(0.0),);
        }
    }

    #[test]
    fn relu_f64_preserves_all_tested_positive_bit_patterns() {
        for step in 1..=10000 {
            let input = f64::from(step) / 7.0;

            assert_eq!(relu_f64(input).unwrap().to_bits(), input.to_bits(),);
        }
    }

    #[test]
    fn relu_f32_preserves_all_tested_positive_bit_patterns() {
        for step in 1..=10000 {
            let input = step as f32 / 7.0;

            assert_eq!(relu_f32(input).unwrap().to_bits(), input.to_bits(),);
        }
    }

    #[test]
    fn relu_f64_negative_domain_produces_positive_zero() {
        for step in 1..=10000 {
            let input = -f64::from(step) / 7.0;

            assert_eq!(relu_f64(input).unwrap().to_bits(), 0);
        }
    }

    #[test]
    fn relu_f32_negative_domain_produces_positive_zero() {
        for step in 1..=10000 {
            let input = -(step as f32) / 7.0;

            assert_eq!(relu_f32(input).unwrap().to_bits(), 0);
        }
    }

    #[test]
    fn relu_f64_is_monotonic() {
        let mut previous = 0.0;

        for step in -10000..=10000 {
            let input = f64::from(step) / 10.0;
            let current = relu_f64(input).unwrap();

            assert!(current >= previous);

            previous = current;
        }
    }

    #[test]
    fn relu_f32_is_monotonic() {
        let mut previous = 0.0;

        for step in -10000..=10000 {
            let input = step as f32 / 10.0;
            let current = relu_f32(input).unwrap();

            assert!(current >= previous);

            previous = current;
        }
    }

    #[test]
    fn relu_f64_is_idempotent() {
        for step in -10000..=10000 {
            let input = f64::from(step) / 10.0;

            let first = relu_f64(input).unwrap();
            let second = relu_f64(first).unwrap();

            assert_eq!(first.to_bits(), second.to_bits());
        }
    }

    #[test]
    fn relu_f32_is_idempotent() {
        for step in -10000..=10000 {
            let input = step as f32 / 10.0;

            let first = relu_f32(input).unwrap();
            let second = relu_f32(first).unwrap();

            assert_eq!(first.to_bits(), second.to_bits());
        }
    }

    #[test]
    fn relu_f64_preserves_positive_homogeneity() {
        for step in -1000..=1000 {
            let input = f64::from(step) / 16.0;

            let direct = relu_f64(input * 2.0).unwrap();
            let scaled = relu_f64(input).unwrap() * 2.0;

            assert_eq!(direct.to_bits(), scaled.to_bits());
        }
    }

    #[test]
    fn relu_f32_preserves_positive_homogeneity() {
        for step in -1000..=1000 {
            let input = step as f32 / 16.0;

            let direct = relu_f32(input * 2.0).unwrap();
            let scaled = relu_f32(input).unwrap() * 2.0;

            assert_eq!(direct.to_bits(), scaled.to_bits());
        }
    }

    #[test]
    fn relu_precisions_agree_for_single_precision_inputs() {
        for step in -1000..=1000 {
            let input = step as f32 / 7.0;

            let single = relu_f32(input).unwrap();
            let double = relu_f64(f64::from(input)).unwrap();

            assert_eq!(f64::from(single).to_bits(), double.to_bits(),);
        }
    }

    // ============================================================
    // ReLU / Non-Finite Input Rejection
    // ============================================================

    #[test]
    fn relu_f64_rejects_nan() {
        assert!(matches!(
            relu_f64(f64::NAN),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Relu,
                index: None,
            })
        ));
    }

    #[test]
    fn relu_f64_rejects_positive_infinity() {
        assert!(matches!(
            relu_f64(f64::INFINITY),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Relu,
                index: None,
            })
        ));
    }

    #[test]
    fn relu_f64_rejects_negative_infinity() {
        assert!(matches!(
            relu_f64(f64::NEG_INFINITY),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Relu,
                index: None,
            })
        ));
    }

    #[test]
    fn relu_f32_rejects_nan() {
        assert!(matches!(
            relu_f32(f32::NAN),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Relu,
                index: None,
            })
        ));
    }

    #[test]
    fn relu_f32_rejects_positive_infinity() {
        assert!(matches!(
            relu_f32(f32::INFINITY),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Relu,
                index: None,
            })
        ));
    }

    #[test]
    fn relu_f32_rejects_negative_infinity() {
        assert!(matches!(
            relu_f32(f32::NEG_INFINITY),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Relu,
                index: None,
            })
        ));
    }

    #[test]
    fn relu_f64_rejects_distinct_nan_encodings() {
        let encodings = [
            0x7ff8_0000_0000_0001_u64,
            0x7ff0_0000_0000_0001_u64,
            0x7fff_ffff_ffff_ffff_u64,
            0xfff8_0000_0000_0001_u64,
            0xfff0_0000_0000_0001_u64,
        ];

        for bits in encodings {
            let value = f64::from_bits(bits);

            assert!(value.is_nan());
            assert!(relu_f64(value).is_err());
        }
    }

    #[test]
    fn relu_f32_rejects_distinct_nan_encodings() {
        let encodings = [
            0x7fc0_0001_u32,
            0x7f80_0001_u32,
            0x7fff_ffff_u32,
            0xffc0_0001_u32,
            0xff80_0001_u32,
        ];

        for bits in encodings {
            let value = f32::from_bits(bits);

            assert!(value.is_nan());
            assert!(relu_f32(value).is_err());
        }
    }

    // ============================================================
    // Floating-Point Encoding Boundaries
    // ============================================================

    #[test]
    fn f64_activations_support_sampled_finite_exponent_domains() {
        let mantissas = [0_u64, 1_u64, 1_u64 << 51, (1_u64 << 52) - 1];

        for exponent in 0_u64..2047 {
            for mantissa in mantissas {
                let positive_bits = (exponent << 52) | mantissa;

                let negative_bits = positive_bits | (1_u64 << 63);

                for bits in [positive_bits, negative_bits] {
                    let input = f64::from_bits(bits);

                    assert!(input.is_finite());

                    let sigmoid = sigmoid_f64(input).unwrap();
                    let relu = relu_f64(input).unwrap();

                    assert!(sigmoid.is_finite());
                    assert!((0.0..=1.0).contains(&sigmoid));

                    assert!(relu.is_finite());
                    assert!(relu >= 0.0);

                    let expected = if input > 0.0 { bits } else { 0 };

                    assert_eq!(relu.to_bits(), expected);
                }
            }
        }
    }

    #[test]
    fn f32_activations_support_sampled_finite_exponent_domains() {
        let mantissas = [0_u32, 1_u32, 1_u32 << 22, (1_u32 << 23) - 1];

        for exponent in 0_u32..255 {
            for mantissa in mantissas {
                let positive_bits = (exponent << 23) | mantissa;

                let negative_bits = positive_bits | (1_u32 << 31);

                for bits in [positive_bits, negative_bits] {
                    let input = f32::from_bits(bits);

                    assert!(input.is_finite());

                    let sigmoid = sigmoid_f32(input).unwrap();
                    let relu = relu_f32(input).unwrap();

                    assert!(sigmoid.is_finite());
                    assert!((0.0..=1.0).contains(&sigmoid));

                    assert!(relu.is_finite());
                    assert!(relu >= 0.0);

                    let expected = if input > 0.0 { bits } else { 0 };

                    assert_eq!(relu.to_bits(), expected);
                }
            }
        }
    }

    // ============================================================
    // Error Contract Integration
    // ============================================================

    #[test]
    fn sigmoid_errors_use_canonical_diagnostic_code() {
        let double = sigmoid_f64(f64::NAN).unwrap_err();
        let single = sigmoid_f32(f32::NAN).unwrap_err();

        assert_eq!(double.code(), crate::error::NONFINITE_COMPUTATION_CODE,);

        assert_eq!(single.code(), crate::error::NONFINITE_COMPUTATION_CODE,);
    }

    #[test]
    fn relu_errors_use_canonical_diagnostic_code() {
        let double = relu_f64(f64::NAN).unwrap_err();
        let single = relu_f32(f32::NAN).unwrap_err();

        assert_eq!(double.code(), crate::error::NONFINITE_COMPUTATION_CODE,);

        assert_eq!(single.code(), crate::error::NONFINITE_COMPUTATION_CODE,);
    }

    #[test]
    fn sigmoid_errors_have_numerical_category() {
        assert!(sigmoid_f64(f64::NAN).unwrap_err().is_numerical_error());

        assert!(sigmoid_f32(f32::NAN).unwrap_err().is_numerical_error());
    }

    #[test]
    fn relu_errors_have_numerical_category() {
        assert!(relu_f64(f64::NAN).unwrap_err().is_numerical_error());

        assert!(relu_f32(f32::NAN).unwrap_err().is_numerical_error());
    }

    #[test]
    fn sigmoid_errors_preserve_computation_stage() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = sigmoid_f64(value).unwrap_err();

            assert_eq!(
                error.computation_stage(),
                Some(ComputationStage::Sigmoid),
            );

            assert_eq!(error.numerical_index(), None);
        }
    }

    #[test]
    fn relu_errors_preserve_computation_stage() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let error = relu_f64(value).unwrap_err();

            assert_eq!(error.computation_stage(), Some(ComputationStage::Relu),);

            assert_eq!(error.numerical_index(), None);
        }
    }

    #[test]
    fn activation_errors_do_not_invent_parameter_metadata() {
        let errors = [
            sigmoid_f64(f64::NAN).unwrap_err(),
            sigmoid_f32(f32::NAN).unwrap_err(),
            relu_f64(f64::NAN).unwrap_err(),
            relu_f32(f32::NAN).unwrap_err(),
        ];

        for error in errors {
            assert_eq!(error.parameter(), None);
            assert_eq!(error.parameter_counts(), None);
            assert_eq!(error.experiment(), None);
            assert_eq!(error.representation(), None);
        }
    }

    #[test]
    fn activation_errors_support_question_mark_propagation() {
        fn operation(value: f32) -> InferenceResult<f32> {
            let hidden = relu_f32(value)?;

            sigmoid_f32(hidden)
        }

        assert!(matches!(
            operation(f32::NAN),
            Err(InferenceError::NonFiniteComputation {
                stage: ComputationStage::Relu,
                index: None,
            })
        ));
    }

    // ============================================================
    // Composed Mathematical Behavior
    // ============================================================

    #[test]
    fn relu_then_sigmoid_f64_maps_negative_input_to_half() {
        let hidden = relu_f64(-5.0).unwrap();
        let score = sigmoid_f64(hidden).unwrap();

        assert_eq!(score, 0.5);
    }

    #[test]
    fn relu_then_sigmoid_f32_maps_negative_input_to_half() {
        let hidden = relu_f32(-5.0).unwrap();
        let score = sigmoid_f32(hidden).unwrap();

        assert_eq!(score, 0.5);
    }

    #[test]
    fn relu_then_sigmoid_f64_preserves_positive_input() {
        let input = 3.0;

        let hidden = relu_f64(input).unwrap();
        let composed = sigmoid_f64(hidden).unwrap();
        let direct = sigmoid_f64(input).unwrap();

        assert_eq!(composed.to_bits(), direct.to_bits());
    }

    #[test]
    fn relu_then_sigmoid_f32_preserves_positive_input() {
        let input = 3.0;

        let hidden = relu_f32(input).unwrap();
        let composed = sigmoid_f32(hidden).unwrap();
        let direct = sigmoid_f32(input).unwrap();

        assert_eq!(composed.to_bits(), direct.to_bits());
    }

    #[test]
    fn synthetic_hidden_activations_match_analytical_fixture() {
        let logits = [-4.0_f32, 0.0, 2.0, -1.0, 3.0];

        let expected = [0.0_f32, 0.0, 2.0, 0.0, 3.0];

        for (input, expected) in logits.into_iter().zip(expected) {
            assert_eq!(relu_f32(input).unwrap(), expected);
        }
    }

    #[test]
    fn synthetic_neural_head_matches_analytical_fixture() {
        let first = relu_f32(-2.0).unwrap();
        let second = relu_f32(3.0).unwrap();

        let logit = first + second * 0.5 - 1.5;

        assert_eq!(logit, 0.0);
        assert_eq!(sigmoid_f32(logit).unwrap(), 0.5);
    }

    // ============================================================
    // Deterministic Execution
    // ============================================================

    #[test]
    fn sigmoid_f64_repeated_execution_is_bitwise_stable() {
        let input = -2.75;
        let expected = sigmoid_f64(input).unwrap().to_bits();

        for _ in 0..1000 {
            assert_eq!(sigmoid_f64(input).unwrap().to_bits(), expected,);
        }
    }

    #[test]
    fn sigmoid_f32_repeated_execution_is_bitwise_stable() {
        let input = -2.75;
        let expected = sigmoid_f32(input).unwrap().to_bits();

        for _ in 0..1000 {
            assert_eq!(sigmoid_f32(input).unwrap().to_bits(), expected,);
        }
    }

    #[test]
    fn relu_f64_repeated_execution_is_bitwise_stable() {
        let input = 2.75;
        let expected = relu_f64(input).unwrap().to_bits();

        for _ in 0..1000 {
            assert_eq!(relu_f64(input).unwrap().to_bits(), expected,);
        }
    }

    #[test]
    fn relu_f32_repeated_execution_is_bitwise_stable() {
        let input = 2.75;
        let expected = relu_f32(input).unwrap().to_bits();

        for _ in 0..1000 {
            assert_eq!(relu_f32(input).unwrap().to_bits(), expected,);
        }
    }

    #[test]
    fn independent_threads_produce_identical_activations() {
        fn fixture() -> (u64, u32, u64, u32) {
            (
                sigmoid_f64(-2.75).unwrap().to_bits(),
                sigmoid_f32(-2.75).unwrap().to_bits(),
                relu_f64(2.75).unwrap().to_bits(),
                relu_f32(2.75).unwrap().to_bits(),
            )
        }

        let expected = fixture();

        let handles: Vec<_> =
            (0..8).map(|_| std::thread::spawn(fixture)).collect();

        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected);
        }
    }
}
