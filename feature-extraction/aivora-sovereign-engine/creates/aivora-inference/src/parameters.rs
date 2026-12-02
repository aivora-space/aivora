//! Validated numerical parameters for native model inference.
//!
//! This module provides reusable numerical validation and parameter
//! storage infrastructure for the supported inference algorithms.
//!
//! # Responsibilities
//!
//! - Exact parameter cardinality validation.
//! - Finite floating-point parameter validation.
//! - Canonical handcrafted feature validation.
//! - Explicit double-to-single precision feature conversion.
//! - Immutable fixed-dimensional parameter storage.
//! - Bounded variable-dimensional parameter allocation.
//! - Checked resource-size calculations.
//! - Intermediate numerical computation validation.
//!
//! # Architectural Boundary
//!
//! This module does not implement mathematical model architectures,
//! model training, parameter fitting or artifact serialization.
//!
//! Model-specific constructors remain responsible for establishing
//! complete architectural invariants, including representation
//! identity, tensor dimensions and parameter-group compatibility.
//!
//! Fixed parameter containers establish numerical finiteness and
//! cardinality. They do not independently establish that their
//! dimensions belong to a particular canonical model architecture.
//!
//! # Numerical Contract
//!
//! Numerical parameters may contain arbitrary finite floating-point
//! values, including negative values, signed zero and subnormal
//! values.
//!
//! Canonical handcrafted features must belong to the inclusive
//! interval defined by the representation schema.
//!
//! Non-finite intermediate computations are rejected explicitly.
//!
//! # Runtime Characteristics
//!
//! Fixed-dimensional parameter containers require no heap allocation.
//!
//! Variable-dimensional parameter copying uses fallible allocation
//! after explicit resource-limit validation.
//!
//! Model-specific constructors should perform parameter validation
//! once, allowing immutable validated parameters to be reused across
//! multiple predictions.

use std::fmt;

use crate::error::{
    ComputationStage, InferenceError, InferenceResult, ParameterKind,
    ResourceKind,
};

use crate::schema::{
    F32_BYTES, F64_BYTES, FEATURE_MAX_VALUE, FEATURE_MIN_VALUE, ParameterSpec,
    RepresentationKind,
};

// ================================================================
// Checked Resource Arithmetic
// ================================================================

/// Calculates the sum of two resource quantities.
///
/// # Errors
///
/// Returns [`InferenceError::SizeOverflow`] if the result cannot
/// be represented by `usize`.
///
/// # Examples
///
/// ```
/// use aivora_inference::error::ResourceKind;
/// use aivora_inference::parameters::checked_resource_add;
///
/// assert_eq!(
///     checked_resource_add(
///         ResourceKind::ParameterBytes,
///         88,
///         8,
///     ).unwrap(),
///     96,
/// );
/// ```
#[inline]
pub fn checked_resource_add(
    resource: ResourceKind,
    first: usize,
    second: usize,
) -> InferenceResult<usize> {
    first
        .checked_add(second)
        .ok_or(InferenceError::SizeOverflow { resource })
}

/// Calculates the product of two resource quantities.
///
/// # Errors
///
/// Returns [`InferenceError::SizeOverflow`] if the result cannot
/// be represented by `usize`.
#[inline]
pub fn checked_resource_mul(
    resource: ResourceKind,
    first: usize,
    second: usize,
) -> InferenceResult<usize> {
    first
        .checked_mul(second)
        .ok_or(InferenceError::SizeOverflow { resource })
}

/// Validates a resource requirement against an inclusive limit.
///
/// A requirement equal to the maximum is accepted.
///
/// This function validates a logical quantity. It does not measure
/// actual process memory consumption or allocator overhead.
///
/// # Errors
///
/// Returns [`InferenceError::ResourceLimit`] when the requested
/// quantity exceeds the supplied maximum.
#[inline]
pub fn validate_resource_limit(
    resource: ResourceKind,
    actual: usize,
    maximum: usize,
) -> InferenceResult<()> {
    if actual > maximum {
        return Err(InferenceError::ResourceLimit {
            resource,
            maximum,
            actual,
        });
    }

    Ok(())
}

/// Calculates the raw numerical payload size of `f32` parameters.
///
/// The returned size excludes metadata, alignment and allocator
/// overhead.
///
/// # Errors
///
/// Returns [`InferenceError::SizeOverflow`] if the byte count
/// cannot be represented by `usize`.
#[inline]
pub fn parameter_bytes_f32(count: usize) -> InferenceResult<usize> {
    checked_resource_mul(ResourceKind::ParameterBytes, count, F32_BYTES)
}

/// Calculates the raw numerical payload size of `f64` parameters.
///
/// The returned size excludes metadata, alignment and allocator
/// overhead.
///
/// # Errors
///
/// Returns [`InferenceError::SizeOverflow`] if the byte count
/// cannot be represented by `usize`.
#[inline]
pub fn parameter_bytes_f64(count: usize) -> InferenceResult<usize> {
    checked_resource_mul(ResourceKind::ParameterBytes, count, F64_BYTES)
}

// ================================================================
// Parameter Cardinality
// ================================================================

/// Validates the exact number of numerical parameters.
///
/// Zero-length parameter collections are accepted when the expected
/// cardinality is zero.
///
/// Model-specific constructors are responsible for rejecting empty
/// parameter groups when required by their architecture.
///
/// # Errors
///
/// Returns [`InferenceError::InvalidParameterCount`] when the
/// supplied cardinality differs from the expected cardinality.
#[inline]
pub fn validate_parameter_count(
    parameter: ParameterKind,
    expected: usize,
    actual: usize,
) -> InferenceResult<()> {
    if expected != actual {
        return Err(InferenceError::InvalidParameterCount {
            parameter,
            expected,
            actual,
        });
    }

    Ok(())
}

/// Validates the exact number of numerical model inputs.
///
/// The expected dimension is supplied by the consuming model.
///
/// This function does not establish that the expected dimension
/// belongs to the canonical representation architecture. Model
/// constructors must obtain their dimensions from the canonical
/// schema.
///
/// # Errors
///
/// Returns [`InferenceError::InvalidInputCount`] when the supplied
/// cardinality differs from the expected cardinality.
#[inline]
pub fn validate_input_count(
    representation: RepresentationKind,
    expected: usize,
    actual: usize,
) -> InferenceResult<()> {
    if expected != actual {
        return Err(InferenceError::InvalidInputCount {
            representation,
            expected,
            actual,
        });
    }

    Ok(())
}

// ================================================================
// Scalar Parameter Validation
// ================================================================

/// Validates a single-precision numerical parameter.
///
/// Finite values are returned without numerical modification.
///
/// # Errors
///
/// Returns [`InferenceError::NonFiniteParameter`] if the value
/// is NaN or infinite.
#[inline]
pub fn validate_parameter_f32(
    parameter: ParameterKind,
    index: usize,
    value: f32,
) -> InferenceResult<f32> {
    if !value.is_finite() {
        return Err(InferenceError::NonFiniteParameter { parameter, index });
    }

    Ok(value)
}

/// Validates a double-precision numerical parameter.
///
/// Finite values are returned without numerical modification.
///
/// # Errors
///
/// Returns [`InferenceError::NonFiniteParameter`] if the value
/// is NaN or infinite.
#[inline]
pub fn validate_parameter_f64(
    parameter: ParameterKind,
    index: usize,
    value: f64,
) -> InferenceResult<f64> {
    if !value.is_finite() {
        return Err(InferenceError::NonFiniteParameter { parameter, index });
    }

    Ok(value)
}

// ================================================================
// Parameter Collection Validation
// ================================================================

/// Validates every value in a single-precision parameter collection.
///
/// Validation proceeds in ascending numerical index order.
///
/// No allocation or numerical transformation is performed.
///
/// # Errors
///
/// Returns [`InferenceError::NonFiniteParameter`] for the first
/// non-finite value encountered.
pub fn validate_finite_parameters_f32(
    parameter: ParameterKind,
    values: &[f32],
) -> InferenceResult<()> {
    for (index, &value) in values.iter().enumerate() {
        validate_parameter_f32(parameter, index, value)?;
    }

    Ok(())
}

/// Validates every value in a double-precision parameter collection.
///
/// Validation proceeds in ascending numerical index order.
///
/// No allocation or numerical transformation is performed.
///
/// # Errors
///
/// Returns [`InferenceError::NonFiniteParameter`] for the first
/// non-finite value encountered.
pub fn validate_finite_parameters_f64(
    parameter: ParameterKind,
    values: &[f64],
) -> InferenceResult<()> {
    for (index, &value) in values.iter().enumerate() {
        validate_parameter_f64(parameter, index, value)?;
    }

    Ok(())
}

/// Validates the cardinality and finiteness of `f32` parameters.
///
/// Cardinality is validated before numerical values.
///
/// # Errors
///
/// Returns the first parameter-count or numerical validation
/// failure encountered.
pub fn validate_parameters_f32(
    parameter: ParameterKind,
    expected: usize,
    values: &[f32],
) -> InferenceResult<()> {
    validate_parameter_count(parameter, expected, values.len())?;

    validate_finite_parameters_f32(parameter, values)
}

/// Validates the cardinality and finiteness of `f64` parameters.
///
/// Cardinality is validated before numerical values.
///
/// # Errors
///
/// Returns the first parameter-count or numerical validation
/// failure encountered.
pub fn validate_parameters_f64(
    parameter: ParameterKind,
    expected: usize,
    values: &[f64],
) -> InferenceResult<()> {
    validate_parameter_count(parameter, expected, values.len())?;

    validate_finite_parameters_f64(parameter, values)
}

/// Validates a parameter collection's shape and cardinality.
///
/// The supplied dimensions must match the canonical tensor
/// specification before the numerical element count is checked.
///
/// This function does not validate floating-point values or their
/// precision.
///
/// # Errors
///
/// Returns the first tensor-dimension or parameter-count error.
pub fn validate_parameter_shape(
    specification: &ParameterSpec,
    dimensions: &[usize],
    count: usize,
) -> InferenceResult<()> {
    specification.validate_dimensions(dimensions)?;

    specification.validate_count(count)
}

// ================================================================
// Fixed-Dimensional Parameter Containers
// ================================================================

// Both containers use the same invariant and access contract.
//
// Separate concrete floating-point types preserve native precision
// and avoid exposing an unrestricted numerical trait to consumers.

macro_rules! define_fixed_parameters {
    (
        $name:ident,
        $value:ty,
        $validate_values:ident,
        $validate_collection:ident,
        $bytes:ident,
        $documentation:literal
    ) => {
        #[doc = $documentation]
        ///
        /// Construction validates every numerical value.
        ///
        /// The parameter identity supplied during construction is
        /// used for diagnostics and is not stored in the container.
        ///
        /// Model-specific constructors remain responsible for
        /// associating this storage with the correct tensor shape,
        /// parameter identity and experimental architecture.
        ///
        /// Mutable access to the internal numerical array is not
        /// exposed.
        ///
        /// Debug formatting reports cardinality and payload size
        /// without exposing numerical parameter contents.
        #[repr(transparent)]
        #[derive(Clone, PartialEq)]
        pub struct $name<const N: usize> {
            values: [$value; N],
        }

        impl<const N: usize> $name<N> {
            /// Constructs a validated owned parameter array.
            ///
            /// # Errors
            ///
            /// Returns a non-finite parameter error if any value
            /// is NaN or infinite.
            pub fn try_new(
                parameter: ParameterKind,
                values: [$value; N],
            ) -> InferenceResult<Self> {
                $validate_values(parameter, &values)?;

                Ok(Self { values })
            }

            /// Copies and validates a borrowed parameter slice.
            ///
            /// The slice must contain exactly `N` values.
            ///
            /// # Errors
            ///
            /// Returns a parameter-count or non-finite parameter
            /// error.
            pub fn try_from_slice(
                parameter: ParameterKind,
                values: &[$value],
            ) -> InferenceResult<Self> {
                let array: &[$value; N] = values.try_into().map_err(|_| {
                    InferenceError::InvalidParameterCount {
                        parameter,
                        expected: N,
                        actual: values.len(),
                    }
                })?;

                Self::try_new(parameter, *array)
            }

            /// Constructs a parameter array containing positive zero.
            ///
            /// Zero is a valid finite numerical parameter.
            ///
            /// This constructor does not imply that the resulting
            /// collection represents a trained model.
            #[must_use]
            pub const fn zeros() -> Self {
                Self { values: [0.0; N] }
            }

            /// Returns the number of numerical parameters.
            #[must_use]
            pub const fn len(&self) -> usize {
                N
            }

            /// Returns whether the parameter collection is empty.
            #[must_use]
            pub const fn is_empty(&self) -> bool {
                N == 0
            }

            /// Borrows the complete numerical parameter array.
            #[must_use]
            pub const fn as_array(&self) -> &[$value; N] {
                &self.values
            }

            /// Borrows the numerical parameters as a slice.
            #[must_use]
            pub fn as_slice(&self) -> &[$value] {
                &self.values
            }

            /// Consumes the container and returns its owned array.
            #[must_use]
            pub fn into_array(self) -> [$value; N] {
                self.values
            }

            /// Returns a numerical parameter at the supplied index.
            ///
            /// Returns `None` when the index is outside the array.
            #[must_use]
            pub fn get(&self, index: usize) -> Option<$value> {
                self.values.get(index).copied()
            }

            /// Iterates over the numerical parameters.
            ///
            /// Iteration preserves the original parameter ordering.
            pub fn iter(&self) -> std::slice::Iter<'_, $value> {
                self.values.iter()
            }

            /// Returns the raw numerical payload size.
            ///
            /// # Errors
            ///
            /// Returns a size-overflow error if the byte count
            /// cannot be represented by `usize`.
            pub fn payload_bytes(&self) -> InferenceResult<usize> {
                $bytes(N)
            }

            /// Revalidates the container using a diagnostic identity.
            ///
            /// Normally this is unnecessary because construction
            /// establishes immutable numerical invariants.
            ///
            /// # Errors
            ///
            /// Returns a parameter validation error if the
            /// numerical invariant does not hold.
            pub fn validate(
                &self,
                parameter: ParameterKind,
            ) -> InferenceResult<()> {
                $validate_collection(parameter, N, &self.values)
            }
        }

        impl<const N: usize> AsRef<[$value]> for $name<N> {
            fn as_ref(&self) -> &[$value] {
                self.as_slice()
            }
        }

        impl<const N: usize> IntoIterator for $name<N> {
            type Item = $value;

            type IntoIter = std::array::IntoIter<$value, N>;

            fn into_iter(self) -> Self::IntoIter {
                self.values.into_iter()
            }
        }

        impl<'a, const N: usize> IntoIterator for &'a $name<N> {
            type Item = &'a $value;

            type IntoIter = std::slice::Iter<'a, $value>;

            fn into_iter(self) -> Self::IntoIter {
                self.iter()
            }
        }

        impl<const N: usize> fmt::Debug for $name<N> {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("count", &N)
                    .field("payload_bytes", &size_of::<[$value; N]>())
                    .finish_non_exhaustive()
            }
        }
    };
}

define_fixed_parameters!(
    FixedParametersF32,
    f32,
    validate_finite_parameters_f32,
    validate_parameters_f32,
    parameter_bytes_f32,
    "Immutable fixed-dimensional single-precision parameters."
);

define_fixed_parameters!(
    FixedParametersF64,
    f64,
    validate_finite_parameters_f64,
    validate_parameters_f64,
    parameter_bytes_f64,
    "Immutable fixed-dimensional double-precision parameters."
);

// ================================================================
// Bounded Variable-Dimensional Parameter Copying
// ================================================================

/// Copies a validated single-precision parameter collection.
///
/// The caller supplies a maximum permitted numerical element count.
///
/// Validation order is:
///
/// 1. Resource element-count limit.
/// 2. Checked numerical payload-size calculation.
/// 3. Numerical finiteness.
/// 4. Fallible allocation.
/// 5. Numerical copying.
///
/// The returned vector is independent of the original input.
///
/// The caller remains responsible for preserving parameter
/// immutability after construction.
///
/// # Errors
///
/// Returns a resource-limit, size-overflow, non-finite parameter
/// or allocation error.
pub fn copy_parameters_f32(
    parameter: ParameterKind,
    values: &[f32],
    maximum: usize,
) -> InferenceResult<Vec<f32>> {
    validate_resource_limit(
        ResourceKind::ParameterCount,
        values.len(),
        maximum,
    )?;

    parameter_bytes_f32(values.len())?;

    validate_finite_parameters_f32(parameter, values)?;

    let mut output = Vec::new();

    output.try_reserve_exact(values.len())?;

    output.extend_from_slice(values);

    Ok(output)
}

/// Copies a validated double-precision parameter collection.
///
/// The caller supplies a maximum permitted numerical element count.
///
/// Validation occurs before allocation.
///
/// The caller remains responsible for preserving parameter
/// immutability after construction.
///
/// # Errors
///
/// Returns a resource-limit, size-overflow, non-finite parameter
/// or allocation error.
pub fn copy_parameters_f64(
    parameter: ParameterKind,
    values: &[f64],
    maximum: usize,
) -> InferenceResult<Vec<f64>> {
    validate_resource_limit(
        ResourceKind::ParameterCount,
        values.len(),
        maximum,
    )?;

    parameter_bytes_f64(values.len())?;

    validate_finite_parameters_f64(parameter, values)?;

    let mut output = Vec::new();

    output.try_reserve_exact(values.len())?;

    output.extend_from_slice(values);

    Ok(output)
}

// ================================================================
// Canonical Handcrafted Feature Validation
// ================================================================

/// Validates an individual canonical handcrafted feature.
///
/// The value must be finite and belong to the inclusive canonical
/// feature interval.
///
/// Valid numerical values are returned without modification.
///
/// Signed zero is accepted and preserved.
///
/// # Errors
///
/// Returns [`InferenceError::NonFiniteInput`] for NaN or infinity.
///
/// Returns [`InferenceError::InvalidInputValue`] when a finite
/// value lies outside the canonical feature domain.
#[inline]
pub fn validate_feature_f64(index: usize, value: f64) -> InferenceResult<f64> {
    if !value.is_finite() {
        return Err(InferenceError::NonFiniteInput { index });
    }

    if !(FEATURE_MIN_VALUE..=FEATURE_MAX_VALUE).contains(&value) {
        return Err(InferenceError::InvalidInputValue { index });
    }

    Ok(value)
}

/// Validates every value in a canonical handcrafted feature vector.
///
/// This function validates numerical values only. It does not
/// establish representation identity or vector dimensionality.
///
/// Validation proceeds in ascending index order.
///
/// # Errors
///
/// Returns the first non-finite or out-of-domain input error.
pub fn validate_features_f64(values: &[f64]) -> InferenceResult<()> {
    for (index, &value) in values.iter().enumerate() {
        validate_feature_f64(index, value)?;
    }

    Ok(())
}

/// Validates handcrafted input cardinality and numerical values.
///
/// The expected dimension must originate from the consuming model's
/// canonical representation contract.
///
/// This function does not independently resolve the representation
/// or determine whether its route is enabled.
///
/// # Errors
///
/// Returns the first input-count or numerical validation error.
pub fn validate_feature_input(
    representation: RepresentationKind,
    expected: usize,
    values: &[f64],
) -> InferenceResult<()> {
    validate_input_count(representation, expected, values.len())?;

    validate_features_f64(values)
}

// ================================================================
// Canonical Feature Precision Conversion
// ================================================================

/// Validates and converts a handcrafted feature to `f32`.
///
/// Validation is performed before precision conversion.
///
/// This preserves the canonical `f64` feature domain and prevents
/// an invalid source value from becoming valid through rounding.
///
/// Conversion follows Rust's native floating-point cast semantics.
///
/// Small positive values may round to zero. Negative zero remains
/// negative zero.
///
/// # Errors
///
/// Returns a non-finite input or out-of-domain input error when
/// validation fails.
///
/// Returns a numerical computation error if the converted value
/// is not finite.
///
/// # Examples
///
/// ```
/// use aivora_inference::parameters::convert_feature_f32;
///
/// assert_eq!(convert_feature_f32(0, 0.5).unwrap(), 0.5_f32);
/// assert!(convert_feature_f32(0, 1.1).is_err());
/// ```
#[inline]
pub fn convert_feature_f32(index: usize, value: f64) -> InferenceResult<f32> {
    let value = validate_feature_f64(index, value)?;

    let converted = value as f32;

    validate_computation_f32(
        ComputationStage::InputConversion,
        Some(index),
        converted,
    )
}

/// Converts a fixed-dimensional handcrafted feature array to `f32`.
///
/// Values are validated and converted in ascending numerical order.
///
/// The conversion requires no heap allocation.
///
/// This function does not establish the semantic identity of the
/// original feature array.
///
/// # Errors
///
/// Returns the first invalid numerical input or conversion error.
pub fn convert_features_f32<const N: usize>(
    values: &[f64; N],
) -> InferenceResult<[f32; N]> {
    let mut output = [0.0_f32; N];

    for (index, (&input, target)) in
        values.iter().zip(output.iter_mut()).enumerate()
    {
        *target = convert_feature_f32(index, input)?;
    }

    Ok(output)
}

/// Converts a borrowed feature slice into a fixed `f32` array.
///
/// The input slice must contain exactly `N` values.
///
/// The caller must associate `N` with the required canonical model
/// input dimension.
///
/// No heap allocation is required.
///
/// # Errors
///
/// Returns an input-count error or the first numerical validation
/// failure.
pub fn convert_feature_slice_f32<const N: usize>(
    representation: RepresentationKind,
    values: &[f64],
) -> InferenceResult<[f32; N]> {
    let array: &[f64; N] =
        values
            .try_into()
            .map_err(|_| InferenceError::InvalidInputCount {
                representation,
                expected: N,
                actual: values.len(),
            })?;

    convert_features_f32(array)
}

// ================================================================
// Intermediate Numerical Computation Validation
// ================================================================

/// Validates a single-precision intermediate computation.
///
/// Finite numerical results are returned without modification.
///
/// The stage and optional index identify the mathematical
/// operation responsible for an invalid result.
///
/// # Errors
///
/// Returns [`InferenceError::NonFiniteComputation`] when the
/// result is NaN or infinite.
#[inline]
pub fn validate_computation_f32(
    stage: ComputationStage,
    index: Option<usize>,
    value: f32,
) -> InferenceResult<f32> {
    if !value.is_finite() {
        return Err(InferenceError::NonFiniteComputation { stage, index });
    }

    Ok(value)
}

/// Validates a double-precision intermediate computation.
///
/// Finite numerical results are returned without modification.
///
/// # Errors
///
/// Returns [`InferenceError::NonFiniteComputation`] when the
/// result is NaN or infinite.
#[inline]
pub fn validate_computation_f64(
    stage: ComputationStage,
    index: Option<usize>,
    value: f64,
) -> InferenceResult<f64> {
    if !value.is_finite() {
        return Err(InferenceError::NonFiniteComputation { stage, index });
    }

    Ok(value)
}

/// Validates every single-precision intermediate result.
///
/// Validation proceeds in ascending index order.
///
/// # Errors
///
/// Returns a non-finite computation error for the first invalid
/// value encountered.
pub fn validate_computations_f32(
    stage: ComputationStage,
    values: &[f32],
) -> InferenceResult<()> {
    for (index, &value) in values.iter().enumerate() {
        validate_computation_f32(stage, Some(index), value)?;
    }

    Ok(())
}

/// Validates every double-precision intermediate result.
///
/// Validation proceeds in ascending index order.
///
/// # Errors
///
/// Returns a non-finite computation error for the first invalid
/// value encountered.
pub fn validate_computations_f64(
    stage: ComputationStage,
    values: &[f64],
) -> InferenceResult<()> {
    for (index, &value) in values.iter().enumerate() {
        validate_computation_f64(stage, Some(index), value)?;
    }

    Ok(())
}

// ================================================================
// Tests
// ================================================================

#[cfg(test)]
mod tests {
    use super::*;

    use crate::schema::{
        ExperimentId, experiment_parameter_spec, experiment_schemas,
    };

    const PARAMETER_F32: ParameterKind = ParameterKind::MlpFirstWeights;

    const PARAMETER_F64: ParameterKind = ParameterKind::LogisticWeights;

    // ============================================================
    // Checked Resource Arithmetic
    // ============================================================

    #[test]
    fn checked_add_returns_exact_result() {
        assert_eq!(
            checked_resource_add(ResourceKind::ParameterBytes, 88, 8,).unwrap(),
            96,
        );
    }

    #[test]
    fn checked_add_supports_zero() {
        assert_eq!(
            checked_resource_add(ResourceKind::ParameterCount, 0, 0,).unwrap(),
            0,
        );
    }

    #[test]
    fn checked_add_supports_maximum_integer() {
        assert_eq!(
            checked_resource_add(
                ResourceKind::ParameterBytes,
                usize::MAX - 1,
                1,
            )
            .unwrap(),
            usize::MAX,
        );
    }

    #[test]
    fn checked_add_rejects_overflow() {
        assert!(matches!(
            checked_resource_add(ResourceKind::ParameterBytes, usize::MAX, 1,),
            Err(InferenceError::SizeOverflow {
                resource: ResourceKind::ParameterBytes,
            })
        ));
    }

    #[test]
    fn checked_mul_returns_exact_result() {
        assert_eq!(
            checked_resource_mul(ResourceKind::TensorElements, 16, 22,)
                .unwrap(),
            352,
        );
    }

    #[test]
    fn checked_mul_supports_zero() {
        assert_eq!(
            checked_resource_mul(ResourceKind::ParameterCount, usize::MAX, 0,)
                .unwrap(),
            0,
        );
    }

    #[test]
    fn checked_mul_supports_maximum_integer() {
        assert_eq!(
            checked_resource_mul(ResourceKind::ParameterBytes, usize::MAX, 1,)
                .unwrap(),
            usize::MAX,
        );
    }

    #[test]
    fn checked_mul_rejects_overflow() {
        assert!(matches!(
            checked_resource_mul(ResourceKind::TensorElements, usize::MAX, 2,),
            Err(InferenceError::SizeOverflow {
                resource: ResourceKind::TensorElements,
            })
        ));
    }

    #[test]
    fn resource_limit_accepts_values_below_maximum() {
        assert!(
            validate_resource_limit(ResourceKind::ArtifactBytes, 99, 100,)
                .is_ok()
        );
    }

    #[test]
    fn resource_limit_accepts_exact_maximum() {
        assert!(
            validate_resource_limit(ResourceKind::ArtifactBytes, 100, 100,)
                .is_ok()
        );
    }

    #[test]
    fn zero_resource_limit_accepts_zero() {
        assert!(
            validate_resource_limit(ResourceKind::ParameterCount, 0, 0,)
                .is_ok()
        );
    }

    #[test]
    fn resource_limit_rejects_excess() {
        assert!(matches!(
            validate_resource_limit(ResourceKind::ArtifactBytes, 101, 100,),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::ArtifactBytes,
                maximum: 100,
                actual: 101,
            })
        ));
    }

    #[test]
    fn resource_limit_supports_maximum_integer() {
        assert!(
            validate_resource_limit(
                ResourceKind::WorkingMemory,
                usize::MAX,
                usize::MAX,
            )
            .is_ok()
        );
    }

    #[test]
    fn f32_payload_sizes_match_ieee754() {
        for count in 0..=4096 {
            assert_eq!(parameter_bytes_f32(count).unwrap(), count * 4,);
        }
    }

    #[test]
    fn f64_payload_sizes_match_ieee754() {
        for count in 0..=4096 {
            assert_eq!(parameter_bytes_f64(count).unwrap(), count * 8,);
        }
    }

    #[test]
    fn f32_payload_rejects_overflow() {
        assert!(matches!(
            parameter_bytes_f32(usize::MAX),
            Err(InferenceError::SizeOverflow {
                resource: ResourceKind::ParameterBytes,
            })
        ));
    }

    #[test]
    fn f64_payload_rejects_overflow() {
        assert!(matches!(
            parameter_bytes_f64(usize::MAX),
            Err(InferenceError::SizeOverflow {
                resource: ResourceKind::ParameterBytes,
            })
        ));
    }

    #[test]
    fn payload_functions_accept_largest_valid_count() {
        let single = usize::MAX / 4;
        let double = usize::MAX / 8;

        assert_eq!(parameter_bytes_f32(single).unwrap(), single * 4,);

        assert_eq!(parameter_bytes_f64(double).unwrap(), double * 8,);

        assert!(parameter_bytes_f32(single + 1).is_err());
        assert!(parameter_bytes_f64(double + 1).is_err());
    }

    // ============================================================
    // Cardinality Validation
    // ============================================================

    #[test]
    fn parameter_count_accepts_exact_cardinality() {
        assert!(validate_parameter_count(PARAMETER_F64, 11, 11,).is_ok());
    }

    #[test]
    fn parameter_count_rejects_short_cardinality() {
        assert!(matches!(
            validate_parameter_count(PARAMETER_F64, 11, 10,),
            Err(InferenceError::InvalidParameterCount {
                parameter: ParameterKind::LogisticWeights,
                expected: 11,
                actual: 10,
            })
        ));
    }

    #[test]
    fn parameter_count_rejects_long_cardinality() {
        assert!(validate_parameter_count(PARAMETER_F64, 11, 12,).is_err());
    }

    #[test]
    fn parameter_count_accepts_empty_collection() {
        assert!(validate_parameter_count(PARAMETER_F64, 0, 0,).is_ok());
    }

    #[test]
    fn parameter_count_preserves_maximum_integer() {
        let error = validate_parameter_count(PARAMETER_F64, 11, usize::MAX)
            .unwrap_err();

        assert_eq!(error.parameter_counts(), Some((11, usize::MAX)),);
    }

    #[test]
    fn input_count_accepts_exact_cardinality() {
        assert!(
            validate_input_count(RepresentationKind::Lexical, 11, 11,).is_ok()
        );
    }

    #[test]
    fn input_count_rejects_short_cardinality() {
        assert!(matches!(
            validate_input_count(RepresentationKind::Hybrid, 22, 11,),
            Err(InferenceError::InvalidInputCount {
                representation: RepresentationKind::Hybrid,
                expected: 22,
                actual: 11,
            })
        ));
    }

    #[test]
    fn input_count_preserves_structural_identity() {
        let error =
            validate_input_count(RepresentationKind::Structural, 11, 10)
                .unwrap_err();

        assert_eq!(
            error.representation(),
            Some(RepresentationKind::Structural),
        );

        assert_eq!(error.input_counts(), Some((11, 10)),);
    }

    // ============================================================
    // Scalar Numerical Parameters
    // ============================================================

    #[test]
    fn f32_parameters_preserve_finite_values_bitwise() {
        let fixtures = [
            f32::MIN,
            -100.0,
            -1.0,
            -f32::MIN_POSITIVE,
            -f32::from_bits(1),
            -0.0,
            0.0,
            f32::from_bits(1),
            f32::MIN_POSITIVE,
            1.0,
            100.0,
            f32::MAX,
        ];

        for (index, value) in fixtures.into_iter().enumerate() {
            let actual =
                validate_parameter_f32(PARAMETER_F32, index, value).unwrap();

            assert_eq!(actual.to_bits(), value.to_bits(),);
        }
    }

    #[test]
    fn f64_parameters_preserve_finite_values_bitwise() {
        let fixtures = [
            f64::MIN,
            -100.0,
            -1.0,
            -f64::MIN_POSITIVE,
            -f64::from_bits(1),
            -0.0,
            0.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            1.0,
            100.0,
            f64::MAX,
        ];

        for (index, value) in fixtures.into_iter().enumerate() {
            let actual =
                validate_parameter_f64(PARAMETER_F64, index, value).unwrap();

            assert_eq!(actual.to_bits(), value.to_bits(),);
        }
    }

    #[test]
    fn f32_parameters_reject_all_nonfinite_categories() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                validate_parameter_f32(PARAMETER_F32, 7, value,),
                Err(InferenceError::NonFiniteParameter {
                    parameter: ParameterKind::MlpFirstWeights,
                    index: 7,
                })
            ));
        }
    }

    #[test]
    fn f64_parameters_reject_all_nonfinite_categories() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                validate_parameter_f64(PARAMETER_F64, 7, value,),
                Err(InferenceError::NonFiniteParameter {
                    parameter: ParameterKind::LogisticWeights,
                    index: 7,
                })
            ));
        }
    }

    #[test]
    fn f32_parameter_validation_rejects_distinct_nan_encodings() {
        let encodings = [
            0x7fc0_0001_u32,
            0x7f80_0001_u32,
            0x7fff_ffff_u32,
            0xffc0_0001_u32,
        ];

        for bits in encodings {
            assert!(
                validate_parameter_f32(PARAMETER_F32, 0, f32::from_bits(bits),)
                    .is_err()
            );
        }
    }

    #[test]
    fn f64_parameter_validation_rejects_distinct_nan_encodings() {
        let encodings = [
            0x7ff8_0000_0000_0001_u64,
            0x7ff0_0000_0000_0001_u64,
            0x7fff_ffff_ffff_ffff_u64,
            0xfff8_0000_0000_0001_u64,
        ];

        for bits in encodings {
            assert!(
                validate_parameter_f64(PARAMETER_F64, 0, f64::from_bits(bits),)
                    .is_err()
            );
        }
    }

    // ============================================================
    // Parameter Collection Validation
    // ============================================================

    #[test]
    fn f32_parameter_collection_accepts_finite_values() {
        assert!(
            validate_finite_parameters_f32(PARAMETER_F32, &[-2.0, 0.0, 3.0],)
                .is_ok()
        );
    }

    #[test]
    fn f64_parameter_collection_accepts_finite_values() {
        assert!(
            validate_finite_parameters_f64(PARAMETER_F64, &[-2.0, 0.0, 3.0],)
                .is_ok()
        );
    }

    #[test]
    fn empty_parameter_collections_are_finite() {
        assert!(validate_finite_parameters_f32(PARAMETER_F32, &[],).is_ok());

        assert!(validate_finite_parameters_f64(PARAMETER_F64, &[],).is_ok());
    }

    #[test]
    fn f32_collection_reports_first_invalid_position() {
        let values = [0.0, f32::NAN, f32::INFINITY];

        let error =
            validate_finite_parameters_f32(PARAMETER_F32, &values).unwrap_err();

        assert_eq!(error.numerical_index(), Some(1));
        assert_eq!(error.parameter(), Some(PARAMETER_F32));
    }

    #[test]
    fn f64_collection_reports_first_invalid_position() {
        let values = [0.0, f64::NAN, f64::INFINITY];

        let error =
            validate_finite_parameters_f64(PARAMETER_F64, &values).unwrap_err();

        assert_eq!(error.numerical_index(), Some(1));
        assert_eq!(error.parameter(), Some(PARAMETER_F64));
    }

    #[test]
    fn f32_count_validation_precedes_value_validation() {
        assert!(matches!(
            validate_parameters_f32(PARAMETER_F32, 2, &[f32::NAN],),
            Err(InferenceError::InvalidParameterCount { .. })
        ));
    }

    #[test]
    fn f64_count_validation_precedes_value_validation() {
        assert!(matches!(
            validate_parameters_f64(PARAMETER_F64, 2, &[f64::NAN],),
            Err(InferenceError::InvalidParameterCount { .. })
        ));
    }

    #[test]
    fn f32_collection_rejects_invalid_value_at_every_position() {
        for index in 0..32 {
            let mut values = [0.0_f32; 32];

            values[index] = f32::NAN;

            let error = validate_parameters_f32(PARAMETER_F32, 32, &values)
                .unwrap_err();

            assert_eq!(error.numerical_index(), Some(index),);
        }
    }

    #[test]
    fn f64_collection_rejects_invalid_value_at_every_position() {
        for index in 0..32 {
            let mut values = [0.0_f64; 32];

            values[index] = f64::NAN;

            let error = validate_parameters_f64(PARAMETER_F64, 32, &values)
                .unwrap_err();

            assert_eq!(error.numerical_index(), Some(index),);
        }
    }

    // ============================================================
    // Canonical Tensor Shape Validation
    // ============================================================

    #[test]
    fn every_fixed_parameter_accepts_canonical_shape() {
        for schema in experiment_schemas() {
            for specification in schema.parameters() {
                let shape = specification.shape();

                assert!(
                    validate_parameter_shape(
                        &specification,
                        shape.dimensions(),
                        shape.element_count(),
                    )
                    .is_ok()
                );
            }
        }
    }

    #[test]
    fn every_fixed_parameter_rejects_wrong_element_count() {
        for schema in experiment_schemas() {
            for specification in schema.parameters() {
                let shape = specification.shape();

                assert!(matches!(
                    validate_parameter_shape(
                        &specification,
                        shape.dimensions(),
                        shape.element_count() + 1,
                    ),
                    Err(InferenceError::InvalidParameterCount { .. })
                ));
            }
        }
    }

    #[test]
    fn shape_validation_precedes_cardinality_validation() {
        let specification = experiment_parameter_spec(
            ExperimentId::E09,
            ParameterKind::MlpFirstWeights,
        )
        .unwrap();

        assert!(matches!(
            validate_parameter_shape(&specification, &[22, 16], 0,),
            Err(InferenceError::InvalidTensorDimension {
                axis: 0,
                expected: 16,
                actual: 22,
                ..
            })
        ));
    }

    #[test]
    fn tensor_shape_rejects_same_count_with_wrong_dimensions() {
        let specification = experiment_parameter_spec(
            ExperimentId::E10,
            ParameterKind::CnnConvolutionWeights,
        )
        .unwrap();

        assert!(
            validate_parameter_shape(&specification, &[16, 32, 3], 1536,)
                .is_err()
        );
    }

    #[test]
    fn scalar_shape_accepts_empty_dimension_sequence() {
        let specification = experiment_parameter_spec(
            ExperimentId::E01,
            ParameterKind::LogisticBias,
        )
        .unwrap();

        assert!(validate_parameter_shape(&specification, &[], 1,).is_ok());
    }

    #[test]
    fn scalar_shape_rejects_vector_representation() {
        let specification = experiment_parameter_spec(
            ExperimentId::E01,
            ParameterKind::LogisticBias,
        )
        .unwrap();

        assert!(validate_parameter_shape(&specification, &[1], 1,).is_err());
    }

    // ============================================================
    // Fixed Single-Precision Parameter Storage
    // ============================================================

    #[test]
    fn fixed_f32_constructs_valid_array() {
        let values = [-2.0, 0.0, 3.0];

        let parameters =
            FixedParametersF32::try_new(PARAMETER_F32, values).unwrap();

        assert_eq!(parameters.as_array(), &values,);

        assert_eq!(parameters.len(), 3);
        assert!(!parameters.is_empty());
    }

    #[test]
    fn fixed_f32_rejects_nonfinite_array() {
        assert!(matches!(
            FixedParametersF32::<2>::try_new(PARAMETER_F32, [0.0, f32::NAN],),
            Err(InferenceError::NonFiniteParameter {
                parameter: ParameterKind::MlpFirstWeights,
                index: 1,
            })
        ));
    }

    #[test]
    fn fixed_f32_constructs_from_slice() {
        let values = [1.0, 2.0, 3.0];

        let parameters =
            FixedParametersF32::<3>::try_from_slice(PARAMETER_F32, &values)
                .unwrap();

        assert_eq!(parameters.as_slice(), &values,);
    }

    #[test]
    fn fixed_f32_rejects_short_slice() {
        assert!(matches!(
            FixedParametersF32::<3>::try_from_slice(PARAMETER_F32, &[1.0, 2.0],),
            Err(InferenceError::InvalidParameterCount {
                expected: 3,
                actual: 2,
                ..
            })
        ));
    }

    #[test]
    fn fixed_f32_rejects_long_slice() {
        assert!(
            FixedParametersF32::<2>::try_from_slice(
                PARAMETER_F32,
                &[1.0, 2.0, 3.0],
            )
            .is_err()
        );
    }

    #[test]
    fn fixed_f32_rejects_nonfinite_slice() {
        assert!(matches!(
            FixedParametersF32::<2>::try_from_slice(
                PARAMETER_F32,
                &[0.0, f32::INFINITY],
            ),
            Err(InferenceError::NonFiniteParameter { index: 1, .. })
        ));
    }

    #[test]
    fn fixed_f32_zero_constructor_preserves_positive_zero() {
        let parameters = FixedParametersF32::<32>::zeros();

        for value in &parameters {
            assert_eq!(value.to_bits(), 0);
        }
    }

    #[test]
    fn fixed_f32_empty_container_is_supported() {
        let parameters = FixedParametersF32::<0>::zeros();

        assert!(parameters.is_empty());
        assert_eq!(parameters.len(), 0);
        assert_eq!(parameters.payload_bytes().unwrap(), 0);
        assert_eq!(parameters.get(0), None);
    }

    #[test]
    fn fixed_f32_preserves_signed_zero() {
        let parameters =
            FixedParametersF32::try_new(PARAMETER_F32, [-0.0, 0.0]).unwrap();

        assert_eq!(parameters.get(0).unwrap().to_bits(), (-0.0_f32).to_bits(),);

        assert_eq!(parameters.get(1).unwrap().to_bits(), 0,);
    }

    #[test]
    fn fixed_f32_preserves_subnormal_parameters() {
        let values = [f32::from_bits(1), -f32::from_bits(1)];

        let parameters =
            FixedParametersF32::try_new(PARAMETER_F32, values).unwrap();

        assert_eq!(
            parameters.into_array().map(f32::to_bits),
            values.map(f32::to_bits),
        );
    }

    #[test]
    fn fixed_f32_checked_access_rejects_invalid_indices() {
        let parameters = FixedParametersF32::<3>::zeros();

        assert_eq!(parameters.get(3), None);
        assert_eq!(parameters.get(usize::MAX), None);
    }

    #[test]
    fn fixed_f32_borrowed_iteration_preserves_order() {
        let values = [1.0, 2.0, 3.0];

        let parameters =
            FixedParametersF32::try_new(PARAMETER_F32, values).unwrap();

        assert!(parameters.iter().copied().eq(values));

        assert!((&parameters).into_iter().copied().eq(values));
    }

    #[test]
    fn fixed_f32_owned_iteration_preserves_order() {
        let values = [1.0, 2.0, 3.0];

        let parameters =
            FixedParametersF32::try_new(PARAMETER_F32, values).unwrap();

        assert!(parameters.into_iter().eq(values));
    }

    #[test]
    fn fixed_f32_as_ref_matches_slice() {
        let parameters = FixedParametersF32::<8>::zeros();

        assert_eq!(parameters.as_ref(), parameters.as_slice(),);
    }

    #[test]
    fn fixed_f32_storage_contains_no_metadata() {
        assert_eq!(size_of::<FixedParametersF32<16>>(), size_of::<[f32; 16]>(),);

        assert_eq!(align_of::<FixedParametersF32<16>>(), align_of::<f32>(),);
    }

    #[test]
    fn fixed_f32_payload_size_matches_array_storage() {
        let parameters = FixedParametersF32::<128>::zeros();

        assert_eq!(parameters.payload_bytes().unwrap(), 512,);

        assert_eq!(
            parameters.payload_bytes().unwrap(),
            size_of_val(&parameters),
        );
    }

    #[test]
    fn fixed_f32_revalidation_preserves_invariants() {
        let parameters = FixedParametersF32::try_new(
            PARAMETER_F32,
            [f32::MIN, 0.0, f32::MAX],
        )
        .unwrap();

        assert!(parameters.validate(PARAMETER_F32).is_ok());
    }

    // ============================================================
    // Fixed Double-Precision Parameter Storage
    // ============================================================

    #[test]
    fn fixed_f64_constructs_valid_array() {
        let values = [-2.0, 0.0, 3.0];

        let parameters =
            FixedParametersF64::try_new(PARAMETER_F64, values).unwrap();

        assert_eq!(parameters.as_array(), &values,);

        assert_eq!(parameters.len(), 3);
        assert!(!parameters.is_empty());
    }

    #[test]
    fn fixed_f64_rejects_nonfinite_array() {
        assert!(
            FixedParametersF64::try_new(PARAMETER_F64, [0.0, f64::NAN],)
                .is_err()
        );
    }

    #[test]
    fn fixed_f64_constructs_from_slice() {
        let values = [1.0, 2.0, 3.0];

        let parameters =
            FixedParametersF64::<3>::try_from_slice(PARAMETER_F64, &values)
                .unwrap();

        assert_eq!(parameters.as_slice(), &values,);
    }

    #[test]
    fn fixed_f64_rejects_short_slice() {
        assert!(matches!(
            FixedParametersF64::<3>::try_from_slice(PARAMETER_F64, &[1.0, 2.0],),
            Err(InferenceError::InvalidParameterCount {
                expected: 3,
                actual: 2,
                ..
            })
        ));
    }

    #[test]
    fn fixed_f64_rejects_long_slice() {
        assert!(
            FixedParametersF64::<2>::try_from_slice(
                PARAMETER_F64,
                &[1.0, 2.0, 3.0],
            )
            .is_err()
        );
    }

    #[test]
    fn fixed_f64_rejects_nonfinite_slice() {
        assert!(matches!(
            FixedParametersF64::<2>::try_from_slice(
                PARAMETER_F64,
                &[0.0, f64::INFINITY],
            ),
            Err(InferenceError::NonFiniteParameter { index: 1, .. })
        ));
    }

    #[test]
    fn fixed_f64_zero_constructor_preserves_positive_zero() {
        let parameters = FixedParametersF64::<22>::zeros();

        for value in &parameters {
            assert_eq!(value.to_bits(), 0);
        }
    }

    #[test]
    fn fixed_f64_empty_container_is_supported() {
        let parameters = FixedParametersF64::<0>::zeros();

        assert!(parameters.is_empty());
        assert_eq!(parameters.len(), 0);
        assert_eq!(parameters.payload_bytes().unwrap(), 0);
        assert_eq!(parameters.get(0), None);
    }

    #[test]
    fn fixed_f64_preserves_signed_zero() {
        let parameters =
            FixedParametersF64::try_new(PARAMETER_F64, [-0.0, 0.0]).unwrap();

        assert_eq!(parameters.get(0).unwrap().to_bits(), (-0.0_f64).to_bits(),);

        assert_eq!(parameters.get(1).unwrap().to_bits(), 0,);
    }

    #[test]
    fn fixed_f64_preserves_subnormal_parameters() {
        let values = [f64::from_bits(1), -f64::from_bits(1)];

        let parameters =
            FixedParametersF64::try_new(PARAMETER_F64, values).unwrap();

        assert_eq!(
            parameters.into_array().map(f64::to_bits),
            values.map(f64::to_bits),
        );
    }

    #[test]
    fn fixed_f64_checked_access_rejects_invalid_indices() {
        let parameters = FixedParametersF64::<3>::zeros();

        assert_eq!(parameters.get(3), None);
        assert_eq!(parameters.get(usize::MAX), None);
    }

    #[test]
    fn fixed_f64_borrowed_iteration_preserves_order() {
        let values = [1.0, 2.0, 3.0];

        let parameters =
            FixedParametersF64::try_new(PARAMETER_F64, values).unwrap();

        assert!(parameters.iter().copied().eq(values));

        assert!((&parameters).into_iter().copied().eq(values));
    }

    #[test]
    fn fixed_f64_owned_iteration_preserves_order() {
        let values = [1.0, 2.0, 3.0];

        let parameters =
            FixedParametersF64::try_new(PARAMETER_F64, values).unwrap();

        assert!(parameters.into_iter().eq(values));
    }

    #[test]
    fn fixed_f64_as_ref_matches_slice() {
        let parameters = FixedParametersF64::<8>::zeros();

        assert_eq!(parameters.as_ref(), parameters.as_slice(),);
    }

    #[test]
    fn fixed_f64_storage_contains_no_metadata() {
        assert_eq!(size_of::<FixedParametersF64<22>>(), size_of::<[f64; 22]>(),);

        assert_eq!(align_of::<FixedParametersF64<22>>(), align_of::<f64>(),);
    }

    #[test]
    fn fixed_f64_payload_size_matches_array_storage() {
        let parameters = FixedParametersF64::<22>::zeros();

        assert_eq!(parameters.payload_bytes().unwrap(), 176,);

        assert_eq!(
            parameters.payload_bytes().unwrap(),
            size_of_val(&parameters),
        );
    }

    #[test]
    fn fixed_f64_revalidation_preserves_invariants() {
        let parameters = FixedParametersF64::try_new(
            PARAMETER_F64,
            [f64::MIN, 0.0, f64::MAX],
        )
        .unwrap();

        assert!(parameters.validate(PARAMETER_F64).is_ok());
    }

    // ============================================================
    // Ownership and Redacted Debug
    // ============================================================

    #[test]
    fn fixed_f32_slice_construction_owns_parameter_values() {
        let mut source = [1.0_f32, 2.0, 3.0];

        let parameters =
            FixedParametersF32::<3>::try_from_slice(PARAMETER_F32, &source)
                .unwrap();

        source.fill(99.0);

        assert_eq!(parameters.as_array(), &[1.0, 2.0, 3.0],);

        assert_eq!(source, [99.0; 3]);
    }

    #[test]
    fn fixed_f64_slice_construction_owns_parameter_values() {
        let mut source = [1.0_f64, 2.0, 3.0];

        let parameters =
            FixedParametersF64::<3>::try_from_slice(PARAMETER_F64, &source)
                .unwrap();

        source.fill(99.0);

        assert_eq!(parameters.as_array(), &[1.0, 2.0, 3.0],);

        assert_eq!(source, [99.0; 3]);
    }

    #[test]
    fn fixed_f32_parameters_outlive_source_buffer() {
        let parameters = {
            let source = vec![1.0_f32, 2.0, 3.0];

            FixedParametersF32::<3>::try_from_slice(PARAMETER_F32, &source)
                .unwrap()
        };

        assert_eq!(parameters.into_array(), [1.0, 2.0, 3.0],);
    }

    #[test]
    fn fixed_f64_parameters_outlive_source_buffer() {
        let parameters = {
            let source = vec![1.0_f64, 2.0, 3.0];

            FixedParametersF64::<3>::try_from_slice(PARAMETER_F64, &source)
                .unwrap()
        };

        assert_eq!(parameters.into_array(), [1.0, 2.0, 3.0],);
    }

    #[test]
    fn fixed_f32_debug_does_not_expose_parameters() {
        let parameters =
            FixedParametersF32::try_new(PARAMETER_F32, [12345.125, -98765.25])
                .unwrap();

        let diagnostic = format!("{parameters:?}");

        assert!(diagnostic.contains("FixedParametersF32"));
        assert!(diagnostic.contains("count"));
        assert!(!diagnostic.contains("12345.125"));
        assert!(!diagnostic.contains("98765.25"));
    }

    #[test]
    fn fixed_f64_debug_does_not_expose_parameters() {
        let parameters =
            FixedParametersF64::try_new(PARAMETER_F64, [12345.125, -98765.25])
                .unwrap();

        let diagnostic = format!("{parameters:#?}");

        assert!(diagnostic.contains("FixedParametersF64"));
        assert!(diagnostic.contains("count"));
        assert!(!diagnostic.contains("12345.125"));
        assert!(!diagnostic.contains("98765.25"));
    }

    #[test]
    fn fixed_f32_cloning_preserves_numerical_bits() {
        let parameters = FixedParametersF32::try_new(
            PARAMETER_F32,
            [-0.0, 0.0, f32::from_bits(1)],
        )
        .unwrap();

        let cloned = parameters.clone();

        assert_eq!(
            parameters.into_array().map(f32::to_bits),
            cloned.into_array().map(f32::to_bits),
        );
    }

    #[test]
    fn fixed_f64_cloning_preserves_numerical_bits() {
        let parameters = FixedParametersF64::try_new(
            PARAMETER_F64,
            [-0.0, 0.0, f64::from_bits(1)],
        )
        .unwrap();

        let cloned = parameters.clone();

        assert_eq!(
            parameters.into_array().map(f64::to_bits),
            cloned.into_array().map(f64::to_bits),
        );
    }

    #[test]
    fn fixed_parameter_containers_support_thread_safe_ownership() {
        fn assert_send_sync<T: Send + Sync>() {}

        assert_send_sync::<FixedParametersF32<32>>();
        assert_send_sync::<FixedParametersF64<22>>();
    }

    // ============================================================
    // Bounded Variable-Dimensional Parameters
    // ============================================================

    #[test]
    fn bounded_f32_copy_preserves_values() {
        let values = [-1.0, 0.0, 2.0];

        let result = copy_parameters_f32(PARAMETER_F32, &values, 3).unwrap();

        assert_eq!(result.as_slice(), &values);
    }

    #[test]
    fn bounded_f64_copy_preserves_values() {
        let values = [-1.0, 0.0, 2.0];

        let result = copy_parameters_f64(PARAMETER_F64, &values, 3).unwrap();

        assert_eq!(result.as_slice(), &values);
    }

    #[test]
    fn bounded_f32_copy_accepts_empty_input() {
        assert!(
            copy_parameters_f32(PARAMETER_F32, &[], 0,)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn bounded_f64_copy_accepts_empty_input() {
        assert!(
            copy_parameters_f64(PARAMETER_F64, &[], 0,)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn bounded_f32_copy_rejects_excess_elements() {
        assert!(matches!(
            copy_parameters_f32(PARAMETER_F32, &[1.0, 2.0, 3.0], 2,),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::ParameterCount,
                maximum: 2,
                actual: 3,
            })
        ));
    }

    #[test]
    fn bounded_f64_copy_rejects_excess_elements() {
        assert!(matches!(
            copy_parameters_f64(PARAMETER_F64, &[1.0, 2.0, 3.0], 2,),
            Err(InferenceError::ResourceLimit {
                resource: ResourceKind::ParameterCount,
                maximum: 2,
                actual: 3,
            })
        ));
    }

    #[test]
    fn bounded_f32_limit_precedes_value_validation() {
        assert!(matches!(
            copy_parameters_f32(PARAMETER_F32, &[f32::NAN], 0,),
            Err(InferenceError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn bounded_f64_limit_precedes_value_validation() {
        assert!(matches!(
            copy_parameters_f64(PARAMETER_F64, &[f64::NAN], 0,),
            Err(InferenceError::ResourceLimit { .. })
        ));
    }

    #[test]
    fn bounded_f32_copy_rejects_nonfinite_values() {
        assert!(matches!(
            copy_parameters_f32(PARAMETER_F32, &[0.0, f32::INFINITY], 2,),
            Err(InferenceError::NonFiniteParameter { index: 1, .. })
        ));
    }

    #[test]
    fn bounded_f64_copy_rejects_nonfinite_values() {
        assert!(matches!(
            copy_parameters_f64(PARAMETER_F64, &[0.0, f64::INFINITY], 2,),
            Err(InferenceError::NonFiniteParameter { index: 1, .. })
        ));
    }

    #[test]
    fn bounded_f32_copy_preserves_signed_zero() {
        let values = [-0.0_f32, 0.0];

        let copied = copy_parameters_f32(PARAMETER_F32, &values, 2).unwrap();

        assert!(
            copied
                .iter()
                .map(|value| value.to_bits())
                .eq(values.map(f32::to_bits))
        );
    }

    #[test]
    fn bounded_f64_copy_preserves_signed_zero() {
        let values = [-0.0_f64, 0.0];

        let copied = copy_parameters_f64(PARAMETER_F64, &values, 2).unwrap();

        assert!(
            copied
                .iter()
                .map(|value| value.to_bits())
                .eq(values.map(f64::to_bits))
        );
    }

    #[test]
    fn bounded_f32_copy_owns_independent_storage() {
        let mut source = vec![1.0_f32, 2.0, 3.0];

        let copied = copy_parameters_f32(PARAMETER_F32, &source, 3).unwrap();

        source.fill(99.0);

        assert_eq!(copied, vec![1.0, 2.0, 3.0]);
        assert_eq!(source, vec![99.0; 3]);
    }

    #[test]
    fn bounded_f64_copy_owns_independent_storage() {
        let mut source = vec![1.0_f64, 2.0, 3.0];

        let copied = copy_parameters_f64(PARAMETER_F64, &source, 3).unwrap();

        source.fill(99.0);

        assert_eq!(copied, vec![1.0, 2.0, 3.0]);
        assert_eq!(source, vec![99.0; 3]);
    }

    // ============================================================
    // Canonical Handcrafted Feature Domain
    // ============================================================

    #[test]
    fn feature_validation_accepts_domain_endpoints() {
        assert_eq!(validate_feature_f64(0, 0.0).unwrap(), 0.0,);

        assert_eq!(validate_feature_f64(0, 1.0).unwrap(), 1.0,);
    }

    #[test]
    fn feature_validation_accepts_sampled_domain() {
        for index in 0..=1000 {
            let value = index as f64 / 1000.0;

            assert_eq!(
                validate_feature_f64(index, value).unwrap().to_bits(),
                value.to_bits(),
            );
        }
    }

    #[test]
    fn feature_validation_preserves_signed_zero() {
        assert_eq!(
            validate_feature_f64(0, -0.0).unwrap().to_bits(),
            (-0.0_f64).to_bits(),
        );
    }

    #[test]
    fn feature_validation_accepts_positive_subnormal() {
        let value = f64::from_bits(1);

        assert_eq!(
            validate_feature_f64(0, value).unwrap().to_bits(),
            value.to_bits(),
        );
    }

    #[test]
    fn feature_validation_rejects_negative_subnormal() {
        assert!(matches!(
            validate_feature_f64(3, -f64::from_bits(1),),
            Err(InferenceError::InvalidInputValue { index: 3 })
        ));
    }

    #[test]
    fn feature_validation_rejects_value_above_one() {
        let value = f64::from_bits(1.0_f64.to_bits() + 1);

        assert!(matches!(
            validate_feature_f64(4, value),
            Err(InferenceError::InvalidInputValue { index: 4 })
        ));
    }

    #[test]
    fn feature_validation_rejects_negative_values() {
        for value in [-0.1, -1.0, f64::MIN] {
            assert!(matches!(
                validate_feature_f64(5, value),
                Err(InferenceError::InvalidInputValue { index: 5 })
            ));
        }
    }

    #[test]
    fn feature_validation_rejects_nonfinite_values() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                validate_feature_f64(8, value),
                Err(InferenceError::NonFiniteInput { index: 8 })
            ));
        }
    }

    #[test]
    fn feature_validation_rejects_first_invalid_value() {
        let error = validate_features_f64(&[0.0, 1.1, f64::NAN]).unwrap_err();

        assert!(matches!(
            error,
            InferenceError::InvalidInputValue { index: 1 }
        ));
    }

    #[test]
    fn feature_collection_accepts_empty_input() {
        assert!(validate_features_f64(&[]).is_ok());
    }

    #[test]
    fn canonical_lexical_input_is_accepted() {
        let values = [0.5; 11];

        assert!(
            validate_feature_input(RepresentationKind::Lexical, 11, &values,)
                .is_ok()
        );
    }

    #[test]
    fn canonical_structural_input_is_accepted() {
        let values = [0.5; 11];

        assert!(
            validate_feature_input(
                RepresentationKind::Structural,
                11,
                &values,
            ).is_ok()
        );
    }

    #[test]
    fn canonical_hybrid_input_is_accepted() {
        let values = [0.5; 22];

        assert!(
            validate_feature_input(RepresentationKind::Hybrid, 22, &values,)
                .is_ok()
        );
    }

    #[test]
    fn feature_input_count_precedes_value_validation() {
        assert!(matches!(
            validate_feature_input(
                RepresentationKind::Lexical,
                11,
                &[f64::NAN],
            ),
            Err(InferenceError::InvalidInputCount {
                expected: 11,
                actual: 1,
                ..
            })
        ));
    }

    // ============================================================
    // Feature Precision Conversion
    // ============================================================

    #[test]
    fn feature_conversion_preserves_exact_endpoints() {
        assert_eq!(convert_feature_f32(0, 0.0).unwrap(), 0.0,);

        assert_eq!(convert_feature_f32(0, 1.0).unwrap(), 1.0,);
    }

    #[test]
    fn feature_conversion_preserves_exact_binary_fractions() {
        let values = [0.0, 0.125, 0.25, 0.5, 0.75, 0.875, 1.0];

        for (index, value) in values.into_iter().enumerate() {
            let converted = convert_feature_f32(index, value).unwrap();

            assert_eq!(f64::from(converted), value,);
        }
    }

    #[test]
    fn feature_conversion_matches_native_rounding() {
        for index in 0..=10000 {
            let value = index as f64 / 10000.0;

            let converted = convert_feature_f32(index, value).unwrap();

            assert_eq!(converted.to_bits(), (value as f32).to_bits(),);
        }
    }

    #[test]
    fn feature_conversion_preserves_negative_zero() {
        assert_eq!(
            convert_feature_f32(0, -0.0).unwrap().to_bits(),
            (-0.0_f32).to_bits(),
        );
    }

    #[test]
    fn feature_conversion_allows_underflow_to_zero() {
        let value = f64::from_bits(1);

        assert_eq!(convert_feature_f32(0, value).unwrap().to_bits(), 0,);
    }

    #[test]
    fn feature_conversion_preserves_f32_subnormal() {
        let expected = f32::from_bits(1);
        let value = f64::from(expected);

        assert_eq!(
            convert_feature_f32(0, value).unwrap().to_bits(),
            expected.to_bits(),
        );
    }

    #[test]
    fn feature_conversion_validates_before_rounding_above_one() {
        let value = f64::from_bits(1.0_f64.to_bits() + 1);

        assert_eq!(value as f32, 1.0);

        assert!(matches!(
            convert_feature_f32(7, value),
            Err(InferenceError::InvalidInputValue { index: 7 })
        ));
    }

    #[test]
    fn feature_conversion_validates_before_underflow_below_zero() {
        let value = -f64::from_bits(1);

        assert_eq!(value as f32, 0.0);

        assert!(matches!(
            convert_feature_f32(8, value),
            Err(InferenceError::InvalidInputValue { index: 8 })
        ));
    }

    #[test]
    fn feature_conversion_rejects_nonfinite_values() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(convert_feature_f32(0, value).is_err());
        }
    }

    #[test]
    fn fixed_feature_conversion_preserves_order() {
        let source = [0.0_f64, 0.125, 0.25, 0.5, 1.0];

        let converted = convert_features_f32(&source).unwrap();

        assert_eq!(converted, [0.0_f32, 0.125, 0.25, 0.5, 1.0],);
    }

    #[test]
    fn fixed_feature_conversion_supports_empty_array() {
        let source: [f64; 0] = [];

        let converted = convert_features_f32(&source).unwrap();

        assert_eq!(converted.len(), 0);
    }

    #[test]
    fn fixed_feature_conversion_reports_invalid_position() {
        assert!(matches!(
            convert_features_f32(&[0.0, 0.5, f64::NAN, 1.0],),
            Err(InferenceError::NonFiniteInput { index: 2 })
        ));
    }

    #[test]
    fn feature_slice_conversion_supports_lexical_dimension() {
        let values = [0.5_f64; 11];

        let converted = convert_feature_slice_f32::<11>(
            RepresentationKind::Lexical,
            &values,
        )
        .unwrap();

        assert_eq!(converted, [0.5_f32; 11]);
    }

    #[test]
    fn feature_slice_conversion_supports_hybrid_dimension() {
        let values = [0.75_f64; 22];

        let converted = convert_feature_slice_f32::<22>(
            RepresentationKind::Hybrid,
            &values,
        )
        .unwrap();

        assert_eq!(converted, [0.75_f32; 22]);
    }

    #[test]
    fn feature_slice_conversion_rejects_short_slice() {
        assert!(matches!(
            convert_feature_slice_f32::<11>(
                RepresentationKind::Lexical,
                &[0.0; 10],
            ),
            Err(InferenceError::InvalidInputCount {
                expected: 11,
                actual: 10,
                ..
            })
        ));
    }

    #[test]
    fn feature_slice_conversion_rejects_long_slice() {
        assert!(
            convert_feature_slice_f32::<11>(
                RepresentationKind::Structural,
                &[0.0; 12],
            )
            .is_err()
        );
    }

    #[test]
    fn feature_slice_cardinality_precedes_value_validation() {
        assert!(matches!(
            convert_feature_slice_f32::<11>(
                RepresentationKind::Lexical,
                &[f64::NAN],
            ),
            Err(InferenceError::InvalidInputCount { .. })
        ));
    }

    // ============================================================
    // Intermediate Computation Validation
    // ============================================================

    #[test]
    fn f32_computation_preserves_finite_results() {
        for value in [f32::MIN, -1.0, -0.0, 0.0, 1.0, f32::MAX] {
            let result = validate_computation_f32(
                ComputationStage::MlpFirstLayer,
                Some(0),
                value,
            )
            .unwrap();

            assert_eq!(result.to_bits(), value.to_bits(),);
        }
    }

    #[test]
    fn f64_computation_preserves_finite_results() {
        for value in [f64::MIN, -1.0, -0.0, 0.0, 1.0, f64::MAX] {
            let result = validate_computation_f64(
                ComputationStage::LogisticWeightedSum,
                None,
                value,
            )
            .unwrap();

            assert_eq!(result.to_bits(), value.to_bits(),);
        }
    }

    #[test]
    fn f32_computation_rejects_nonfinite_results() {
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(matches!(
                validate_computation_f32(
                    ComputationStage::CnnConvolution,
                    Some(7),
                    value,
                ),
                Err(InferenceError::NonFiniteComputation {
                    stage: ComputationStage::CnnConvolution,
                    index: Some(7),
                })
            ));
        }
    }

    #[test]
    fn f64_computation_rejects_nonfinite_results() {
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(matches!(
                validate_computation_f64(
                    ComputationStage::LogisticWeightedSum,
                    None,
                    value,
                ),
                Err(InferenceError::NonFiniteComputation {
                    stage: ComputationStage::LogisticWeightedSum,
                    index: None,
                })
            ));
        }
    }

    #[test]
    fn f32_computation_detects_arithmetic_overflow() {
        let value = std::hint::black_box(f32::MAX);
        let result = value * 2.0;

        assert!(
            validate_computation_f32(
                ComputationStage::MlpFirstLayer,
                Some(0),
                result,
            )
            .is_err()
        );
    }

    #[test]
    fn f64_computation_detects_arithmetic_overflow() {
        let value = std::hint::black_box(f64::MAX);
        let result = value * 2.0;

        assert!(
            validate_computation_f64(
                ComputationStage::LogisticWeightedSum,
                None,
                result,
            )
            .is_err()
        );
    }

    #[test]
    fn f32_computation_collection_accepts_finite_results() {
        assert!(
            validate_computations_f32(
                ComputationStage::MlpFirstLayer,
                &[-1.0, 0.0, 1.0],
            )
            .is_ok()
        );
    }

    #[test]
    fn f64_computation_collection_accepts_finite_results() {
        assert!(
            validate_computations_f64(
                ComputationStage::BoostingAccumulation,
                &[-1.0, 0.0, 1.0],
            )
            .is_ok()
        );
    }

    #[test]
    fn f32_computation_collection_reports_first_failure() {
        let error = validate_computations_f32(
            ComputationStage::CnnConvolution,
            &[0.0, f32::NAN, f32::INFINITY],
        )
        .unwrap_err();

        assert_eq!(error.numerical_index(), Some(1));

        assert_eq!(
            error.computation_stage(),
            Some(ComputationStage::CnnConvolution),
        );
    }

    #[test]
    fn f64_computation_collection_reports_first_failure() {
        let error = validate_computations_f64(
            ComputationStage::BoostingAccumulation,
            &[0.0, f64::NAN, f64::INFINITY],
        )
        .unwrap_err();

        assert_eq!(error.numerical_index(), Some(1));

        assert_eq!(
            error.computation_stage(),
            Some(ComputationStage::BoostingAccumulation),
        );
    }

    #[test]
    fn empty_computation_collections_are_valid() {
        assert!(
            validate_computations_f32(ComputationStage::CnnPooling, &[],)
                .is_ok()
        );

        assert!(
            validate_computations_f64(
                ComputationStage::BoostingAccumulation,
                &[],
            )
            .is_ok()
        );
    }

    // ============================================================
    // Integration with Activation Functions
    // ============================================================

    #[test]
    fn validated_f64_parameters_support_logistic_fixture() {
        let weights =
            FixedParametersF64::try_new(PARAMETER_F64, [2.0, -1.0]).unwrap();

        let features = [0.5, 1.0];

        validate_features_f64(&features).unwrap();

        let logit = weights
            .iter()
            .zip(features)
            .map(|(&weight, input)| weight * input)
            .sum::<f64>();

        let logit = validate_computation_f64(
            ComputationStage::LogisticWeightedSum,
            None,
            logit,
        )
        .unwrap();

        let score = crate::activation::sigmoid_f64(logit).unwrap();

        assert_eq!(score, 0.5);
    }

    #[test]
    fn validated_f32_parameters_support_neural_fixture() {
        let weights =
            FixedParametersF32::try_new(PARAMETER_F32, [2.0, -1.0]).unwrap();

        let features = convert_features_f32(&[0.5, 0.25]).unwrap();

        let result = weights
            .iter()
            .zip(features)
            .map(|(&weight, input)| weight * input)
            .sum::<f32>();

        let result = validate_computation_f32(
            ComputationStage::MlpFirstLayer,
            Some(0),
            result,
        )
        .unwrap();

        let activation = crate::activation::relu_f32(result).unwrap();

        assert_eq!(activation, 0.75);
    }

    // ============================================================
    // Deterministic Numerical Behavior
    // ============================================================

    #[test]
    fn repeated_feature_conversion_is_bitwise_deterministic() {
        let values = [0.0, 0.123456789, 0.5, 0.987654321, 1.0];

        let expected = convert_features_f32(&values).unwrap().map(f32::to_bits);

        for _ in 0..1000 {
            let actual =
                convert_features_f32(&values).unwrap().map(f32::to_bits);

            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn immutable_parameters_support_shared_thread_access() {
        let parameters = std::sync::Arc::new(
            FixedParametersF64::try_new(PARAMETER_F64, [1.0, -2.0, 3.0])
                .unwrap(),
        );

        let handles: Vec<_> = (0..8)
            .map(|_| {
                let parameters = std::sync::Arc::clone(&parameters);

                std::thread::spawn(move || {
                    parameters.iter().copied().sum::<f64>().to_bits()
                })
            })
            .collect();

        for handle in handles {
            assert_eq!(handle.join().unwrap(), 2.0_f64.to_bits(),);
        }
    }

    #[test]
    fn independent_threads_produce_identical_feature_conversion() {
        fn fixture() -> [u32; 4] {
            convert_features_f32(&[0.0, 0.123456789, 0.75, 1.0])
                .unwrap()
                .map(f32::to_bits)
        }

        let expected = fixture();

        let handles: Vec<_> =
            (0..8).map(|_| std::thread::spawn(fixture)).collect();

        for handle in handles {
            assert_eq!(handle.join().unwrap(), expected,);
        }
    }
}
