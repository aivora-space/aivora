//! Unified model representation and experimental routing.
//!
//! This module defines the canonical representation boundary
//! between source-code extraction and native model inference.
//!
//! # Architectural Responsibilities
//!
//! - Expose a unified typed model input.
//! - Preserve canonical numerical representation dimensions.
//! - Dispatch source pairs to the selected representation.
//! - Resolve experimental configurations to representation kinds.
//! - Reject unavailable representation routes.
//! - Validate externally supplied numerical features.
//! - Preserve representation-specific error information.
//! - Prevent incompatible representations from entering models.
//! - Support independent compile-time representation selection.
//!
//! # Experimental Architecture
//!
//! The experimental design defines ten configurations:
//!
//! | Experiments | Representation | Numerical payload |
//! |-------------|----------------|-------------------|
//! | E01–E03     | Lexical        | 11 f64 values     |
//! | E04–E06     | Structural     | 11 f64 values     |
//! | E07–E09     | Hybrid         | 22 f64 values     |
//! | E10         | Sequence pair  | 2048 token IDs    |
//!
//! The representation layer does not execute model inference.
//!
//! Experiment identifiers determine the required representation,
//! while model family selection remains the responsibility of
//! the downstream inference layer.
//!
//! # Route Isolation
//!
//! Lexical representations do not require AST extraction.
//!
//! Structural representations do not require handcrafted
//! lexical feature extraction.
//!
//! Hybrid representations combine canonical lexical and
//! structural features without changing their numerical values.
//!
//! Neural sequence representations require canonical lexical
//! tokenization and a frozen vocabulary, but do not require
//! handcrafted features or AST parsing.
//!
//! # Conditional Compilation
//!
//! The following Cargo features control available routes:
//!
//! - `lexical`
//! - `structural`
//! - `hybrid`
//! - `sequence`
//!
//! Disabled routes return explicit configuration errors.
//!
//! All canonical representation and experiment identifiers remain
//! available through the schema even when their corresponding
//! implementation routes are disabled.
//!
//! # Ownership
//!
//! Model inputs own their validated numerical representations.
//!
//! They do not borrow original source buffers, lexical profiles,
//! abstract syntax trees or vocabulary storage.
//!
//! # Numerical Validation
//!
//! Handcrafted feature values must be finite and belong to
//! the inclusive interval from zero to one.
//!
//! Numerical feature ordering is preserved exactly.
//!
//! Lexical and structural vectors have identical dimensions
//! but represent different semantic contracts.
//!
//! They must never be treated as interchangeable.
//!
//! # Neural Representation
//!
//! The neural route uses an immutable encoded source pair.
//!
//! Both sequences share a frozen vocabulary identity and
//! preserve independent positional metadata.
//!
//! The representation layer does not establish that this
//! vocabulary identity matches a specific trained model.
//!
//! That compatibility check belongs to the model boundary.
//!
//! # Native Storage
//!
//! Model input variants store their representations inline.
//!
//! The native size of the unified enum depends on the enabled
//! variants, their alignment requirements and compiler layout.
//!
//! Raw numerical payload sizes must not be confused with
//! the native memory size of the unified enum.
//!
//! # Scientific Boundaries
//!
//! Representation extraction does not establish plagiarism,
//! semantic equivalence or source-code correctness.
//!
//! Lexical and neural extraction may accept source fragments
//! rejected by the structural parser.
//!
//! Research cohort eligibility must therefore be established
//! independently before model training and evaluation.
//!
//! This module does not fit vocabularies, train models, load
//! trained parameters or produce predictions.

use crate::error::{
    RepresentationError, RepresentationResult, validate_experiment_id,
    validate_representation_kind, validate_route,
};

use crate::schema::{
    CanonicalFeature, ExperimentId, ModelFamily, RepresentationKind,
    features_for,
};

#[cfg(feature = "lexical")]
use crate::lexical::{
    LexicalInput, represent_lexical, represent_lexical_bytes,
};

#[cfg(feature = "structural")]
use crate::structural::{
    StructuralInput, represent_structural, represent_structural_bytes,
};

#[cfg(feature = "hybrid")]
use crate::hybrid::{HybridInput, represent_hybrid, represent_hybrid_bytes};

#[cfg(feature = "sequence")]
use crate::sequence::{
    EncodedPair, represent_sequence_pair, represent_sequence_pair_bytes,
};

#[cfg(feature = "sequence")]
use crate::vocabulary::{Vocabulary, VocabularyDigest};

// ================================================================
// Canonical native representation metadata
// ================================================================

/// Native memory size of the unified model input.
///
/// The value depends on the compilation target and enabled
/// representation variants.
///
/// This is not a portable serialized artifact size.
pub const MODEL_INPUT_NATIVE_BYTES: usize = core::mem::size_of::<ModelInput>();

/// Native alignment of the unified model input.
pub const MODEL_INPUT_NATIVE_ALIGNMENT: usize =
    core::mem::align_of::<ModelInput>();

// ================================================================
// Representation extraction configuration
// ================================================================

/// Immutable configuration for representation extraction.
///
/// The configuration contains an optional borrowed frozen
/// vocabulary when neural sequence support is enabled.
///
/// Handcrafted representation routes do not consume this
/// vocabulary.
///
/// The configuration itself does not own vocabulary storage.
#[derive(Clone, Copy, Default)]
pub struct RepresentationContext<'v> {
    #[cfg(feature = "sequence")]
    vocabulary: Option<&'v Vocabulary>,

    marker: core::marker::PhantomData<&'v ()>,
}

impl<'v> RepresentationContext<'v> {
    /// Constructs an empty representation context.
    ///
    /// This context supports all enabled handcrafted routes.
    ///
    /// Neural sequence extraction requires an additional
    /// frozen vocabulary.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            #[cfg(feature = "sequence")]
            vocabulary: None,

            marker: core::marker::PhantomData,
        }
    }

    /// Constructs a context containing a frozen vocabulary.
    ///
    /// The vocabulary is borrowed rather than cloned.
    #[cfg(feature = "sequence")]
    #[must_use]
    pub const fn with_vocabulary(vocabulary: &'v Vocabulary) -> Self {
        Self {
            vocabulary: Some(vocabulary),
            marker: core::marker::PhantomData,
        }
    }

    /// Returns the supplied frozen vocabulary, when available.
    #[cfg(feature = "sequence")]
    #[must_use]
    pub const fn vocabulary(&self) -> Option<&'v Vocabulary> {
        self.vocabulary
    }

    /// Returns whether this context contains a frozen vocabulary.
    ///
    /// Builds without neural sequence support always return
    /// false.
    #[must_use]
    pub const fn has_vocabulary(&self) -> bool {
        #[cfg(feature = "sequence")]
        {
            self.vocabulary.is_some()
        }

        #[cfg(not(feature = "sequence"))]
        {
            false
        }
    }

    /// Returns the supplied vocabulary identity, when available.
    #[cfg(feature = "sequence")]
    #[must_use]
    pub fn vocabulary_digest(&self) -> Option<&VocabularyDigest> {
        self.vocabulary.map(Vocabulary::digest)
    }

    /// Returns the vocabulary required by the neural route.
    ///
    /// # Errors
    ///
    /// Returns an explicit missing-vocabulary error when the
    /// context does not contain a frozen vocabulary.
    #[cfg(feature = "sequence")]
    pub fn require_vocabulary(&self) -> RepresentationResult<&'v Vocabulary> {
        self.vocabulary
            .ok_or(RepresentationError::MissingVocabulary)
    }

    /// Validates the context for a selected representation.
    ///
    /// Disabled representation routes are rejected before
    /// additional configuration requirements are evaluated.
    ///
    /// # Errors
    ///
    /// Returns a disabled-route or missing-vocabulary error.
    pub fn validate_for(
        &self,
        kind: RepresentationKind,
    ) -> RepresentationResult<()> {
        validate_route(kind)?;

        if kind == RepresentationKind::SequencePair && !self.has_vocabulary() {
            return Err(RepresentationError::MissingVocabulary);
        }

        Ok(())
    }

    /// Validates the context for an experimental configuration.
    ///
    /// # Errors
    ///
    /// Returns a disabled-route or missing-vocabulary error.
    pub fn validate_for_experiment(
        &self,
        experiment: ExperimentId,
    ) -> RepresentationResult<()> {
        self.validate_for(experiment.representation())
    }
}

impl core::fmt::Debug for RepresentationContext<'_> {
    fn fmt(
        &self,
        formatter: &mut core::fmt::Formatter<'_>,
    ) -> core::fmt::Result {
        formatter
            .debug_struct("RepresentationContext")
            .field("has_vocabulary", &self.has_vocabulary())
            .finish()
    }
}

// ================================================================
// Unified immutable model input
// ================================================================

/// Canonical validated model representation.
///
/// Each variant preserves the semantic identity and numerical
/// dimensions of its associated representation.
///
/// Variants are conditionally compiled to maintain independent
/// production model routes.
///
/// No variant contains an unvalidated numerical payload.
///
/// Builds without representation features contain no
/// constructible model input variants.
///
/// # Ownership
///
/// Numerical payloads are stored inline.
///
/// The enum owns its complete representation and does not
/// borrow source text or intermediate extraction structures.
///
/// # Compatibility
///
/// Lexical and structural inputs both contain eleven numerical
/// values, but their canonical feature semantics are different.
///
/// Compatibility must be established using representation
/// identity rather than numerical dimensionality alone.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
#[allow(clippy::large_enum_variant)]
pub enum ModelInput {
    /// Validated eleven-dimensional lexical representation.
    #[cfg(feature = "lexical")]
    Lexical(LexicalInput),

    /// Validated eleven-dimensional structural representation.
    #[cfg(feature = "structural")]
    Structural(StructuralInput),

    /// Validated twenty-two-dimensional hybrid representation.
    #[cfg(feature = "hybrid")]
    Hybrid(HybridInput),

    /// Validated pair of independently encoded neural sequences.
    #[cfg(feature = "sequence")]
    SequencePair(EncodedPair),
}

// ================================================================
// Unified representation metadata
// ================================================================

impl ModelInput {
    /// Returns the canonical representation kind.
    #[must_use]
    pub const fn kind(&self) -> RepresentationKind {
        match self {
            #[cfg(feature = "lexical")]
            Self::Lexical(_) => RepresentationKind::Lexical,

            #[cfg(feature = "structural")]
            Self::Structural(_) => RepresentationKind::Structural,

            #[cfg(feature = "hybrid")]
            Self::Hybrid(_) => RepresentationKind::Hybrid,

            #[cfg(feature = "sequence")]
            Self::SequencePair(_) => RepresentationKind::SequencePair,

            #[cfg(not(any(
                feature = "lexical",
                feature = "structural",
                feature = "hybrid",
                feature = "sequence",
            )))]
            _ => unreachable!(),
        }
    }

    /// Returns the canonical representation name.
    #[must_use]
    pub const fn name(&self) -> &'static str {
        self.kind().name()
    }

    /// Returns whether this input contains handcrafted features.
    #[must_use]
    pub const fn is_handcrafted(&self) -> bool {
        self.kind().is_handcrafted()
    }

    /// Returns whether this input contains neural token sequences.
    #[must_use]
    pub const fn is_sequence(&self) -> bool {
        self.kind().is_sequence()
    }

    /// Returns the number of handcrafted numerical features.
    ///
    /// Neural token representations return `None`.
    #[must_use]
    pub const fn feature_count(&self) -> Option<usize> {
        self.kind().feature_count()
    }

    /// Returns the canonical handcrafted feature identities.
    ///
    /// Sequence representations return an empty slice.
    #[must_use]
    pub fn features(&self) -> &'static [CanonicalFeature] {
        features_for(self.kind())
    }

    /// Returns the raw numerical payload size in bytes.
    ///
    /// Native enum metadata and alignment are excluded.
    #[must_use]
    pub fn payload_bytes(&self) -> usize {
        match self {
            #[cfg(feature = "lexical")]
            Self::Lexical(_) => crate::schema::LEXICAL_PAYLOAD_BYTES,

            #[cfg(feature = "structural")]
            Self::Structural(_) => crate::schema::STRUCTURAL_PAYLOAD_BYTES,

            #[cfg(feature = "hybrid")]
            Self::Hybrid(_) => crate::schema::HYBRID_PAYLOAD_BYTES,

            #[cfg(feature = "sequence")]
            Self::SequencePair(_) => crate::schema::PAIR_TOKEN_PAYLOAD_BYTES,

            #[cfg(not(any(
                feature = "lexical",
                feature = "structural",
                feature = "hybrid",
                feature = "sequence",
            )))]
            _ => unreachable!(),
        }
    }

    /// Returns the complete native enum size.
    ///
    /// This measurement includes the storage required by the
    /// largest enabled representation variant.
    #[must_use]
    pub const fn native_bytes(&self) -> usize {
        MODEL_INPUT_NATIVE_BYTES
    }

    /// Returns the native enum alignment.
    #[must_use]
    pub const fn native_alignment(&self) -> usize {
        MODEL_INPUT_NATIVE_ALIGNMENT
    }
}

// ================================================================
// Representation and model compatibility
// ================================================================

impl ModelInput {
    /// Returns whether the input has the requested representation.
    #[must_use]
    pub fn matches_kind(&self, expected: RepresentationKind) -> bool {
        self.kind() == expected
    }

    /// Returns whether this input supports the model family.
    ///
    /// This check establishes representation-family compatibility,
    /// not trained parameter compatibility.
    #[must_use]
    pub fn supports_model(&self, model: ModelFamily) -> bool {
        self.kind().supports_model(model)
    }

    /// Returns whether the input matches an experiment.
    ///
    /// Different experiments may consume identical representation
    /// kinds while using different model families.
    #[must_use]
    pub fn supports_experiment(&self, experiment: ExperimentId) -> bool {
        self.matches_kind(experiment.representation())
    }

    /// Validates the expected representation identity.
    ///
    /// # Errors
    ///
    /// Returns a representation mismatch containing both the
    /// expected and actual representation kinds.
    pub fn validate_kind(
        &self,
        expected: RepresentationKind,
    ) -> RepresentationResult<()> {
        validate_representation_kind(expected, self.kind())
    }

    /// Validates compatibility with an experimental configuration.
    ///
    /// # Errors
    ///
    /// Returns a representation mismatch when the input does
    /// not satisfy the experiment's representation contract.
    pub fn validate_for_experiment(
        &self,
        experiment: ExperimentId,
    ) -> RepresentationResult<()> {
        self.validate_kind(experiment.representation())
    }

    /// Iterates over compatible experimental configurations.
    ///
    /// Experiments are returned in canonical experiment order.
    pub fn compatible_experiments(
        &self,
    ) -> impl DoubleEndedIterator<Item = ExperimentId> + '_ {
        ExperimentId::iter()
            .filter(move |&experiment| self.supports_experiment(experiment))
    }

    /// Iterates over compatible model families.
    ///
    /// Families are returned in canonical schema order.
    pub fn compatible_models(
        &self,
    ) -> impl DoubleEndedIterator<Item = ModelFamily> + '_ {
        ModelFamily::iter().filter(move |&model| self.supports_model(model))
    }
}

// ================================================================
// Handcrafted numerical payload access
// ================================================================

impl ModelInput {
    /// Returns the canonical handcrafted numerical feature slice.
    ///
    /// Neural token representations return `None`.
    ///
    /// The returned slice borrows the validated numerical
    /// representation without allocation or numerical copying.
    #[must_use]
    pub fn as_features(&self) -> Option<&[f64]> {
        match self {
            #[cfg(feature = "lexical")]
            Self::Lexical(input) => Some(input.as_slice()),

            #[cfg(feature = "structural")]
            Self::Structural(input) => Some(input.as_slice()),

            #[cfg(feature = "hybrid")]
            Self::Hybrid(input) => Some(input.as_slice()),

            #[cfg(feature = "sequence")]
            Self::SequencePair(_) => None,

            #[cfg(not(any(
                feature = "lexical",
                feature = "structural",
                feature = "hybrid",
                feature = "sequence",
            )))]
            _ => unreachable!(),
        }
    }

    /// Returns a handcrafted value using its local numerical index.
    ///
    /// Out-of-range indices and sequence representations return
    /// `None`.
    #[must_use]
    pub fn get_feature(&self, index: usize) -> Option<f64> {
        self.as_features()?.get(index).copied()
    }

    /// Returns a value using its canonical global feature identity.
    ///
    /// Features not present in the selected representation return
    /// `None`.
    #[must_use]
    pub fn feature(&self, feature: CanonicalFeature) -> Option<f64> {
        let index = feature.index_in(self.kind())?;

        self.get_feature(index)
    }

    /// Returns whether the input contains the canonical feature.
    #[must_use]
    pub fn contains_feature(&self, feature: CanonicalFeature) -> bool {
        feature.index_in(self.kind()).is_some()
    }

    /// Iterates over canonical handcrafted feature-value pairs.
    ///
    /// Sequence representations produce an empty iterator.
    ///
    /// The iterator introduces no heap allocation.
    pub fn feature_entries(
        &self,
    ) -> impl ExactSizeIterator<Item = (CanonicalFeature, f64)>
    + DoubleEndedIterator
    + core::iter::FusedIterator
    + '_ {
        self.features()
            .iter()
            .copied()
            .zip(self.as_features().unwrap_or_default().iter().copied())
    }
}

// ================================================================
// Typed lexical representation access
// ================================================================

#[cfg(feature = "lexical")]
impl ModelInput {
    /// Borrows the validated lexical representation.
    ///
    /// Other representation variants return `None`.
    #[must_use]
    pub fn as_lexical(&self) -> Option<&LexicalInput> {
        match self {
            Self::Lexical(input) => Some(input),

            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Consumes the input and returns its lexical representation.
    ///
    /// # Errors
    ///
    /// Returns a representation mismatch for other variants.
    pub fn into_lexical(self) -> RepresentationResult<LexicalInput> {
        self.validate_kind(RepresentationKind::Lexical)?;

        match self {
            Self::Lexical(input) => Ok(input),

            #[allow(unreachable_patterns)]
            other => Err(RepresentationError::RepresentationMismatch {
                expected: RepresentationKind::Lexical,
                actual: other.kind(),
            }),
        }
    }
}

// ================================================================
// Typed structural representation access
// ================================================================

#[cfg(feature = "structural")]
impl ModelInput {
    /// Borrows the validated structural representation.
    ///
    /// Other representation variants return `None`.
    #[must_use]
    pub fn as_structural(&self) -> Option<&StructuralInput> {
        match self {
            Self::Structural(input) => Some(input),

            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Consumes the input and returns its structural representation.
    ///
    /// # Errors
    ///
    /// Returns a representation mismatch for other variants.
    pub fn into_structural(self) -> RepresentationResult<StructuralInput> {
        self.validate_kind(RepresentationKind::Structural)?;

        match self {
            Self::Structural(input) => Ok(input),

            #[allow(unreachable_patterns)]
            other => Err(RepresentationError::RepresentationMismatch {
                expected: RepresentationKind::Structural,
                actual: other.kind(),
            }),
        }
    }
}

// ================================================================
// Typed hybrid representation access
// ================================================================

#[cfg(feature = "hybrid")]
impl ModelInput {
    /// Borrows the validated hybrid representation.
    ///
    /// Other representation variants return `None`.
    #[must_use]
    pub fn as_hybrid(&self) -> Option<&HybridInput> {
        match self {
            Self::Hybrid(input) => Some(input),
            _ => None,
        }
    }

    /// Consumes the input and returns its hybrid representation.
    ///
    /// # Errors
    ///
    /// Returns a representation mismatch for other variants.
    pub fn into_hybrid(self) -> RepresentationResult<HybridInput> {
        self.validate_kind(RepresentationKind::Hybrid)?;

        match self {
            Self::Hybrid(input) => Ok(input),

            other => Err(RepresentationError::RepresentationMismatch {
                expected: RepresentationKind::Hybrid,
                actual: other.kind(),
            }),
        }
    }
}

// ================================================================
// Typed neural sequence access
// ================================================================

#[cfg(feature = "sequence")]
impl ModelInput {
    /// Borrows the validated encoded source pair.
    ///
    /// Handcrafted representation variants return `None`.
    #[must_use]
    pub fn as_sequence_pair(&self) -> Option<&EncodedPair> {
        match self {
            Self::SequencePair(input) => Some(input),

            #[allow(unreachable_patterns)]
            _ => None,
        }
    }

    /// Consumes the input and returns its encoded source pair.
    ///
    /// # Errors
    ///
    /// Returns a representation mismatch for handcrafted variants.
    pub fn into_sequence_pair(self) -> RepresentationResult<EncodedPair> {
        self.validate_kind(RepresentationKind::SequencePair)?;

        match self {
            Self::SequencePair(input) => Ok(input),

            #[allow(unreachable_patterns)]
            other => Err(RepresentationError::RepresentationMismatch {
                expected: RepresentationKind::SequencePair,
                actual: other.kind(),
            }),
        }
    }

    /// Returns the frozen vocabulary identity of a neural input.
    ///
    /// Handcrafted representations return `None`.
    #[must_use]
    pub fn vocabulary_digest(&self) -> Option<&VocabularyDigest> {
        self.as_sequence_pair().map(EncodedPair::vocabulary_digest)
    }
}

// ================================================================
// Validated numerical construction
// ================================================================

impl ModelInput {
    /// Constructs a validated handcrafted model representation.
    ///
    /// The selected representation determines the numerical
    /// feature dimension and canonical feature ordering.
    ///
    /// Disabled routes are rejected before numerical validation.
    ///
    /// # Errors
    ///
    /// Returns a disabled-route, numerical dimension or feature
    /// value validation error.
    ///
    /// Neural sequence representations cannot be constructed
    /// from floating-point feature slices.
    pub fn try_from_features(
        kind: RepresentationKind,
        values: &[f64],
    ) -> RepresentationResult<Self> {
        validate_route(kind)?;

        // Preserve warning-free compilation when all handcrafted
        // representation routes are disabled.
        let _ = values;

        match kind {
            RepresentationKind::Lexical => {
                #[cfg(feature = "lexical")]
                {
                    LexicalInput::try_from(values).map(Self::Lexical)
                }

                #[cfg(not(feature = "lexical"))]
                {
                    Err(disabled_route(kind))
                }
            }

            RepresentationKind::Structural => {
                #[cfg(feature = "structural")]
                {
                    StructuralInput::try_from(values).map(Self::Structural)
                }

                #[cfg(not(feature = "structural"))]
                {
                    Err(disabled_route(kind))
                }
            }

            RepresentationKind::Hybrid => {
                #[cfg(feature = "hybrid")]
                {
                    HybridInput::try_from(values).map(Self::Hybrid)
                }

                #[cfg(not(feature = "hybrid"))]
                {
                    Err(disabled_route(kind))
                }
            }

            RepresentationKind::SequencePair => {
                Err(RepresentationError::InvalidFeatureCount {
                    representation: kind,
                    expected: 0,
                    actual: values.len(),
                })
            }
        }
    }

    /// Constructs a validated representation for an experiment.
    ///
    /// Model family selection does not modify the canonical
    /// numerical representation.
    ///
    /// # Errors
    ///
    /// Returns a disabled-route or numerical validation error.
    ///
    /// Experiment E10 requires an encoded source pair rather
    /// than handcrafted numerical features.
    pub fn try_from_experiment_features(
        experiment: ExperimentId,
        values: &[f64],
    ) -> RepresentationResult<Self> {
        Self::try_from_features(experiment.representation(), values)
    }
}

// ================================================================
// Validated representation conversions
// ================================================================

#[cfg(feature = "lexical")]
impl From<LexicalInput> for ModelInput {
    fn from(input: LexicalInput) -> Self {
        Self::Lexical(input)
    }
}

#[cfg(feature = "structural")]
impl From<StructuralInput> for ModelInput {
    fn from(input: StructuralInput) -> Self {
        Self::Structural(input)
    }
}

#[cfg(feature = "hybrid")]
impl From<HybridInput> for ModelInput {
    fn from(input: HybridInput) -> Self {
        Self::Hybrid(input)
    }
}

#[cfg(feature = "sequence")]
impl From<EncodedPair> for ModelInput {
    fn from(input: EncodedPair) -> Self {
        Self::SequencePair(input)
    }
}

#[cfg(feature = "lexical")]
impl TryFrom<ModelInput> for LexicalInput {
    type Error = RepresentationError;

    fn try_from(input: ModelInput) -> RepresentationResult<Self> {
        input.into_lexical()
    }
}

#[cfg(feature = "structural")]
impl TryFrom<ModelInput> for StructuralInput {
    type Error = RepresentationError;

    fn try_from(input: ModelInput) -> RepresentationResult<Self> {
        input.into_structural()
    }
}

#[cfg(feature = "hybrid")]
impl TryFrom<ModelInput> for HybridInput {
    type Error = RepresentationError;

    fn try_from(input: ModelInput) -> RepresentationResult<Self> {
        input.into_hybrid()
    }
}

#[cfg(feature = "sequence")]
impl TryFrom<ModelInput> for EncodedPair {
    type Error = RepresentationError;

    fn try_from(input: ModelInput) -> RepresentationResult<Self> {
        input.into_sequence_pair()
    }
}

// ================================================================
// Source representation dispatcher
// ================================================================

/// Extracts the selected representation from two UTF-8 fragments.
///
/// Only the selected representation route is executed.
///
/// Handcrafted routes do not require a frozen vocabulary.
///
/// The neural route requires a context containing a validated
/// frozen vocabulary.
///
/// # Errors
///
/// Returns a disabled-route, configuration, source validation,
/// extraction or numerical representation error.
///
/// Configuration validation precedes source processing.
///
/// # Examples
///
/// ```rust
/// # #[cfg(feature = "lexical")]
/// # {
/// use aivora_representation::{
///     RepresentationContext,
///     RepresentationKind,
///     represent_pair,
/// };
///
/// let input = represent_pair(
///     RepresentationKind::Lexical,
///     "return x * x",
///     "return n * n",
///     &RepresentationContext::new(),
/// ).unwrap();
///
/// assert_eq!(input.feature_count(), Some(11));
/// assert_eq!(input.payload_bytes(), 88);
/// # }
/// ```
pub fn represent_pair(
    kind: RepresentationKind,
    first: &str,
    second: &str,
    context: &RepresentationContext<'_>,
) -> RepresentationResult<ModelInput> {
    context.validate_for(kind)?;

    // These arguments may be unused in schema-only builds.
    let _ = (first, second);

    match kind {
        RepresentationKind::Lexical => {
            #[cfg(feature = "lexical")]
            {
                represent_lexical(first, second).map(ModelInput::Lexical)
            }

            #[cfg(not(feature = "lexical"))]
            {
                Err(disabled_route(kind))
            }
        }

        RepresentationKind::Structural => {
            #[cfg(feature = "structural")]
            {
                represent_structural(first, second).map(ModelInput::Structural)
            }

            #[cfg(not(feature = "structural"))]
            {
                Err(disabled_route(kind))
            }
        }

        RepresentationKind::Hybrid => {
            #[cfg(feature = "hybrid")]
            {
                represent_hybrid(first, second).map(ModelInput::Hybrid)
            }

            #[cfg(not(feature = "hybrid"))]
            {
                Err(disabled_route(kind))
            }
        }

        RepresentationKind::SequencePair => {
            #[cfg(feature = "sequence")]
            {
                let vocabulary = context.require_vocabulary()?;

                represent_sequence_pair(first, second, vocabulary)
                    .map(ModelInput::SequencePair)
            }

            #[cfg(not(feature = "sequence"))]
            {
                Err(disabled_route(kind))
            }
        }
    }
}

/// Extracts the selected representation from two source byte slices.
///
/// The selected extraction route performs canonical source-size
/// and UTF-8 validation.
///
/// This dispatcher does not repeat lexical or structural validation
/// before invoking the selected extractor.
///
/// # Errors
///
/// Returns a disabled-route, configuration, input, extraction
/// or numerical representation error.
pub fn represent_pair_bytes(
    kind: RepresentationKind,
    first: &[u8],
    second: &[u8],
    context: &RepresentationContext<'_>,
) -> RepresentationResult<ModelInput> {
    context.validate_for(kind)?;

    let _ = (first, second);

    match kind {
        RepresentationKind::Lexical => {
            #[cfg(feature = "lexical")]
            {
                represent_lexical_bytes(first, second).map(ModelInput::Lexical)
            }

            #[cfg(not(feature = "lexical"))]
            {
                Err(disabled_route(kind))
            }
        }

        RepresentationKind::Structural => {
            #[cfg(feature = "structural")]
            {
                represent_structural_bytes(first, second)
                    .map(ModelInput::Structural)
            }

            #[cfg(not(feature = "structural"))]
            {
                Err(disabled_route(kind))
            }
        }

        RepresentationKind::Hybrid => {
            #[cfg(feature = "hybrid")]
            {
                represent_hybrid_bytes(first, second).map(ModelInput::Hybrid)
            }

            #[cfg(not(feature = "hybrid"))]
            {
                Err(disabled_route(kind))
            }
        }

        RepresentationKind::SequencePair => {
            #[cfg(feature = "sequence")]
            {
                let vocabulary = context.require_vocabulary()?;

                represent_sequence_pair_bytes(first, second, vocabulary)
                    .map(ModelInput::SequencePair)
            }

            #[cfg(not(feature = "sequence"))]
            {
                Err(disabled_route(kind))
            }
        }
    }
}

// ================================================================
// Experiment-based representation dispatch
// ================================================================

/// Extracts the canonical representation for an experiment.
///
/// The experiment determines its required representation.
///
/// Model family selection does not modify the extraction
/// algorithm.
///
/// # Errors
///
/// Returns a configuration, source validation, extraction or
/// numerical representation error.
pub fn represent_experiment(
    experiment: ExperimentId,
    first: &str,
    second: &str,
    context: &RepresentationContext<'_>,
) -> RepresentationResult<ModelInput> {
    represent_pair(experiment.representation(), first, second, context)
}

/// Extracts an experimental representation from source bytes.
///
/// # Errors
///
/// Returns a configuration, input, extraction or numerical
/// representation error.
pub fn represent_experiment_bytes(
    experiment: ExperimentId,
    first: &[u8],
    second: &[u8],
    context: &RepresentationContext<'_>,
) -> RepresentationResult<ModelInput> {
    represent_pair_bytes(experiment.representation(), first, second, context)
}

/// Resolves a canonical experiment identifier and extracts its
/// required representation.
///
/// Experiment identifiers are case-sensitive.
///
/// Invalid identifiers are rejected before source processing.
///
/// # Errors
///
/// Returns an invalid-experiment, configuration, extraction or
/// numerical representation error.
pub fn represent_experiment_id(
    experiment: &str,
    first: &str,
    second: &str,
    context: &RepresentationContext<'_>,
) -> RepresentationResult<ModelInput> {
    let experiment = validate_experiment_id(experiment)?;

    represent_experiment(experiment, first, second, context)
}

/// Resolves a canonical experiment identifier and extracts its
/// required representation from source bytes.
///
/// # Errors
///
/// Returns an invalid-experiment, configuration, input,
/// extraction or numerical representation error.
pub fn represent_experiment_id_bytes(
    experiment: &str,
    first: &[u8],
    second: &[u8],
    context: &RepresentationContext<'_>,
) -> RepresentationResult<ModelInput> {
    let experiment = validate_experiment_id(experiment)?;

    represent_experiment_bytes(experiment, first, second, context)
}

// ================================================================
// Precomputed numerical representation dispatch
// ================================================================

/// Constructs a validated model input from handcrafted features.
///
/// # Errors
///
/// Returns a configuration or numerical validation error.
pub fn represent_features(
    kind: RepresentationKind,
    values: &[f64],
) -> RepresentationResult<ModelInput> {
    ModelInput::try_from_features(kind, values)
}

/// Constructs a validated handcrafted input for an experiment.
///
/// # Errors
///
/// Returns a configuration or numerical validation error.
pub fn represent_experiment_features(
    experiment: ExperimentId,
    values: &[f64],
) -> RepresentationResult<ModelInput> {
    ModelInput::try_from_experiment_features(experiment, values)
}

/// Constructs a validated handcrafted input using a canonical
/// experimental identifier.
///
/// # Errors
///
/// Returns an invalid-experiment, configuration or numerical
/// validation error.
pub fn represent_experiment_id_features(
    experiment: &str,
    values: &[f64],
) -> RepresentationResult<ModelInput> {
    let experiment = validate_experiment_id(experiment)?;

    represent_experiment_features(experiment, values)
}

// ================================================================
// Internal disabled-route construction
// ================================================================

#[cfg(not(all(
    feature = "lexical",
    feature = "structural",
    feature = "hybrid",
    feature = "sequence",
)))]
fn disabled_route(representation: RepresentationKind) -> RepresentationError {
    RepresentationError::DisabledRoute { representation }
}

// ================================================================
// Compile-time representation invariants
// ================================================================

const _: () = {
    assert!(crate::schema::REPRESENTATION_COUNT == 4);

    assert!(crate::schema::EXPERIMENT_COUNT == 10);

    assert!(crate::schema::LEXICAL_FEATURE_COUNT == 11);

    assert!(crate::schema::STRUCTURAL_FEATURE_COUNT == 11);

    assert!(crate::schema::HYBRID_FEATURE_COUNT == 22);

    assert!(crate::schema::LEXICAL_PAYLOAD_BYTES == 88);

    assert!(crate::schema::STRUCTURAL_PAYLOAD_BYTES == 88);

    assert!(crate::schema::HYBRID_PAYLOAD_BYTES == 176);

    assert!(crate::schema::PAIR_TOKEN_PAYLOAD_BYTES == 2048);
};

#[cfg(feature = "lexical")]
const _: () = {
    assert!(MODEL_INPUT_NATIVE_BYTES >= core::mem::size_of::<LexicalInput>());
};

#[cfg(feature = "structural")]
const _: () = {
    assert!(
        MODEL_INPUT_NATIVE_BYTES >= core::mem::size_of::<StructuralInput>()
    );
};

#[cfg(feature = "hybrid")]
const _: () = {
    assert!(MODEL_INPUT_NATIVE_BYTES >= core::mem::size_of::<HybridInput>());
};

#[cfg(feature = "sequence")]
const _: () = {
    assert!(MODEL_INPUT_NATIVE_BYTES >= core::mem::size_of::<EncodedPair>());
};

// ================================================================
// Unit tests
// ============================x====================================

#[cfg(any(
    feature = "lexical",
    feature = "structural",
    feature = "hybrid",
    feature = "sequence",
))]
#[cfg(test)]
mod tests {
    use super::*;

    const FIRST_SOURCE: &str = "x = 1\n";

    const SECOND_SOURCE: &str = "y = 2\n";

    // ------------------------------------------------------------
    // Common representation fixtures
    // ------------------------------------------------------------

    #[cfg(feature = "sequence")]
    fn fixture_vocabulary() -> Vocabulary {
        use crate::vocabulary::TokenFrequency;

        Vocabulary::from_frequencies([
            TokenFrequency::try_new(b"IDENT".to_vec(), 100).unwrap(),
            TokenFrequency::try_new(b"NUMBER".to_vec(), 50).unwrap(),
            TokenFrequency::try_new(b"=".to_vec(), 10).unwrap(),
        ])
        .unwrap()
    }

    #[cfg(feature = "lexical")]
    fn lexical_fixture() -> ModelInput {
        ModelInput::from(LexicalInput::try_from([0.5; 11]).unwrap())
    }

    #[cfg(feature = "structural")]
    fn structural_fixture() -> ModelInput {
        ModelInput::from(StructuralInput::try_from([0.5; 11]).unwrap())
    }

    #[cfg(feature = "hybrid")]
    fn hybrid_fixture() -> ModelInput {
        ModelInput::from(HybridInput::try_from([0.5; 22]).unwrap())
    }

    #[cfg(feature = "sequence")]
    fn sequence_fixture() -> ModelInput {
        ModelInput::from(
            EncodedPair::from_sources(
                FIRST_SOURCE,
                SECOND_SOURCE,
                &fixture_vocabulary(),
            )
            .unwrap(),
        )
    }

    fn fixture_inputs() -> Vec<ModelInput> {
        [
            #[cfg(feature = "lexical")]
            lexical_fixture(),
            #[cfg(feature = "structural")]
            structural_fixture(),
            #[cfg(feature = "hybrid")]
            hybrid_fixture(),
            #[cfg(feature = "sequence")]
            sequence_fixture(),
        ]
        .into()
    }

    // ------------------------------------------------------------
    // Representation context
    // ------------------------------------------------------------

    #[test]
    fn empty_context_has_no_vocabulary() {
        let context = RepresentationContext::new();

        assert!(!context.has_vocabulary());
    }

    #[test]
    fn default_context_has_no_vocabulary() {
        let context = RepresentationContext::default();

        assert!(!context.has_vocabulary());
    }

    #[test]
    fn context_supports_copy_and_thread_safe_sharing() {
        fn assert_traits<T: Copy + Send + Sync>() {}

        assert_traits::<RepresentationContext<'static>>();
    }

    #[test]
    fn context_debug_reports_configuration_only() {
        let context = RepresentationContext::new();

        let diagnostic = format!("{context:?}");

        assert!(diagnostic.contains("RepresentationContext"));

        assert!(diagnostic.contains("has_vocabulary: false"));
    }

    #[test]
    fn empty_context_matches_enabled_handcrafted_routes() {
        let context = RepresentationContext::new();

        for kind in RepresentationKind::iter() {
            let expected = kind.is_enabled() && kind.is_handcrafted();

            assert_eq!(context.validate_for(kind).is_ok(), expected,);
        }
    }

    #[test]
    fn context_validation_matches_experiment_routing() {
        let context = RepresentationContext::new();

        for experiment in ExperimentId::iter() {
            assert_eq!(
                context.validate_for_experiment(experiment).is_ok(),
                context.validate_for(experiment.representation(),).is_ok(),
            );
        }
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn vocabulary_context_borrows_original_vocabulary() {
        let vocabulary = fixture_vocabulary();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        assert!(context.has_vocabulary());

        assert!(core::ptr::eq(context.vocabulary().unwrap(), &vocabulary,));
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn vocabulary_context_preserves_digest() {
        let vocabulary = fixture_vocabulary();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        assert_eq!(context.vocabulary_digest(), Some(vocabulary.digest()),);
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn empty_context_has_no_vocabulary_digest() {
        let context = RepresentationContext::new();

        assert_eq!(context.vocabulary_digest(), None,);
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn neural_context_requires_vocabulary() {
        let context = RepresentationContext::new();

        assert!(matches!(
            context.require_vocabulary(),
            Err(RepresentationError::MissingVocabulary),
        ));
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn populated_context_supports_neural_route() {
        let vocabulary = fixture_vocabulary();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        assert!(
            context
                .validate_for(RepresentationKind::SequencePair,)
                .is_ok()
        );
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn empty_vocabulary_is_a_valid_neural_configuration() {
        let vocabulary = Vocabulary::empty();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        assert!(
            context
                .validate_for(RepresentationKind::SequencePair,)
                .is_ok()
        );
    }

    // ------------------------------------------------------------
    // Disabled route handling
    // ------------------------------------------------------------

    #[test]
    fn disabled_routes_return_configuration_errors() {
        let context = RepresentationContext::new();

        for kind in RepresentationKind::iter() {
            if kind.is_enabled() {
                continue;
            }

            let result =
                represent_pair(kind, FIRST_SOURCE, SECOND_SOURCE, &context);

            assert!(matches!(
                result,
                Err(
                    RepresentationError::DisabledRoute {
                        representation,
                    }
                ) if representation == kind,
            ));
        }
    }

    #[test]
    fn disabled_byte_routes_precede_utf8_validation() {
        let context = RepresentationContext::new();

        for kind in RepresentationKind::iter() {
            if kind.is_enabled() {
                continue;
            }

            let result = represent_pair_bytes(kind, &[0xFF], &[0xFF], &context);

            assert!(matches!(
                result,
                Err(
                    RepresentationError::DisabledRoute {
                        representation,
                    }
                ) if representation == kind,
            ));
        }
    }

    #[test]
    fn disabled_feature_routes_precede_numeric_validation() {
        for kind in RepresentationKind::iter() {
            if kind.is_enabled() {
                continue;
            }

            let result = represent_features(kind, &[f64::NAN]);

            assert!(matches!(
                result,
                Err(
                    RepresentationError::DisabledRoute {
                        representation,
                    }
                ) if representation == kind,
            ));
        }
    }

    #[test]
    fn disabled_experiments_preserve_representation_identity() {
        let context = RepresentationContext::new();

        for experiment in ExperimentId::iter() {
            let kind = experiment.representation();

            if kind.is_enabled() {
                continue;
            }

            let result = represent_experiment(
                experiment,
                FIRST_SOURCE,
                SECOND_SOURCE,
                &context,
            );

            assert!(matches!(
                result,
                Err(
                    RepresentationError::DisabledRoute {
                        representation,
                    }
                ) if representation == kind,
            ));
        }
    }

    // ------------------------------------------------------------
    // Schema-only compilation
    // ------------------------------------------------------------

    #[cfg(not(any(
        feature = "lexical",
        feature = "structural",
        feature = "hybrid",
        feature = "sequence",
    )))]
    #[test]
    fn schema_only_build_disables_every_route() {
        let context = RepresentationContext::new();

        for kind in RepresentationKind::iter() {
            assert!(context.validate_for(kind).is_err());
        }

        assert!(fixture_inputs().is_empty());
    }

    #[cfg(not(any(
        feature = "lexical",
        feature = "structural",
        feature = "hybrid",
        feature = "sequence",
    )))]
    #[test]
    fn schema_only_build_preserves_all_experiment_identifiers() {
        assert_eq!(ExperimentId::iter().count(), 10,);

        assert_eq!(RepresentationKind::iter().count(), 4,);
    }

    // ------------------------------------------------------------
    // Unified representation metadata
    // ------------------------------------------------------------

    #[test]
    fn fixture_count_matches_enabled_representation_count() {
        let expected = RepresentationKind::iter()
            .filter(|kind| kind.is_enabled())
            .count();

        assert_eq!(fixture_inputs().len(), expected,);
    }

    #[test]
    fn every_constructed_input_has_an_enabled_kind() {
        for input in fixture_inputs() {
            assert!(input.kind().is_enabled());
        }
    }

    #[test]
    fn model_input_names_match_canonical_schema() {
        for input in fixture_inputs() {
            assert_eq!(input.name(), input.kind().name(),);
        }
    }

    #[test]
    fn handcrafted_and_sequence_categories_are_exclusive() {
        for input in fixture_inputs() {
            assert_ne!(input.is_handcrafted(), input.is_sequence(),);
        }
    }

    #[test]
    fn feature_counts_match_canonical_schema() {
        for input in fixture_inputs() {
            assert_eq!(input.feature_count(), input.kind().feature_count(),);
        }
    }

    #[test]
    fn feature_identities_match_canonical_schema() {
        for input in fixture_inputs() {
            assert_eq!(input.features(), features_for(input.kind()),);
        }
    }

    #[test]
    fn reported_payload_sizes_match_independent_fixture() {
        for input in fixture_inputs() {
            let expected = match input.kind() {
                RepresentationKind::Lexical => 88,

                RepresentationKind::Structural => 88,

                RepresentationKind::Hybrid => 176,

                RepresentationKind::SequencePair => 2048,
            };

            assert_eq!(input.payload_bytes(), expected,);
        }
    }

    #[test]
    fn native_size_matches_rust_type_size() {
        assert_eq!(
            MODEL_INPUT_NATIVE_BYTES,
            core::mem::size_of::<ModelInput>(),
        );
    }

    #[test]
    fn native_alignment_matches_rust_type_alignment() {
        assert_eq!(
            MODEL_INPUT_NATIVE_ALIGNMENT,
            core::mem::align_of::<ModelInput>(),
        );
    }

    #[test]
    fn native_enum_storage_accommodates_each_payload() {
        for input in fixture_inputs() {
            assert!(input.native_bytes() >= input.payload_bytes());

            assert_eq!(input.native_bytes(), core::mem::size_of_val(&input),);
        }
    }

    #[test]
    fn all_inputs_report_same_native_enum_size() {
        for input in fixture_inputs() {
            assert_eq!(input.native_bytes(), MODEL_INPUT_NATIVE_BYTES,);
        }
    }

    #[test]
    fn unified_inputs_are_thread_safe() {
        fn assert_traits<T: Send + Sync>() {}

        assert_traits::<ModelInput>();
    }

    #[test]
    fn cloning_preserves_complete_representation() {
        for input in fixture_inputs() {
            assert_eq!(input.clone(), input,);
        }
    }

    // ------------------------------------------------------------
    // Representation compatibility
    // ------------------------------------------------------------

    #[test]
    fn every_input_matches_its_own_kind() {
        for input in fixture_inputs() {
            assert!(input.matches_kind(input.kind()));
        }
    }

    #[test]
    fn every_input_rejects_different_kinds() {
        for input in fixture_inputs() {
            for kind in RepresentationKind::iter() {
                assert_eq!(input.matches_kind(kind), input.kind() == kind,);
            }
        }
    }

    #[test]
    fn representation_validation_is_exhaustive() {
        for input in fixture_inputs() {
            for expected in RepresentationKind::iter() {
                let result = input.validate_kind(expected);

                if expected == input.kind() {
                    assert!(result.is_ok());
                } else {
                    assert!(matches!(
                        result,
                        Err(
                            RepresentationError::
                                RepresentationMismatch {
                                    expected: reported,
                                    actual,
                                }
                        ) if reported == expected
                            && actual == input.kind(),
                    ));
                }
            }
        }
    }

    #[test]
    fn model_family_compatibility_matches_schema() {
        for input in fixture_inputs() {
            for model in ModelFamily::iter() {
                assert_eq!(
                    input.supports_model(model),
                    input.kind().supports_model(model),
                );
            }
        }
    }

    #[test]
    fn experimental_compatibility_is_exhaustive() {
        for input in fixture_inputs() {
            for experiment in ExperimentId::iter() {
                let expected = input.kind() == experiment.representation();

                assert_eq!(input.supports_experiment(experiment), expected,);

                assert_eq!(
                    input.validate_for_experiment(experiment).is_ok(),
                    expected,
                );
            }
        }
    }

    #[test]
    fn compatible_experiment_iterator_preserves_order() {
        for input in fixture_inputs() {
            let expected = ExperimentId::iter().filter(|experiment| {
                experiment.representation() == input.kind()
            });

            assert!(input.compatible_experiments().eq(expected));
        }
    }

    #[test]
    fn compatible_model_iterator_preserves_order() {
        for input in fixture_inputs() {
            let expected = ModelFamily::iter()
                .filter(|&model| input.kind().supports_model(model));

            assert!(input.compatible_models().eq(expected));
        }
    }

    #[test]
    fn handcrafted_inputs_support_three_model_families() {
        for input in fixture_inputs() {
            if input.is_handcrafted() {
                assert_eq!(input.compatible_models().count(), 3,);

                assert_eq!(input.compatible_experiments().count(), 3,);
            }
        }
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn neural_inputs_support_only_e10() {
        let input = sequence_fixture();

        assert!(input.compatible_experiments().eq([ExperimentId::E10]));

        assert!(input.compatible_models().eq([ModelFamily::SiameseCnn]));
    }

    #[cfg(all(feature = "lexical", feature = "structural",))]
    #[test]
    fn equal_dimensions_do_not_imply_compatibility() {
        let lexical = lexical_fixture();

        let structural = structural_fixture();

        assert_eq!(lexical.feature_count(), structural.feature_count(),);

        assert_eq!(lexical.as_features(), structural.as_features(),);

        assert_ne!(lexical, structural);

        assert!(
            lexical
                .validate_kind(RepresentationKind::Structural,)
                .is_err()
        );

        assert!(
            structural
                .validate_kind(RepresentationKind::Lexical,)
                .is_err()
        );
    }

    // ------------------------------------------------------------
    // Numerical feature access
    // ------------------------------------------------------------

    #[test]
    fn numerical_slice_availability_matches_input_category() {
        for input in fixture_inputs() {
            assert_eq!(input.as_features().is_some(), input.is_handcrafted(),);
        }
    }

    #[test]
    fn numerical_slice_dimensions_match_schema() {
        for input in fixture_inputs() {
            assert_eq!(
                input.as_features().map(<[f64]>::len),
                input.feature_count(),
            );
        }
    }

    #[test]
    fn local_feature_access_matches_numerical_storage() {
        for input in fixture_inputs() {
            if let Some(values) = input.as_features() {
                for (index, &value) in values.iter().enumerate() {
                    assert_eq!(input.get_feature(index), Some(value),);
                }
            }
        }
    }

    #[test]
    fn out_of_bounds_local_feature_access_returns_none() {
        for input in fixture_inputs() {
            for index in [22, 100, usize::MAX] {
                assert_eq!(input.get_feature(index), None,);
            }
        }
    }

    #[test]
    fn canonical_feature_membership_is_exhaustive() {
        for input in fixture_inputs() {
            for feature in CanonicalFeature::iter() {
                let expected = feature.index_in(input.kind()).is_some();

                assert_eq!(input.contains_feature(feature), expected,);

                assert_eq!(input.feature(feature).is_some(), expected,);
            }
        }
    }

    #[test]
    fn feature_entries_preserve_canonical_order() {
        for input in fixture_inputs() {
            assert!(
                input
                    .feature_entries()
                    .map(|(feature, _)| feature)
                    .eq(input.features().iter().copied())
            );
        }
    }

    #[test]
    fn feature_entries_preserve_numerical_values() {
        for input in fixture_inputs() {
            assert!(
                input
                    .feature_entries()
                    .map(|(_, value)| value.to_bits())
                    .eq(input
                        .as_features()
                        .unwrap_or_default()
                        .iter()
                        .map(|value| value.to_bits()),)
            );
        }
    }

    #[test]
    fn feature_entry_iterator_has_exact_cardinality() {
        for input in fixture_inputs() {
            assert_eq!(
                input.feature_entries().len(),
                input.feature_count().unwrap_or(0),
            );
        }
    }

    #[test]
    fn feature_entry_iterator_supports_reverse_traversal() {
        for input in fixture_inputs() {
            assert!(
                input
                    .feature_entries()
                    .rev()
                    .map(|(feature, _)| feature)
                    .eq(input.features().iter().rev().copied(),)
            );
        }
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn neural_inputs_do_not_expose_handcrafted_values() {
        let input = sequence_fixture();

        assert_eq!(input.as_features(), None);

        assert_eq!(input.feature_count(), None);

        assert_eq!(input.get_feature(0), None);

        assert_eq!(input.feature_entries().len(), 0);

        assert!(input.features().is_empty());
    }

    #[cfg(feature = "structural")]
    #[test]
    fn structural_feature_access_preserves_global_offset() {
        let mut values = [0.0; 11];

        values[0] = 0.25;
        values[10] = 0.75;

        let input = represent_features(RepresentationKind::Structural, &values)
            .unwrap();

        assert_eq!(input.feature(CanonicalFeature::AstNodeCosine), Some(0.25),);

        assert_eq!(
            input.feature(CanonicalFeature::AstOperatorCosine,),
            Some(0.75),
        );

        assert_eq!(input.feature(CanonicalFeature::TokenCosine), None,);
    }

    #[cfg(feature = "hybrid")]
    #[test]
    fn hybrid_feature_access_preserves_component_boundary() {
        let mut values = [0.0; 22];

        values[10] = 0.25;
        values[11] = 0.75;

        let input =
            represent_features(RepresentationKind::Hybrid, &values).unwrap();

        assert_eq!(input.feature(CanonicalFeature::LineDifference), Some(0.25),);

        assert_eq!(input.feature(CanonicalFeature::AstNodeCosine), Some(0.75),);
    }

    // ------------------------------------------------------------
    // Precomputed numerical construction
    // ------------------------------------------------------------

    #[test]
    fn valid_numerical_vectors_construct_enabled_inputs() {
        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            let Some(count) = kind.feature_count() else {
                continue;
            };

            let values = vec![0.5; count];

            let input = represent_features(kind, &values).unwrap();

            assert_eq!(input.kind(), kind);

            assert_eq!(input.as_features(), Some(values.as_slice()),);
        }
    }

    #[test]
    fn every_handcrafted_dimension_is_validated() {
        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            let Some(expected) = kind.feature_count() else {
                continue;
            };

            for dimension in 0..=44 {
                let values = vec![0.5; dimension];

                assert_eq!(
                    represent_features(kind, &values,).is_ok(),
                    dimension == expected,
                );
            }
        }
    }

    #[test]
    fn every_feature_accepts_inclusive_boundaries() {
        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            let Some(count) = kind.feature_count() else {
                continue;
            };

            for value in [0.0, 0.5, 1.0] {
                let values = vec![value; count];

                assert!(represent_features(kind, &values).is_ok());
            }
        }
    }

    #[test]
    fn every_feature_position_rejects_nonfinite_values() {
        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            let Some(count) = kind.feature_count() else {
                continue;
            };

            for position in 0..count {
                for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                    let mut values = vec![0.5; count];

                    values[position] = invalid;

                    assert!(represent_features(kind, &values,).is_err());
                }
            }
        }
    }

    #[test]
    fn every_feature_position_rejects_out_of_domain_values() {
        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            let Some(count) = kind.feature_count() else {
                continue;
            };

            for position in 0..count {
                for invalid in [-0.01, 1.01] {
                    let mut values = vec![0.5; count];

                    values[position] = invalid;

                    assert!(represent_features(kind, &values,).is_err());
                }
            }
        }
    }

    #[test]
    fn numerical_dimensions_precede_feature_validation() {
        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            let Some(count) = kind.feature_count() else {
                continue;
            };

            let values = vec![f64::NAN; count + 1];

            assert!(matches!(
                represent_features(kind, &values),
                Err(RepresentationError::InvalidFeatureCount { .. }),
            ));
        }
    }

    #[test]
    fn negative_zero_is_preserved_bitwise() {
        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            let Some(count) = kind.feature_count() else {
                continue;
            };

            let values = vec![-0.0_f64; count];

            let input = represent_features(kind, &values).unwrap();

            assert!(
                input
                    .as_features()
                    .unwrap()
                    .iter()
                    .all(|value| { value.to_bits() == (-0.0_f64).to_bits() },)
            );
        }
    }

    #[test]
    fn numerical_construction_preserves_all_feature_bits() {
        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            let Some(count) = kind.feature_count() else {
                continue;
            };

            let values: Vec<f64> = (0..count)
                .map(|index| index as f64 / count as f64)
                .collect();

            let input = represent_features(kind, &values).unwrap();

            assert!(
                input
                    .as_features()
                    .unwrap()
                    .iter()
                    .map(|value| value.to_bits())
                    .eq(values.iter().map(|value| value.to_bits()),)
            );
        }
    }

    #[test]
    fn numerical_input_outlives_original_values() {
        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            let Some(count) = kind.feature_count() else {
                continue;
            };

            let input = {
                let values = vec![0.5; count];

                represent_features(kind, &values).unwrap()
            };

            assert_eq!(input.get_feature(0), Some(0.5),);
        }
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn sequence_route_rejects_floating_point_vectors() {
        for count in [0, 11, 22, 1024, 2048] {
            let values = vec![0.5; count];

            assert!(
                represent_features(RepresentationKind::SequencePair, &values,)
                    .is_err()
            );
        }
    }

    // ------------------------------------------------------------
    // Experiment-based numerical construction
    // ------------------------------------------------------------

    #[test]
    fn experimental_features_select_required_representation() {
        for experiment in ExperimentId::iter() {
            let kind = experiment.representation();

            if !kind.is_enabled() {
                continue;
            }

            let Some(count) = kind.feature_count() else {
                continue;
            };

            let input =
                represent_experiment_features(experiment, &vec![0.5; count])
                    .unwrap();

            assert_eq!(input.kind(), kind);

            assert!(input.supports_experiment(experiment));
        }
    }

    #[test]
    fn experiment_identifier_features_match_typed_route() {
        for experiment in ExperimentId::iter() {
            let kind = experiment.representation();

            if !kind.is_enabled() {
                continue;
            }

            let Some(count) = kind.feature_count() else {
                continue;
            };

            let values = vec![0.5; count];

            let typed =
                represent_experiment_features(experiment, &values).unwrap();

            let named =
                represent_experiment_id_features(experiment.id(), &values)
                    .unwrap();

            assert_eq!(typed, named);
        }
    }

    #[test]
    fn invalid_experiment_ids_precede_numeric_validation() {
        for identifier in ["", "E00", "E11", "e01", " E01", "E01 "] {
            let result =
                represent_experiment_id_features(identifier, &[f64::NAN]);

            assert!(matches!(
                result,
                Err(RepresentationError::InvalidExperiment),
            ));
        }
    }

    // ------------------------------------------------------------
    // Typed lexical access
    // ------------------------------------------------------------

    #[cfg(feature = "lexical")]
    #[test]
    fn lexical_conversion_preserves_typed_representation() {
        let typed = LexicalInput::try_from([0.5; 11]).unwrap();

        let unified = ModelInput::from(typed);

        assert_eq!(unified.as_lexical(), Some(&typed),);

        assert_eq!(unified.into_lexical().unwrap(), typed,);
    }

    #[cfg(feature = "lexical")]
    #[test]
    fn lexical_try_from_round_trip_is_lossless() {
        let typed = LexicalInput::try_from([0.25; 11]).unwrap();

        let recovered =
            LexicalInput::try_from(ModelInput::from(typed)).unwrap();

        assert_eq!(typed, recovered);
    }

    #[cfg(feature = "lexical")]
    #[test]
    fn lexical_accessor_rejects_other_representations() {
        for input in fixture_inputs() {
            assert_eq!(
                input.as_lexical().is_some(),
                input.kind() == RepresentationKind::Lexical,
            );
        }
    }

    #[cfg(feature = "lexical")]
    #[test]
    fn lexical_consuming_accessor_validates_identity() {
        for input in fixture_inputs() {
            let expected = input.kind() == RepresentationKind::Lexical;

            assert_eq!(input.into_lexical().is_ok(), expected,);
        }
    }

    // ------------------------------------------------------------
    // Typed structural access
    // ------------------------------------------------------------

    #[cfg(feature = "structural")]
    #[test]
    fn structural_conversion_preserves_typed_representation() {
        let typed = StructuralInput::try_from([0.5; 11]).unwrap();

        let unified = ModelInput::from(typed);

        assert_eq!(unified.as_structural(), Some(&typed),);

        assert_eq!(unified.into_structural().unwrap(), typed,);
    }

    #[cfg(feature = "structural")]
    #[test]
    fn structural_try_from_round_trip_is_lossless() {
        let typed = StructuralInput::try_from([0.75; 11]).unwrap();

        let recovered =
            StructuralInput::try_from(ModelInput::from(typed)).unwrap();

        assert_eq!(typed, recovered);
    }

    #[cfg(feature = "structural")]
    #[test]
    fn structural_accessor_rejects_other_representations() {
        for input in fixture_inputs() {
            assert_eq!(
                input.as_structural().is_some(),
                input.kind() == RepresentationKind::Structural,
            );
        }
    }

    #[cfg(feature = "structural")]
    #[test]
    fn structural_consuming_accessor_validates_identity() {
        for input in fixture_inputs() {
            let expected = input.kind() == RepresentationKind::Structural;

            assert_eq!(input.into_structural().is_ok(), expected,);
        }
    }

    // ------------------------------------------------------------
    // Typed hybrid access
    // ------------------------------------------------------------

    #[cfg(feature = "hybrid")]
    #[test]
    fn hybrid_conversion_preserves_typed_representation() {
        let typed = HybridInput::try_from([0.5; 22]).unwrap();

        let unified = ModelInput::from(typed);

        assert_eq!(unified.as_hybrid(), Some(&typed),);

        assert_eq!(unified.into_hybrid().unwrap(), typed,);
    }

    #[cfg(feature = "hybrid")]
    #[test]
    fn hybrid_try_from_round_trip_is_lossless() {
        let typed = HybridInput::try_from([0.75; 22]).unwrap();

        let recovered = HybridInput::try_from(ModelInput::from(typed)).unwrap();

        assert_eq!(typed, recovered);
    }

    #[cfg(feature = "hybrid")]
    #[test]
    fn hybrid_accessor_rejects_other_representations() {
        for input in fixture_inputs() {
            assert_eq!(
                input.as_hybrid().is_some(),
                input.kind() == RepresentationKind::Hybrid,
            );
        }
    }

    #[cfg(feature = "hybrid")]
    #[test]
    fn hybrid_consuming_accessor_validates_identity() {
        for input in fixture_inputs() {
            let expected = input.kind() == RepresentationKind::Hybrid;

            assert_eq!(input.into_hybrid().is_ok(), expected,);
        }
    }

    // ------------------------------------------------------------
    // Typed neural access
    // ------------------------------------------------------------

    #[cfg(feature = "sequence")]
    #[test]
    fn sequence_conversion_preserves_complete_encoded_pair() {
        let vocabulary = fixture_vocabulary();

        let typed =
            EncodedPair::from_sources(FIRST_SOURCE, SECOND_SOURCE, &vocabulary)
                .unwrap();

        let unified = ModelInput::from(typed.clone());

        assert_eq!(unified.as_sequence_pair(), Some(&typed),);

        assert_eq!(unified.into_sequence_pair().unwrap(), typed,);
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn sequence_try_from_round_trip_is_lossless() {
        let input = sequence_fixture();

        let expected = input.as_sequence_pair().unwrap().clone();

        let recovered = EncodedPair::try_from(input).unwrap();

        assert_eq!(expected, recovered);
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn sequence_accessor_rejects_other_representations() {
        for input in fixture_inputs() {
            assert_eq!(
                input.as_sequence_pair().is_some(),
                input.kind() == RepresentationKind::SequencePair,
            );
        }
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn sequence_consuming_accessor_validates_identity() {
        for input in fixture_inputs() {
            let expected = input.kind() == RepresentationKind::SequencePair;

            assert_eq!(input.into_sequence_pair().is_ok(), expected,);
        }
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn vocabulary_identity_is_exposed_only_for_neural_inputs() {
        for input in fixture_inputs() {
            assert_eq!(
                input.vocabulary_digest().is_some(),
                input.is_sequence(),
            );
        }
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn unified_neural_input_preserves_vocabulary_identity() {
        let vocabulary = fixture_vocabulary();

        let pair = EncodedPair::empty(&vocabulary);

        let input = ModelInput::from(pair);

        assert_eq!(input.vocabulary_digest(), Some(vocabulary.digest()),);
    }

    // ------------------------------------------------------------
    // Lexical extraction dispatch
    // ------------------------------------------------------------

    #[cfg(feature = "lexical")]
    #[test]
    fn lexical_dispatch_matches_direct_extraction() {
        let context = RepresentationContext::new();

        let expected = represent_lexical(FIRST_SOURCE, SECOND_SOURCE).unwrap();

        let actual = represent_pair(
            RepresentationKind::Lexical,
            FIRST_SOURCE,
            SECOND_SOURCE,
            &context,
        )
        .unwrap();

        assert_eq!(actual.as_lexical(), Some(&expected),);
    }

    #[cfg(feature = "lexical")]
    #[test]
    fn lexical_byte_dispatch_matches_direct_extraction() {
        let context = RepresentationContext::new();

        let expected = represent_lexical_bytes(
            FIRST_SOURCE.as_bytes(),
            SECOND_SOURCE.as_bytes(),
        )
        .unwrap();

        let actual = represent_pair_bytes(
            RepresentationKind::Lexical,
            FIRST_SOURCE.as_bytes(),
            SECOND_SOURCE.as_bytes(),
            &context,
        )
        .unwrap();

        assert_eq!(actual.as_lexical(), Some(&expected),);
    }

    #[cfg(feature = "lexical")]
    #[test]
    fn lexical_dispatch_does_not_require_python_syntax() {
        let context = RepresentationContext::new();

        assert!(
            represent_pair(
                RepresentationKind::Lexical,
                "x = (",
                "y = (",
                &context,
            )
            .is_ok()
        );
    }

    #[cfg(feature = "lexical")]
    #[test]
    fn lexical_dispatch_accepts_empty_fragments() {
        let context = RepresentationContext::new();

        assert!(
            represent_pair(RepresentationKind::Lexical, "", "", &context,)
                .is_ok()
        );
    }

    // ------------------------------------------------------------
    // Structural extraction dispatch
    // ------------------------------------------------------------

    #[cfg(feature = "structural")]
    #[test]
    fn structural_dispatch_matches_direct_extraction() {
        let context = RepresentationContext::new();

        let expected =
            represent_structural(FIRST_SOURCE, SECOND_SOURCE).unwrap();

        let actual = represent_pair(
            RepresentationKind::Structural,
            FIRST_SOURCE,
            SECOND_SOURCE,
            &context,
        )
        .unwrap();

        assert_eq!(actual.as_structural(), Some(&expected),);
    }

    #[cfg(feature = "structural")]
    #[test]
    fn structural_byte_dispatch_matches_direct_extraction() {
        let context = RepresentationContext::new();

        let expected = represent_structural_bytes(
            FIRST_SOURCE.as_bytes(),
            SECOND_SOURCE.as_bytes(),
        )
        .unwrap();

        let actual = represent_pair_bytes(
            RepresentationKind::Structural,
            FIRST_SOURCE.as_bytes(),
            SECOND_SOURCE.as_bytes(),
            &context,
        )
        .unwrap();

        assert_eq!(actual.as_structural(), Some(&expected),);
    }

    #[cfg(feature = "structural")]
    #[test]
    fn structural_dispatch_rejects_invalid_python() {
        let context = RepresentationContext::new();

        assert!(
            represent_pair(
                RepresentationKind::Structural,
                "x = (",
                "y = (",
                &context,
            )
            .is_err()
        );
    }

    #[cfg(feature = "structural")]
    #[test]
    fn structural_dispatch_rejects_empty_fragments() {
        let context = RepresentationContext::new();

        assert!(
            represent_pair(
                RepresentationKind::Structural,
                "",
                SECOND_SOURCE,
                &context,
            )
            .is_err()
        );
    }

    // ------------------------------------------------------------
    // Hybrid extraction dispatch
    // ------------------------------------------------------------

    #[cfg(feature = "hybrid")]
    #[test]
    fn hybrid_dispatch_matches_direct_extraction() {
        let context = RepresentationContext::new();

        let expected = represent_hybrid(FIRST_SOURCE, SECOND_SOURCE).unwrap();

        let actual = represent_pair(
            RepresentationKind::Hybrid,
            FIRST_SOURCE,
            SECOND_SOURCE,
            &context,
        )
        .unwrap();

        assert_eq!(actual.as_hybrid(), Some(&expected),);
    }

    #[cfg(feature = "hybrid")]
    #[test]
    fn hybrid_byte_dispatch_matches_direct_extraction() {
        let context = RepresentationContext::new();

        let expected = represent_hybrid_bytes(
            FIRST_SOURCE.as_bytes(),
            SECOND_SOURCE.as_bytes(),
        )
        .unwrap();

        let actual = represent_pair_bytes(
            RepresentationKind::Hybrid,
            FIRST_SOURCE.as_bytes(),
            SECOND_SOURCE.as_bytes(),
            &context,
        )
        .unwrap();

        assert_eq!(actual.as_hybrid(), Some(&expected),);
    }

    #[cfg(feature = "hybrid")]
    #[test]
    fn hybrid_dispatch_preserves_independent_component_values() {
        let context = RepresentationContext::new();

        let lexical = represent_pair(
            RepresentationKind::Lexical,
            FIRST_SOURCE,
            SECOND_SOURCE,
            &context,
        )
        .unwrap();

        let structural = represent_pair(
            RepresentationKind::Structural,
            FIRST_SOURCE,
            SECOND_SOURCE,
            &context,
        )
        .unwrap();

        let hybrid = represent_pair(
            RepresentationKind::Hybrid,
            FIRST_SOURCE,
            SECOND_SOURCE,
            &context,
        )
        .unwrap();

        let expected = lexical
            .as_features()
            .unwrap()
            .iter()
            .chain(structural.as_features().unwrap().iter())
            .map(|value| value.to_bits());

        assert!(
            hybrid
                .as_features()
                .unwrap()
                .iter()
                .map(|value| value.to_bits())
                .eq(expected)
        );
    }

    #[cfg(feature = "hybrid")]
    #[test]
    fn hybrid_dispatch_rejects_invalid_python() {
        let context = RepresentationContext::new();

        assert!(
            represent_pair(
                RepresentationKind::Hybrid,
                "x = (",
                "y = (",
                &context,
            )
            .is_err()
        );
    }

    // ------------------------------------------------------------
    // Neural extraction dispatch
    // ------------------------------------------------------------

    #[cfg(feature = "sequence")]
    #[test]
    fn neural_dispatch_matches_direct_extraction() {
        let vocabulary = fixture_vocabulary();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        let expected =
            represent_sequence_pair(FIRST_SOURCE, SECOND_SOURCE, &vocabulary)
                .unwrap();

        let actual = represent_pair(
            RepresentationKind::SequencePair,
            FIRST_SOURCE,
            SECOND_SOURCE,
            &context,
        )
        .unwrap();

        assert_eq!(actual.as_sequence_pair(), Some(&expected),);
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn neural_byte_dispatch_matches_direct_extraction() {
        let vocabulary = fixture_vocabulary();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        let expected = represent_sequence_pair_bytes(
            FIRST_SOURCE.as_bytes(),
            SECOND_SOURCE.as_bytes(),
            &vocabulary,
        )
        .unwrap();

        let actual = represent_pair_bytes(
            RepresentationKind::SequencePair,
            FIRST_SOURCE.as_bytes(),
            SECOND_SOURCE.as_bytes(),
            &context,
        )
        .unwrap();

        assert_eq!(actual.as_sequence_pair(), Some(&expected),);
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn neural_dispatch_requires_frozen_vocabulary() {
        let context = RepresentationContext::new();

        let result = represent_pair(
            RepresentationKind::SequencePair,
            FIRST_SOURCE,
            SECOND_SOURCE,
            &context,
        );

        assert!(matches!(
            result,
            Err(RepresentationError::MissingVocabulary),
        ));
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn missing_vocabulary_precedes_source_validation() {
        let context = RepresentationContext::new();

        let result = represent_pair_bytes(
            RepresentationKind::SequencePair,
            &[0xFF],
            &[0xFF],
            &context,
        );

        assert!(matches!(
            result,
            Err(RepresentationError::MissingVocabulary),
        ));
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn neural_dispatch_does_not_require_python_syntax() {
        let vocabulary = fixture_vocabulary();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        assert!(
            represent_pair(
                RepresentationKind::SequencePair,
                "x = (",
                "y = (",
                &context,
            )
            .is_ok()
        );
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn neural_dispatch_accepts_empty_fragments() {
        let vocabulary = fixture_vocabulary();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        let input =
            represent_pair(RepresentationKind::SequencePair, "", "", &context)
                .unwrap();

        assert!(input.as_sequence_pair().unwrap().is_empty());
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn neural_dispatch_preserves_independent_fixture() {
        let vocabulary = fixture_vocabulary();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        let input = represent_pair(
            RepresentationKind::SequencePair,
            "x = 1",
            "y = 2",
            &context,
        )
        .unwrap();

        let pair = input.as_sequence_pair().unwrap();

        assert_eq!(pair.first().retained_ids(), &[2, 4, 3],);

        assert_eq!(pair.second().retained_ids(), &[2, 4, 3],);

        assert_eq!(pair.total_valid_window_count(), 2,);
    }

    // ------------------------------------------------------------
    // Experimental source dispatch
    // ------------------------------------------------------------

    #[test]
    fn invalid_experiment_ids_are_rejected_before_extraction() {
        let context = RepresentationContext::new();

        for identifier in
            ["", "E00", "E11", "e01", "E001", " E01", "E01 ", "unknown"]
        {
            let result = represent_experiment_id(
                identifier,
                FIRST_SOURCE,
                SECOND_SOURCE,
                &context,
            );

            assert!(matches!(
                result,
                Err(RepresentationError::InvalidExperiment),
            ));
        }
    }

    #[test]
    fn invalid_experiment_ids_precede_byte_validation() {
        let context = RepresentationContext::new();

        let result = represent_experiment_id_bytes(
            "invalid",
            &[0xFF],
            &[0xFF],
            &context,
        );

        assert!(matches!(
            result,
            Err(RepresentationError::InvalidExperiment),
        ));
    }

    #[test]
    fn every_enabled_experiment_selects_its_representation() {
        #[cfg(feature = "sequence")]
        let vocabulary = fixture_vocabulary();

        #[cfg(feature = "sequence")]
        let context = RepresentationContext::with_vocabulary(&vocabulary);

        #[cfg(not(feature = "sequence"))]
        let context = RepresentationContext::new();

        for experiment in ExperimentId::iter() {
            let kind = experiment.representation();

            if !kind.is_enabled() {
                continue;
            }

            let input = represent_experiment(
                experiment,
                FIRST_SOURCE,
                SECOND_SOURCE,
                &context,
            )
            .unwrap();

            assert_eq!(input.kind(), kind);

            assert!(input.supports_experiment(experiment));

            assert!(input.supports_model(experiment.model_family(),));
        }
    }

    #[test]
    fn experiment_id_dispatch_matches_typed_dispatch() {
        #[cfg(feature = "sequence")]
        let vocabulary = fixture_vocabulary();

        #[cfg(feature = "sequence")]
        let context = RepresentationContext::with_vocabulary(&vocabulary);

        #[cfg(not(feature = "sequence"))]
        let context = RepresentationContext::new();

        for experiment in ExperimentId::iter() {
            if !experiment.representation().is_enabled() {
                continue;
            }

            let typed = represent_experiment(
                experiment,
                FIRST_SOURCE,
                SECOND_SOURCE,
                &context,
            )
            .unwrap();

            let named = represent_experiment_id(
                experiment.id(),
                FIRST_SOURCE,
                SECOND_SOURCE,
                &context,
            )
            .unwrap();

            assert_eq!(typed, named);
        }
    }

    #[test]
    fn experimental_byte_dispatch_matches_text_dispatch() {
        #[cfg(feature = "sequence")]
        let vocabulary = fixture_vocabulary();

        #[cfg(feature = "sequence")]
        let context = RepresentationContext::with_vocabulary(&vocabulary);

        #[cfg(not(feature = "sequence"))]
        let context = RepresentationContext::new();

        for experiment in ExperimentId::iter() {
            if !experiment.representation().is_enabled() {
                continue;
            }

            let text = represent_experiment(
                experiment,
                FIRST_SOURCE,
                SECOND_SOURCE,
                &context,
            )
            .unwrap();

            let bytes = represent_experiment_bytes(
                experiment,
                FIRST_SOURCE.as_bytes(),
                SECOND_SOURCE.as_bytes(),
                &context,
            )
            .unwrap();

            let named_bytes = represent_experiment_id_bytes(
                experiment.id(),
                FIRST_SOURCE.as_bytes(),
                SECOND_SOURCE.as_bytes(),
                &context,
            )
            .unwrap();

            assert_eq!(text, bytes);
            assert_eq!(text, named_bytes);
        }
    }

    // ------------------------------------------------------------
    // Factorial experiment independence
    // ------------------------------------------------------------

    #[test]
    fn model_family_selection_does_not_change_representation() {
        let context = RepresentationContext::new();

        let groups = [
            [ExperimentId::E01, ExperimentId::E02, ExperimentId::E03],
            [ExperimentId::E04, ExperimentId::E05, ExperimentId::E06],
            [ExperimentId::E07, ExperimentId::E08, ExperimentId::E09],
        ];

        for experiments in groups {
            let kind = experiments[0].representation();

            if !kind.is_enabled() {
                continue;
            }

            let expected = represent_experiment(
                experiments[0],
                FIRST_SOURCE,
                SECOND_SOURCE,
                &context,
            )
            .unwrap();

            for experiment in experiments {
                let actual = represent_experiment(
                    experiment,
                    FIRST_SOURCE,
                    SECOND_SOURCE,
                    &context,
                )
                .unwrap();

                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn handcrafted_routes_do_not_require_vocabulary() {
        let context = RepresentationContext::new();

        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() || !kind.is_handcrafted() {
                continue;
            }

            assert!(
                represent_pair(kind, FIRST_SOURCE, SECOND_SOURCE, &context,)
                    .is_ok()
            );
        }
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn unused_vocabulary_does_not_modify_handcrafted_inputs() {
        let vocabulary = fixture_vocabulary();

        let empty = RepresentationContext::new();

        let populated = RepresentationContext::with_vocabulary(&vocabulary);

        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() || !kind.is_handcrafted() {
                continue;
            }

            let without =
                represent_pair(kind, FIRST_SOURCE, SECOND_SOURCE, &empty)
                    .unwrap();

            let with =
                represent_pair(kind, FIRST_SOURCE, SECOND_SOURCE, &populated)
                    .unwrap();

            assert_eq!(without, with);
        }
    }

    // ------------------------------------------------------------
    // Source validation and error propagation
    // ------------------------------------------------------------

    #[test]
    fn invalid_first_source_bytes_are_rejected() {
        #[cfg(feature = "sequence")]
        let vocabulary = fixture_vocabulary();

        #[cfg(feature = "sequence")]
        let context = RepresentationContext::with_vocabulary(&vocabulary);

        #[cfg(not(feature = "sequence"))]
        let context = RepresentationContext::new();

        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            assert!(
                represent_pair_bytes(
                    kind,
                    &[0xFF],
                    SECOND_SOURCE.as_bytes(),
                    &context,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn invalid_second_source_bytes_are_rejected() {
        #[cfg(feature = "sequence")]
        let vocabulary = fixture_vocabulary();

        #[cfg(feature = "sequence")]
        let context = RepresentationContext::with_vocabulary(&vocabulary);

        #[cfg(not(feature = "sequence"))]
        let context = RepresentationContext::new();

        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            assert!(
                represent_pair_bytes(
                    kind,
                    FIRST_SOURCE.as_bytes(),
                    &[0xFF],
                    &context,
                )
                .is_err()
            );
        }
    }

    #[test]
    fn oversized_source_is_rejected_by_every_enabled_route() {
        #[cfg(feature = "sequence")]
        let vocabulary = fixture_vocabulary();

        #[cfg(feature = "sequence")]
        let context = RepresentationContext::with_vocabulary(&vocabulary);

        #[cfg(not(feature = "sequence"))]
        let context = RepresentationContext::new();

        let source = "x".repeat(65_537);

        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            assert!(
                represent_pair(kind, &source, SECOND_SOURCE, &context,)
                    .is_err()
            );

            assert!(
                represent_pair(kind, FIRST_SOURCE, &source, &context,).is_err()
            );
        }
    }

    // ------------------------------------------------------------
    // Ownership and deterministic extraction
    // ------------------------------------------------------------

    #[test]
    fn unified_inputs_outlive_original_source_buffers() {
        #[cfg(feature = "sequence")]
        let vocabulary = fixture_vocabulary();

        #[cfg(feature = "sequence")]
        let context = RepresentationContext::with_vocabulary(&vocabulary);

        #[cfg(not(feature = "sequence"))]
        let context = RepresentationContext::new();

        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            let input = {
                let first = String::from(FIRST_SOURCE);

                let second = String::from(SECOND_SOURCE);

                represent_pair(kind, &first, &second, &context).unwrap()
            };

            assert_eq!(input.kind(), kind);
        }
    }

    #[test]
    fn repeated_representation_extraction_is_deterministic() {
        #[cfg(feature = "sequence")]
        let vocabulary = fixture_vocabulary();

        #[cfg(feature = "sequence")]
        let context = RepresentationContext::with_vocabulary(&vocabulary);

        #[cfg(not(feature = "sequence"))]
        let context = RepresentationContext::new();

        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            let expected =
                represent_pair(kind, FIRST_SOURCE, SECOND_SOURCE, &context)
                    .unwrap();

            for _ in 0..8 {
                assert_eq!(
                    represent_pair(
                        kind,
                        FIRST_SOURCE,
                        SECOND_SOURCE,
                        &context,
                    )
                    .unwrap(),
                    expected,
                );
            }
        }
    }

    #[test]
    fn handcrafted_pair_reversal_preserves_numerical_features() {
        let context = RepresentationContext::new();

        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() || !kind.is_handcrafted() {
                continue;
            }

            let first =
                represent_pair(kind, FIRST_SOURCE, SECOND_SOURCE, &context)
                    .unwrap();

            let reversed =
                represent_pair(kind, SECOND_SOURCE, FIRST_SOURCE, &context)
                    .unwrap();

            assert_eq!(first, reversed);
        }
    }

    #[cfg(feature = "sequence")]
    #[test]
    fn neural_pair_reversal_preserves_branch_independence() {
        let vocabulary = fixture_vocabulary();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        let first =
            represent_experiment(ExperimentId::E10, "x", "return y", &context)
                .unwrap()
                .into_sequence_pair()
                .unwrap();

        let reversed =
            represent_experiment(ExperimentId::E10, "return y", "x", &context)
                .unwrap()
                .into_sequence_pair()
                .unwrap();

        assert_eq!(first.into_reversed(), reversed,);
    }

    #[test]
    fn independent_threads_produce_identical_representations() {
        #[cfg(feature = "sequence")]
        let vocabulary = fixture_vocabulary();

        #[cfg(feature = "sequence")]
        let context = RepresentationContext::with_vocabulary(&vocabulary);

        #[cfg(not(feature = "sequence"))]
        let context = RepresentationContext::new();

        for kind in RepresentationKind::iter() {
            if !kind.is_enabled() {
                continue;
            }

            std::thread::scope(|scope| {
                let first = scope.spawn(|| {
                    represent_pair(kind, FIRST_SOURCE, SECOND_SOURCE, &context)
                        .unwrap()
                });

                let second = scope.spawn(|| {
                    represent_pair(kind, FIRST_SOURCE, SECOND_SOURCE, &context)
                        .unwrap()
                });

                assert_eq!(first.join().unwrap(), second.join().unwrap(),);
            });
        }
    }

    // ------------------------------------------------------------
    // Complete experimental architecture
    // ------------------------------------------------------------

    #[cfg(all(
        feature = "lexical",
        feature = "structural",
        feature = "hybrid",
        feature = "sequence",
    ))]
    #[test]
    fn complete_factorial_architecture_is_accessible() {
        let vocabulary = fixture_vocabulary();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        let expected = [
            RepresentationKind::Lexical,
            RepresentationKind::Lexical,
            RepresentationKind::Lexical,
            RepresentationKind::Structural,
            RepresentationKind::Structural,
            RepresentationKind::Structural,
            RepresentationKind::Hybrid,
            RepresentationKind::Hybrid,
            RepresentationKind::Hybrid,
            RepresentationKind::SequencePair,
        ];

        for (experiment, expected_kind) in ExperimentId::iter().zip(expected) {
            let input = represent_experiment(
                experiment,
                FIRST_SOURCE,
                SECOND_SOURCE,
                &context,
            )
            .unwrap();

            assert_eq!(input.kind(), expected_kind,);
        }
    }

    #[cfg(all(
        feature = "lexical",
        feature = "structural",
        feature = "hybrid",
        feature = "sequence",
    ))]
    #[test]
    fn complete_experiment_payload_contract_is_preserved() {
        let vocabulary = fixture_vocabulary();

        let context = RepresentationContext::with_vocabulary(&vocabulary);

        let expected_bytes = [88, 88, 88, 88, 88, 88, 176, 176, 176, 2048];

        for (experiment, expected) in ExperimentId::iter().zip(expected_bytes) {
            let input = represent_experiment(
                experiment,
                FIRST_SOURCE,
                SECOND_SOURCE,
                &context,
            )
            .unwrap();

            assert_eq!(input.payload_bytes(), expected,);
        }
    }
}
