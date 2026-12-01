use crate::{InferenceError, Model, ModelId, Prediction};

#[cfg(feature = "lexical")]
use aivora_representation::LexicalInput;

#[cfg(feature = "structural")]
use aivora_representation::StructuralInput;

#[cfg(feature = "hybrid")]
use aivora_representation::HybridInput;

#[cfg(feature = "sequence")]
use aivora_representation::{EncodedPair, Vocabulary};

impl Model {
    #[cfg(feature = "lexical")]
    #[doc = "Predicts using canonical lexical features."]
    pub fn predict_lexical(
        &self,
        input: &LexicalInput,
    ) -> Result<Prediction, InferenceError> {
        if !matches!(self.id(), ModelId::E01 | ModelId::E02 | ModelId::E03) {
            return Err(InferenceError::WrongFamily);
        }

        self.predict_numerical(input.as_slice())
    }

    #[cfg(feature = "structural")]
    #[doc = "Predicts using canonical structural features."]
    pub fn predict_structural(
        &self,
        input: &StructuralInput,
    ) -> Result<Prediction, InferenceError> {
        if !matches!(self.id(), ModelId::E04 | ModelId::E05 | ModelId::E06) {
            return Err(InferenceError::WrongFamily);
        }

        self.predict_numerical(input.as_slice())
    }

    #[cfg(feature = "hybrid")]
    #[doc = "Predicts using canonical hybrid features."]
    pub fn predict_hybrid(
        &self,
        input: &HybridInput,
    ) -> Result<Prediction, InferenceError> {
        if !matches!(self.id(), ModelId::E07 | ModelId::E08 | ModelId::E09) {
            return Err(InferenceError::WrongFamily);
        }

        self.predict_numerical(input.as_slice())
    }

    #[cfg(feature = "sequence")]
    #[doc = "Predicts using a verified canonical encoded pair."]
    pub fn predict_encoded_pair(
        &self,
        pair: &EncodedPair,
        vocabulary: &Vocabulary,
    ) -> Result<Prediction, InferenceError> {
        if self.id() != ModelId::E10 {
            return Err(InferenceError::WrongFamily);
        }

        if pair.vocabulary_digest() != self.vocabulary_digest()
            || vocabulary.digest() != self.vocabulary_digest()
        {
            return Err(InferenceError::VocabularyMismatch);
        }

        pair.validate_against(vocabulary)
            .map_err(|_| InferenceError::InvalidInput)?;

        let first = pair.first();
        let second = pair.second();

        self.predict_sequences(
            first.as_slice(),
            second.as_slice(),
            &first.window_mask(),
            &second.window_mask(),
            vocabulary.digest(),
        )
    }
}
