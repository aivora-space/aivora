use std::fs::File;
use std::io::Read;
use std::path::Path;

use sha2::{Digest, Sha256};

use crate::InferenceError;
use crate::boosting::Boosting;
use crate::cnn::Cnn;
use crate::format::{
    HEADER_SIZE, MAGIC, MAX_ARTIFACT_SIZE, Reader, VERSION, sigmoid,
};
use crate::logistic::Logistic;
use crate::mlp::Mlp;

#[doc = "Experimental model identifier."]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ModelId {
    #[doc = "Lexical logistic regression."]
    E01 = 1,
    #[doc = "Lexical gradient boosting."]
    E02 = 2,
    #[doc = "Lexical multilayer perceptron."]
    E03 = 3,
    #[doc = "Structural logistic regression."]
    E04 = 4,
    #[doc = "Structural gradient boosting."]
    E05 = 5,
    #[doc = "Structural multilayer perceptron."]
    E06 = 6,
    #[doc = "Hybrid logistic regression."]
    E07 = 7,
    #[doc = "Hybrid gradient boosting."]
    E08 = 8,
    #[doc = "Hybrid multilayer perceptron."]
    E09 = 9,
    #[doc = "Sequential Siamese convolutional network."]
    E10 = 10,
}

impl ModelId {
    fn parse(value: u8) -> Result<Self, InferenceError> {
        match value {
            1 => Ok(Self::E01),
            2 => Ok(Self::E02),
            3 => Ok(Self::E03),
            4 => Ok(Self::E04),
            5 => Ok(Self::E05),
            6 => Ok(Self::E06),
            7 => Ok(Self::E07),
            8 => Ok(Self::E08),
            9 => Ok(Self::E09),
            10 => Ok(Self::E10),
            _ => Err(InferenceError::InvalidArtifact),
        }
    }

    fn family(self) -> u8 {
        match self {
            Self::E01 | Self::E04 | Self::E07 => 1,
            Self::E02 | Self::E05 | Self::E08 => 2,
            Self::E03 | Self::E06 | Self::E09 => 3,
            Self::E10 => 4,
        }
    }

    #[doc = "Expected input dimension."]
    pub fn input_dimension(self) -> usize {
        match self {
            Self::E01
            | Self::E02
            | Self::E03
            | Self::E04
            | Self::E05
            | Self::E06 => 11,
            Self::E07 | Self::E08 | Self::E09 => 22,
            Self::E10 => 1024,
        }
    }
}

#[doc = "Output of a native binary classifier."]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Prediction {
    #[doc = "Positive-class probability score."]
    pub score: f64,
    #[doc = "Frozen classification threshold."]
    pub threshold: f64,
    #[doc = "Whether the score reaches the threshold."]
    pub is_similar: bool,
}

enum Implementation {
    Logistic(Logistic),
    Boosting(Boosting),
    Mlp(Mlp),
    Cnn(Cnn),
}

#[doc = "Verified native model with immutable parameters."]
pub struct Model {
    id: ModelId,
    threshold: f64,
    vocabulary_digest: [u8; 32],
    implementation: Implementation,
}

impl Model {
    #[doc = "Loads a model from a bounded and verified file."]
    pub fn load_verified(
        path: impl AsRef<Path>,
        expected_sha256: &[u8; 32],
    ) -> Result<Self, InferenceError> {
        let file = File::open(path).map_err(|_| InferenceError::Io)?;

        let mut bytes = Vec::new();

        file.take((MAX_ARTIFACT_SIZE + 1) as u64)
            .read_to_end(&mut bytes)
            .map_err(|_| InferenceError::Io)?;

        Self::from_verified_bytes(&bytes, expected_sha256)
    }

    #[doc = "Parses bytes only after verifying their SHA-256."]
    pub fn from_verified_bytes(
        bytes: &[u8],
        expected_sha256: &[u8; 32],
    ) -> Result<Self, InferenceError> {
        if bytes.len() > MAX_ARTIFACT_SIZE {
            return Err(InferenceError::SizeLimit);
        }

        if bytes.len() < HEADER_SIZE {
            return Err(InferenceError::InvalidArtifact);
        }

        let actual: [u8; 32] = Sha256::digest(bytes).into();

        if &actual != expected_sha256 {
            return Err(InferenceError::DigestMismatch);
        }

        let mut reader = Reader::new(bytes);

        if reader.take(8)? != MAGIC || reader.u16()? != VERSION {
            return Err(InferenceError::InvalidArtifact);
        }

        let id = ModelId::parse(reader.u8()?)?;
        let family = reader.u8()?;
        let payload_length = reader.u32()? as usize;
        let threshold = reader.f64()?;

        let vocabulary_digest: [u8; 32] = reader
            .take(32)?
            .try_into()
            .map_err(|_| InferenceError::InvalidArtifact)?;

        if family != id.family()
            || payload_length != bytes.len() - HEADER_SIZE
            || !(0.0..=1.0).contains(&threshold)
        {
            return Err(InferenceError::InvalidArtifact);
        }

        if (id == ModelId::E10) == (vocabulary_digest == [0; 32]) {
            return Err(InferenceError::InvalidArtifact);
        }

        let implementation = match family {
            1 => Implementation::Logistic(Logistic::read(
                &mut reader,
                id.input_dimension(),
            )?),
            2 => Implementation::Boosting(Boosting::read(
                &mut reader,
                id.input_dimension(),
            )?),
            3 => Implementation::Mlp(Mlp::read(
                &mut reader,
                id.input_dimension(),
            )?),
            4 => Implementation::Cnn(Cnn::read(&mut reader)?),
            _ => return Err(InferenceError::InvalidArtifact),
        };

        if !reader.finished() {
            return Err(InferenceError::InvalidArtifact);
        }

        Ok(Self {
            id,
            threshold,
            vocabulary_digest,
            implementation,
        })
    }

    #[doc = "Returns the experimental model identifier."]
    pub fn id(&self) -> ModelId {
        self.id
    }

    #[doc = "Returns the frozen classification threshold."]
    pub fn threshold(&self) -> f64 {
        self.threshold
    }

    #[doc = "Returns the required vocabulary digest."]
    pub fn vocabulary_digest(&self) -> &[u8; 32] {
        &self.vocabulary_digest
    }

    fn prediction(&self, logit: f64) -> Result<Prediction, InferenceError> {
        let score = sigmoid(logit)?;

        Ok(Prediction {
            score,
            threshold: self.threshold,
            is_similar: score >= self.threshold,
        })
    }

    #[doc = "Runs a numerical model on canonical feature values."]
    pub fn predict_numerical(
        &self,
        input: &[f64],
    ) -> Result<Prediction, InferenceError> {
        if self.id == ModelId::E10 {
            return Err(InferenceError::WrongFamily);
        }

        if input.len() != self.id.input_dimension()
            || input
                .iter()
                .any(|value| !value.is_finite() || !(0.0..=1.0).contains(value))
        {
            return Err(InferenceError::InvalidInput);
        }

        let logit = match &self.implementation {
            Implementation::Logistic(model) => model.forward(input),
            Implementation::Boosting(model) => model.forward(input),
            Implementation::Mlp(model) => model.forward(input),
            Implementation::Cnn(_) => {
                return Err(InferenceError::WrongFamily);
            }
        };

        self.prediction(logit)
    }

    #[doc = "Runs E10 on canonical token sequences and window masks."]
    pub fn predict_sequences(
        &self,
        a: &[u8],
        b: &[u8],
        mask_a: &[bool],
        mask_b: &[bool],
        vocabulary_digest: &[u8; 32],
    ) -> Result<Prediction, InferenceError> {
        let Implementation::Cnn(model) = &self.implementation else {
            return Err(InferenceError::WrongFamily);
        };

        if vocabulary_digest != &self.vocabulary_digest {
            return Err(InferenceError::VocabularyMismatch);
        }

        self.prediction(model.forward(a, b, mask_a, mask_b)?)
    }
}
