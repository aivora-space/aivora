use std::fmt;

#[doc = "Errors produced by native inference."]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InferenceError {
    #[doc = "Invalid or unsupported artifact."]
    InvalidArtifact,
    #[doc = "Artifact fingerprint mismatch."]
    DigestMismatch,
    #[doc = "Vocabulary fingerprint mismatch."]
    VocabularyMismatch,
    #[doc = "Incorrect model input dimensions or values."]
    InvalidInput,
    #[doc = "Nonfinite numerical result."]
    NonFinite,
    #[doc = "Incompatible model family."]
    WrongFamily,
    #[doc = "Artifact exceeds the supported size."]
    SizeLimit,
    #[doc = "Artifact could not be read."]
    Io,
}

impl fmt::Display for InferenceError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for InferenceError {}
