#![doc = "Native inference for Aivora experimental models."]

mod boosting;
mod cnn;
mod error;
mod format;
mod logistic;
mod mlp;
mod model;

pub use error::InferenceError;
pub use model::{Model, ModelId, Prediction};

#[cfg(any(
    feature = "lexical",
    feature = "structural",
    feature = "hybrid",
    feature = "sequence",
))]
mod typed;
