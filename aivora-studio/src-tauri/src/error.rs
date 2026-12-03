//! Privacy-preserving desktop operational errors.
//!
//! IPC failures contain stable codes and safe messages, never native
//! paths, user source text or arbitrary upstream exception strings.

use std::fmt;

use serde::Serialize;

pub(crate) type StudioResult<T> = Result<T, StudioError>;

/// The complete error envelope returned across the desktop boundary.
#[derive(Debug, Clone, Serialize, PartialEq, Eq)]
pub(crate) struct StudioError {
    pub(crate) code: &'static str,
    pub(crate) message: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) upstream_code: Option<&'static str>,
}

impl StudioError {
    pub(crate) const fn new(code: &'static str, message: &'static str) -> Self {
        Self {
            code,
            message,
            upstream_code: None,
        }
    }

    pub(crate) fn engine(error: aivora_engine::EngineError) -> Self {
        let message = match &error {
            aivora_engine::EngineError::SourceValidation { .. } => {
                "A source exceeds the supported input contract."
            }
            aivora_engine::EngineError::Representation(_) => {
                "The native engine could not represent these sources."
            }
            _ => "Native model execution failed.",
        };
        Self {
            code: "STUDIO_ENGINE_FAILURE",
            message,
            upstream_code: Some(error.code()),
        }
    }

    pub(crate) fn initialization(error: aivora_engine::EngineError) -> Self {
        Self {
            code: "STUDIO_MODEL_INITIALIZATION",
            message: "The bundled model could not be verified or initialized.",
            upstream_code: Some(error.code()),
        }
    }

    pub(crate) const fn busy() -> Self {
        Self::new("STUDIO_BUSY", "An analysis operation is already running.")
    }

    pub(crate) const fn stale() -> Self {
        Self::new("STUDIO_STALE_ANALYSIS", "Run a new analysis first.")
    }

    pub(crate) const fn internal() -> Self {
        Self::new("STUDIO_INTERNAL", "An internal operation failed.")
    }
}

impl fmt::Display for StudioError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}

impl std::error::Error for StudioError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_envelope_is_stable_and_redacted() {
        let value = serde_json::to_value(StudioError::busy()).unwrap();
        assert_eq!(value["code"], "STUDIO_BUSY");
        assert!(value.get("upstream_code").is_none());
        assert!(value.get("path").is_none());
    }
}
