use core::fmt;
use std::collections::TryReserveError;

use aivora_lexer::LexerError;

#[doc = "Result type for structural representation operations."]
pub type AstResult<T> = Result<T, AstError>;

#[doc = "Typed structural representation failures."]
#[derive(Debug)]
pub enum AstError {
    #[doc = "Source validation failed."]
    InvalidSource(LexerError),

    #[doc = "The source contains no non-whitespace characters."]
    EmptySource,

    #[doc = "The parsed module contains no statements."]
    EmptyModule,

    #[doc = "Python syntax parsing failed."]
    InvalidSyntax(String),

    #[doc = "The canonical node count exceeded its limit."]
    NodeLimitExceeded,

    #[doc = "The canonical tree depth exceeded its limit."]
    DepthLimitExceeded,

    #[doc = "The canonical tree violates a structural invariant."]
    InvalidTree,

    #[doc = "An unsupported AST representation was encountered."]
    UnsupportedNode,

    #[doc = "A memory reservation failed."]
    AllocationFailed(TryReserveError),

    #[doc = "A structural histogram counter overflowed."]
    HistogramCountOverflow,

    #[doc = "The feature vector has an invalid dimensionality."]
    InvalidFeatureCount {
        #[doc = "Expected feature count."]
        expected: usize,
        #[doc = "Actual feature count."]
        actual: usize,
    },

    #[doc = "A numerical feature is non-finite or outside its range."]
    InvalidFeatureValue {
        #[doc = "Local feature index."]
        index: usize,
        #[doc = "Rejected numerical value."]
        value: f64,
    },
}

impl AstError {
    #[doc = "Returns a stable machine-readable error code."]
    pub const fn code(&self) -> &'static str {
        match self {
            Self::InvalidSource(_) => "invalid_source",
            Self::EmptySource => "empty_source",
            Self::EmptyModule => "empty_module",
            Self::InvalidSyntax(_) => "invalid_syntax",
            Self::NodeLimitExceeded => "node_limit_exceeded",
            Self::DepthLimitExceeded => "depth_limit_exceeded",
            Self::InvalidTree => "invalid_tree",
            Self::UnsupportedNode => "unsupported_node",
            Self::AllocationFailed(_) => "allocation_failed",
            Self::HistogramCountOverflow => "histogram_count_overflow",
            Self::InvalidFeatureCount { .. } => "invalid_feature_count",
            Self::InvalidFeatureValue { .. } => "invalid_feature_value",
        }
    }
}

impl fmt::Display for AstError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSource(error) => {
                write!(formatter, "Invalid source: {error}")
            }
            Self::EmptySource => formatter.write_str("Empty source"),
            Self::EmptyModule => formatter.write_str("Empty Python module"),
            Self::InvalidSyntax(error) => {
                write!(formatter, "Invalid Python syntax: {error}")
            }
            Self::NodeLimitExceeded => {
                formatter.write_str("Canonical node limit exceeded")
            }
            Self::DepthLimitExceeded => {
                formatter.write_str("Canonical depth limit exceeded")
            }
            Self::InvalidTree => formatter.write_str("Invalid canonical tree"),
            Self::UnsupportedNode => {
                formatter.write_str("Unsupported AST node")
            }
            Self::AllocationFailed(error) => {
                write!(formatter, "Allocation failed: {error}")
            }
            Self::HistogramCountOverflow => {
                formatter.write_str("Structural histogram count overflow")
            }
            Self::InvalidFeatureCount { expected, actual } => {
                write!(
                    formatter,
                    "Expected {expected} features, received {actual}"
                )
            }
            Self::InvalidFeatureValue { index, value } => {
                write!(
                    formatter,
                    "Invalid feature value at index {index}: {value}"
                )
            }
        }
    }
}

impl std::error::Error for AstError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::InvalidSource(error) => Some(error),
            Self::AllocationFailed(error) => Some(error),
            _ => None,
        }
    }
}

impl From<LexerError> for AstError {
    fn from(error: LexerError) -> Self {
        Self::InvalidSource(error)
    }
}

impl From<TryReserveError> for AstError {
    fn from(error: TryReserveError) -> Self {
        Self::AllocationFailed(error)
    }
}
