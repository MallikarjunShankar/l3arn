//! Shared error and result types used throughout L3arn.
use thiserror::Error;

pub type Result<T> = std::result::Result<T, MlError>;

#[derive(Debug, Error)]
#[non_exhaustive]
/// Errors produced by L3arn operations.
///
/// Variants describe caller-actionable input, fitted-state, numerical, CSV,
/// and serialization failures. This enum is non-exhaustive so future error
/// categories do not break matches written by downstream users.
pub enum MlError {
    #[error("{estimator} has not been fitted; call `fit` before using it")]
    NotFitted { estimator: &'static str },

    #[error("shape mismatch: expected {expected}, got {actual}")]
    ShapeMismatch { expected: String, actual: String },

    #[error("invalid parameter `{name}`: {reason}")]
    InvalidParameter { name: &'static str, reason: String },

    #[error("empty input: {context}")]
    EmptyInput { context: String },

    #[error("non-finite value (NaN or infinity) encountered: {context}")]
    NonFiniteValue { context: String },

    #[error("singular or ill-conditioned matrix: {context}")]
    Singular { context: String },

    #[error("failed to parse CSV data: {0}")]
    Parse(#[from] csv::Error),

    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("serialization error: {0}")]
    Serialization(String),
}