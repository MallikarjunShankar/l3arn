//! JSON serialization for fitted and unfitted estimators.
//!
//! [`ModelSerialization`] converts a model to an in-memory JSON string and
//! reconstructs it from a JSON string. It does not manage files or storage.
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::error::{MlError, Result};

const FORMAT_VERSION: u32 = 1;

#[derive(Serialize, Deserialize)]
struct ModelEnvelope<T> {
    format_version: u32,
    model_type: String,
    model: T,
}

/// JSON round-trip support for estimators.
///
/// Serialization records a format version and model type. Deserialization
/// verifies both and validates the restored fitted state. This trait handles
/// in-memory JSON strings only; the application owns file I/O and persistence.
pub trait ModelSerialization: Sized {
    fn to_json(&self) -> Result<String>;
    fn from_json(json: &str) -> Result<Self>;
}

fn serialization_error(error: serde_json::Error) -> MlError {
    MlError::Serialization(error.to_string())
}

pub(crate) fn serialize_model<T>(
    model_type: &str,
    model: &T,
) -> Result<String>
where
    T: Serialize,
{
    let envelope = ModelEnvelope {
        format_version: FORMAT_VERSION,
        model_type: model_type.to_string(),
        model,
    };

    serde_json::to_string(&envelope).map_err(serialization_error)
}

pub(crate) fn deserialize_model<T>(
    json: &str,
    expected_model_type: &str,
) -> Result<T>
where
    T: DeserializeOwned,
{
    let envelope: ModelEnvelope<serde_json::Value> =
        serde_json::from_str(json).map_err(serialization_error)?;

    if envelope.format_version != FORMAT_VERSION {
        return Err(MlError::Serialization(format!(
            "unsupported format version {}; expected {}",
            envelope.format_version,
            FORMAT_VERSION
        )));
    }

    if envelope.model_type != expected_model_type {
        return Err(MlError::Serialization(format!(
            "model type mismatch: expected '{}', found '{}'",
            expected_model_type,
            envelope.model_type
        )));
    }

    serde_json::from_value(envelope.model).map_err(serialization_error)
}