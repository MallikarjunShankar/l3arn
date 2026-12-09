use std::path::Path;
use std::str::FromStr;

use ndarray::{Array1, Array2};

use crate::error::{MlError, Result};

#[derive(Debug, Clone)]
pub struct Dataset<T> {
    x: Array2<f64>,
    y: Array1<T>,
}

impl<T> Dataset<T> {
    pub fn new(x: Array2<f64>, y: Array1<T>) -> Result<Self> {
        if x.nrows() == 0 {
            return Err(MlError::EmptyInput {
                context: "dataset has no samples".to_string(),
            });
        }
        if x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "dataset has no features".to_string(),
            });
        }
        if x.nrows() != y.len() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} target values (one per sample)", x.nrows()),
                actual: format!("{} target values", y.len()),
            });
        }
        Ok(Self { x, y })
    }

    pub fn x(&self) -> &Array2<f64> {
        &self.x
    }

    pub fn y(&self) -> &Array1<T> {
        &self.y
    }

    pub fn n_samples(&self) -> usize {
        self.x.nrows()
    }

    pub fn n_features(&self) -> usize {
        self.x.ncols()
    }
}

pub fn load_csv<T>(path: impl AsRef<Path>, target_column: &str) -> Result<(Dataset<T>, Vec<String>)>
where
    T: FromStr,
{
    let mut reader = csv::ReaderBuilder::new()
        .has_headers(true)
        .flexible(false)
        .from_path(path)?;

    let headers = reader.headers()?.clone();
    if headers.is_empty() {
        return Err(MlError::EmptyInput {
            context: "CSV file has no header row".to_string(),
        });
    }

    let mut target_index = None;
    for (i, name) in headers.iter().enumerate() {
        if name == target_column {
            if target_index.is_some() {
                return Err(MlError::InvalidParameter {
                    name: "target_column",
                    reason: format!("column `{target_column}` appears more than once in the header"),
                });
            }
            target_index = Some(i);
        }
    }
    let target_index = target_index.ok_or_else(|| MlError::InvalidParameter {
        name: "target_column",
        reason: format!("column `{target_column}` not found in the header"),
    })?;

    let feature_names: Vec<String> = headers
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != target_index)
        .map(|(_, name)| name.to_string())
        .collect();
    let n_features = feature_names.len();
    if n_features == 0 {
        return Err(MlError::EmptyInput {
            context: "CSV file has no feature columns".to_string(),
        });
    }

    let mut features: Vec<f64> = Vec::new();
    let mut targets: Vec<T> = Vec::new();

    for (row, record) in reader.records().enumerate() {
        let record = record?;
        let line = row + 2;

        if record.len() != headers.len() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} fields", headers.len()),
                actual: format!("{} fields on line {line}", record.len()),
            });
        }

        for (i, cell) in record.iter().enumerate() {
            let cell = cell.trim();
            if i == target_index {
                if cell.is_empty() {
                    return Err(MlError::EmptyInput {
                        context: format!(
                            "empty target value in column `{target_column}` on line {line}"
                        ),
                    });
                }
                let value = cell.parse::<T>().map_err(|_| MlError::InvalidParameter {
                    name: "target_column",
                    reason: format!(
                        "cannot parse target value `{cell}` in column `{target_column}` on line {line}"
                    ),
                })?;
                targets.push(value);
            } else if cell.is_empty() {
                features.push(f64::NAN);
            } else {
                let value = cell.parse::<f64>().map_err(|_| MlError::InvalidParameter {
                    name: "feature",
                    reason: format!(
                        "cannot parse `{cell}` as a number in column `{}` on line {line}",
                        &headers[i]
                    ),
                })?;
                features.push(value);
            }
        }
    }

    let n_samples = targets.len();
    if n_samples == 0 {
        return Err(MlError::EmptyInput {
            context: "CSV file contains no data records".to_string(),
        });
    }

    let x = Array2::from_shape_vec((n_samples, n_features), features).map_err(|e| {
        MlError::ShapeMismatch {
            expected: format!("{n_samples}x{n_features} feature matrix"),
            actual: e.to_string(),
        }
    })?;
    let y = Array1::from_vec(targets);

    Ok((Dataset::new(x, y)?, feature_names))
}