//! Dense datasets and CSV loading helpers.
//!
//! Datasets pair an `Array2<f64>` feature matrix with a typed target array.
//! [`load_csv`] is the CSV entry point; empty numeric feature cells become
//! `NaN`, while the target column is parsed to the requested target type.
use std::path::Path;
use std::str::FromStr;

use ndarray::{Array1, Array2, Axis};
use rand::SeedableRng;
use rand::seq::SliceRandom;
use rand_chacha::ChaCha8Rng;

use crate::error::{MlError, Result};

#[derive(Debug, Clone)]
/// A validated pair of dense feature rows and targets.
///
/// `T` is commonly `f64` for regression or `usize` for encoded classification
/// labels. Construction requires at least one sample and feature, matching
/// feature and target sample counts, and it does not impose finiteness checks.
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

    pub fn into_parts(self) -> (Array2<f64>, Array1<T>) {
        (self.x, self.y)
    }
}

impl<T: Clone> Dataset<T> {
    pub fn train_test_split(
        &self,
        test_size: f64,
        shuffle: bool,
        seed: Option<u64>,
    ) -> Result<(Self, Self)> {
        if !(test_size.is_finite() && test_size > 0.0 && test_size < 1.0) {
            return Err(MlError::InvalidParameter {
                name: "test_size",
                reason: format!("must be a fraction strictly between 0 and 1, got {test_size}"),
            });
        }

        let n = self.n_samples();
        if n < 2 {
            return Err(MlError::InvalidParameter {
                name: "test_size",
                reason: format!(
                    "dataset has {n} sample(s); at least 2 are needed to form train and test sets"
                ),
            });
        }

        let n_test = ((n as f64 * test_size).ceil() as usize).clamp(1, n - 1);
        let n_train = n - n_test;

        let mut indices: Vec<usize> = (0..n).collect();
        if shuffle {
            let mut rng = match seed {
                Some(s) => ChaCha8Rng::seed_from_u64(s),
                None => ChaCha8Rng::from_os_rng(),
            };
            indices.shuffle(&mut rng);
        }

        let (train_idx, test_idx) = indices.split_at(n_train);

        let train = Self::new(
            self.x.select(Axis(0), train_idx),
            self.y.select(Axis(0), train_idx),
        )?;
        let test = Self::new(
            self.x.select(Axis(0), test_idx),
            self.y.select(Axis(0), test_idx),
        )?;

        Ok((train, test))
    }

    pub fn select_features(&self, indices: &[usize]) -> Result<Self> {
        if indices.is_empty() {
            return Err(MlError::EmptyInput {
                context: "feature selection is empty".to_string(),
            });
        }

        let n_features = self.n_features();
        let mut seen = vec![false; n_features];
        for &i in indices {
            if i >= n_features {
                return Err(MlError::InvalidParameter {
                    name: "indices",
                    reason: format!(
                        "feature index {i} is out of range for {n_features} features"
                    ),
                });
            }
            if seen[i] {
                return Err(MlError::InvalidParameter {
                    name: "indices",
                    reason: format!("feature index {i} appears more than once"),
                });
            }
            seen[i] = true;
        }

        Self::new(self.x.select(Axis(1), indices), self.y.clone())
    }
}

/// Loads numeric feature columns and a parsed target column from a CSV file.
///
/// The first row must contain headers. Every non-target cell must parse as
/// `f64`; an empty feature cell is represented by `NaN`. The target column is
/// parsed with [`FromStr`] to `T`, and no target value may be empty. CSV I/O,
/// header, shape, missing-target, and parsing failures are returned through
/// [`MlError`].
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