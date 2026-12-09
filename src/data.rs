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