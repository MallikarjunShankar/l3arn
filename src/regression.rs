use ndarray::{s, Array1, Array2};

use crate::error::{MlError, Result};
use crate::math::solve_qr;
use crate::traits::{Estimator, Predictor};

#[derive(Debug, Clone)]
pub struct LinearRegression {
    fit_intercept: bool,
    coefficients: Option<Array1<f64>>,
    intercept: Option<f64>,
}

impl Default for LinearRegression {
    fn default() -> Self {
        Self {
            fit_intercept: true,
            coefficients: None,
            intercept: None,
        }
    }
}

impl LinearRegression {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    pub fn coefficients(&self) -> Option<&Array1<f64>> {
        self.coefficients.as_ref()
    }

    pub fn intercept(&self) -> Option<f64> {
        self.intercept
    }
}

impl Estimator for LinearRegression {
    type Target = f64;

    fn fit(&mut self, x: &Array2<f64>, y: &Array1<f64>) -> Result<()> {
        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "training matrix has no rows or no columns".to_string(),
            });
        }
        if y.is_empty() {
            return Err(MlError::EmptyInput {
                context: "target array is empty".to_string(),
            });
        }
        if x.nrows() != y.len() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} target values (one per sample)", x.nrows()),
                actual: format!("{} target values", y.len()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "training features".to_string(),
            });
        }
        if y.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "training targets".to_string(),
            });
        }

        let n_features = x.ncols();

        if self.fit_intercept {
            let mut design = Array2::<f64>::ones((x.nrows(), n_features + 1));
            design.slice_mut(s![.., 1..]).assign(x);
            let solution = solve_qr(&design, y)?;
            let intercept = solution[0];
            let coefficients = solution.slice(s![1..]).to_owned();
            self.coefficients = Some(coefficients);
            self.intercept = Some(intercept);
        } else {
            let coefficients = solve_qr(x, y)?;
            self.coefficients = Some(coefficients);
            self.intercept = Some(0.0);
        }

        Ok(())
    }
}

impl Predictor for LinearRegression {
    type Output = f64;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<f64>> {
        let (coefficients, intercept) = match (&self.coefficients, self.intercept) {
            (Some(c), Some(b)) => (c, b),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "LinearRegression",
                });
            }
        };

        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "prediction matrix has no rows or no columns".to_string(),
            });
        }
        if x.ncols() != coefficients.len() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} features", coefficients.len()),
                actual: format!("{} features", x.ncols()),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "prediction features".to_string(),
            });
        }

        let predictions = x.dot(coefficients) + intercept;
        if predictions.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "predictions overflowed".to_string(),
            });
        }
        Ok(predictions)
    }
}