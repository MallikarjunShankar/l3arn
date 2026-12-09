use ndarray::{Array1, Array2};

use crate::error::{MlError, Result};
use crate::traits::Transformer;

fn validate_fit_input(x: &Array2<f64>) -> Result<()> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return Err(MlError::EmptyInput {
            context: "input matrix has no rows or no columns".to_string(),
        });
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: "input matrix".to_string(),
        });
    }
    Ok(())
}

fn validate_apply_input(x: &Array2<f64>, n_features: usize) -> Result<()> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return Err(MlError::EmptyInput {
            context: "input matrix has no rows or no columns".to_string(),
        });
    }
    if x.ncols() != n_features {
        return Err(MlError::ShapeMismatch {
            expected: format!("{n_features} features"),
            actual: format!("{} features", x.ncols()),
        });
    }
    if x.iter().any(|v| !v.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: "input matrix".to_string(),
        });
    }
    Ok(())
}

fn check_output(out: &Array2<f64>, operation: &str) -> Result<()> {
    if out.iter().any(|v| !v.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: format!("{operation} produced a non-finite value"),
        });
    }
    Ok(())
}

#[derive(Debug, Clone, Default)]
pub struct StandardScaler {
    mean: Option<Array1<f64>>,
    scale: Option<Array1<f64>>,
}

impl StandardScaler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn mean(&self) -> Option<&Array1<f64>> {
        self.mean.as_ref()
    }

    pub fn scale(&self) -> Option<&Array1<f64>> {
        self.scale.as_ref()
    }

    pub fn inverse_transform(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let (mean, scale) = match (&self.mean, &self.scale) {
            (Some(m), Some(s)) => (m, s),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "StandardScaler",
                });
            }
        };
        validate_apply_input(x, mean.len())?;

        let mut out = x.clone();
        for ((_, j), v) in out.indexed_iter_mut() {
            *v = *v * scale[j] + mean[j];
        }
        check_output(&out, "inverse transform")?;
        Ok(out)
    }
}

impl Transformer for StandardScaler {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()> {
        validate_fit_input(x)?;

        let n = x.nrows() as f64;
        let n_features = x.ncols();
        let mut mean = Array1::<f64>::zeros(n_features);
        let mut scale = Array1::<f64>::zeros(n_features);

        for j in 0..n_features {
            let col = x.column(j);
            let max_abs = col.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));

            if max_abs == 0.0 {
                mean[j] = 0.0;
                scale[j] = 1.0;
                continue;
            }

            let mut m_norm = 0.0_f64;
            for (i, v) in col.iter().enumerate() {
                let u = v / max_abs;
                m_norm += (u - m_norm) / (i as f64 + 1.0);
            }

            let mut sum_sq = 0.0_f64;
            for v in col.iter() {
                let d = v / max_abs - m_norm;
                sum_sq += d * d;
            }
            let std_norm = (sum_sq / n).sqrt();

            let m = m_norm * max_abs;
            let std = std_norm * max_abs;
            if !m.is_finite() || !std.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: format!("statistics of feature {j} overflowed"),
                });
            }

            mean[j] = m;
            scale[j] = if std == 0.0 { 1.0 } else { std };
        }

        self.mean = Some(mean);
        self.scale = Some(scale);
        Ok(())
    }

    fn transform(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let (mean, scale) = match (&self.mean, &self.scale) {
            (Some(m), Some(s)) => (m, s),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "StandardScaler",
                });
            }
        };
        validate_apply_input(x, mean.len())?;

        let mut out = x.clone();
        for ((_, j), v) in out.indexed_iter_mut() {
            *v = (*v - mean[j]) / scale[j];
        }
        check_output(&out, "transform")?;
        Ok(out)
    }
}

#[derive(Debug, Clone, Default)]
pub struct MinMaxScaler {
    min: Option<Array1<f64>>,
    range: Option<Array1<f64>>,
}

impl MinMaxScaler {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn data_min(&self) -> Option<&Array1<f64>> {
        self.min.as_ref()
    }

    pub fn data_range(&self) -> Option<&Array1<f64>> {
        self.range.as_ref()
    }

    pub fn inverse_transform(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let (min, range) = match (&self.min, &self.range) {
            (Some(m), Some(r)) => (m, r),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "MinMaxScaler",
                });
            }
        };
        validate_apply_input(x, min.len())?;

        let mut out = x.clone();
        for ((_, j), v) in out.indexed_iter_mut() {
            *v = *v * range[j] + min[j];
        }
        check_output(&out, "inverse transform")?;
        Ok(out)
    }
}

impl Transformer for MinMaxScaler {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()> {
        validate_fit_input(x)?;

        let n_features = x.ncols();
        let mut min = Array1::<f64>::zeros(n_features);
        let mut range = Array1::<f64>::zeros(n_features);

        for j in 0..n_features {
            let col = x.column(j);
            let lo = col.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = col.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let r = hi - lo;
            if !r.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: format!("range of feature {j} overflowed"),
                });
            }
            min[j] = lo;
            range[j] = if r == 0.0 { 1.0 } else { r };
        }

        self.min = Some(min);
        self.range = Some(range);
        Ok(())
    }

    fn transform(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let (min, range) = match (&self.min, &self.range) {
            (Some(m), Some(r)) => (m, r),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "MinMaxScaler",
                });
            }
        };
        validate_apply_input(x, min.len())?;

        let mut out = x.clone();
        for ((_, j), v) in out.indexed_iter_mut() {
            *v = (*v - min[j]) / range[j];
        }
        check_output(&out, "transform")?;
        Ok(out)
    }
}