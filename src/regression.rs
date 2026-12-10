use ndarray::{s, Array1, Array2};

use crate::error::{MlError, Result};
use crate::math::{solve_cholesky, solve_qr};
use crate::preprocessing::PolynomialFeatures;
use crate::traits::{Estimator, Predictor, Transformer};

fn stable_mean<'a>(values: impl Iterator<Item = &'a f64> + Clone) -> f64 {
    let max_abs = values.clone().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    if max_abs == 0.0 {
        return 0.0;
    }
    let mut m = 0.0_f64;
    for (i, v) in values.enumerate() {
        m += (v / max_abs - m) / (i as f64 + 1.0);
    }
    m * max_abs
}

fn soft_threshold(rho: f64, alpha: f64) -> f64 {
    if rho > alpha {
        rho - alpha
    } else if rho < -alpha {
        rho + alpha
    } else {
        0.0
    }
}

fn validate_training(x: &Array2<f64>, y: &Array1<f64>) -> Result<()> {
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
    Ok(())
}

fn linear_predict(
    x: &Array2<f64>,
    coefficients: &Array1<f64>,
    intercept: f64,
) -> Result<Array1<f64>> {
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
        validate_training(x, y)?;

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

        linear_predict(x, coefficients, intercept)
    }
}

#[derive(Debug, Clone)]
pub struct PolynomialRegression {
    degree: usize,
    include_bias: bool,
    transformer: Option<PolynomialFeatures>,
    model: Option<LinearRegression>,
}

impl Default for PolynomialRegression {
    fn default() -> Self {
        Self {
            degree: 2,
            include_bias: false,
            transformer: None,
            model: None,
        }
    }
}

impl PolynomialRegression {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_degree(mut self, degree: usize) -> Self {
        self.degree = degree;
        self
    }

    pub fn with_include_bias(mut self, include_bias: bool) -> Self {
        self.include_bias = include_bias;
        self
    }

    pub fn coefficients(&self) -> Option<&Array1<f64>> {
        self.model.as_ref().and_then(|m| m.coefficients())
    }

    pub fn intercept(&self) -> Option<f64> {
        self.model.as_ref().and_then(|m| m.intercept())
    }
}

impl Estimator for PolynomialRegression {
    type Target = f64;

    fn fit(&mut self, x: &Array2<f64>, y: &Array1<f64>) -> Result<()> {
        if self.degree == 0 {
            return Err(MlError::InvalidParameter {
                name: "degree",
                reason: "must be at least 1".to_string(),
            });
        }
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
        if y.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "training targets".to_string(),
            });
        }

        let mut transformer = PolynomialFeatures::new()
            .with_degree(self.degree)
            .with_include_bias(self.include_bias);
        let expanded = transformer.fit_transform(x)?;

        let mut model = LinearRegression::new().with_fit_intercept(!self.include_bias);
        model.fit(&expanded, y)?;

        self.transformer = Some(transformer);
        self.model = Some(model);
        Ok(())
    }
}

impl Predictor for PolynomialRegression {
    type Output = f64;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<f64>> {
        let (transformer, model) = match (&self.transformer, &self.model) {
            (Some(t), Some(m)) => (t, m),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "PolynomialRegression",
                });
            }
        };

        let expanded = transformer.transform(x)?;
        model.predict(&expanded)
    }
}

#[derive(Debug, Clone)]
pub struct RidgeRegression {
    alpha: f64,
    fit_intercept: bool,
    coefficients: Option<Array1<f64>>,
    intercept: Option<f64>,
}

impl Default for RidgeRegression {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            fit_intercept: true,
            coefficients: None,
            intercept: None,
        }
    }
}

impl RidgeRegression {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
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

impl Estimator for RidgeRegression {
    type Target = f64;

    fn fit(&mut self, x: &Array2<f64>, y: &Array1<f64>) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(MlError::InvalidParameter {
                name: "alpha",
                reason: format!("must be finite and non-negative, got {}", self.alpha),
            });
        }
        validate_training(x, y)?;

        if self.alpha == 0.0 {
            let mut ols = LinearRegression::new().with_fit_intercept(self.fit_intercept);
            ols.fit(x, y)?;
            let coefficients = ols.coefficients.take();
            let intercept = ols.intercept.take();
            self.coefficients = coefficients;
            self.intercept = intercept;
            return Ok(());
        }

        let n_features = x.ncols();

        let (x_mean, y_mean) = if self.fit_intercept {
            let mut xm = Array1::<f64>::zeros(n_features);
            for j in 0..n_features {
                xm[j] = stable_mean(x.column(j).into_iter());
            }
            let ym = stable_mean(y.iter());
            if xm.iter().any(|v| !v.is_finite()) || !ym.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: "feature or target means overflowed".to_string(),
                });
            }
            (Some(xm), ym)
        } else {
            (None, 0.0)
        };

        let (xc, yc) = match &x_mean {
            Some(xm) => (x - xm, y - y_mean),
            None => (x.clone(), y.clone()),
        };

        let mut gram = xc.t().dot(&xc);
        let rhs = xc.t().dot(&yc);
        if gram.iter().any(|v| !v.is_finite()) || rhs.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "normal equations overflowed".to_string(),
            });
        }
        for i in 0..n_features {
            gram[[i, i]] += self.alpha;
        }
        if gram.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "regularized normal equations overflowed".to_string(),
            });
        }

        let coefficients = solve_cholesky(&gram, &rhs)?;

        let intercept = match &x_mean {
            Some(xm) => y_mean - xm.dot(&coefficients),
            None => 0.0,
        };
        if !intercept.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "intercept overflowed".to_string(),
            });
        }

        self.coefficients = Some(coefficients);
        self.intercept = Some(intercept);
        Ok(())
    }
}

impl Predictor for RidgeRegression {
    type Output = f64;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<f64>> {
        let (coefficients, intercept) = match (&self.coefficients, self.intercept) {
            (Some(c), Some(b)) => (c, b),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "RidgeRegression",
                });
            }
        };

        linear_predict(x, coefficients, intercept)
    }
}

#[derive(Debug, Clone)]
pub struct LassoRegression {
    alpha: f64,
    fit_intercept: bool,
    max_iter: usize,
    tol: f64,
    coefficients: Option<Array1<f64>>,
    intercept: Option<f64>,
    n_iter: Option<usize>,
}

impl Default for LassoRegression {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            fit_intercept: true,
            max_iter: 1000,
            tol: 1e-4,
            coefficients: None,
            intercept: None,
            n_iter: None,
        }
    }
}

impl LassoRegression {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    pub fn with_max_iter(mut self, max_iter: usize) -> Self {
        self.max_iter = max_iter;
        self
    }

    pub fn with_tol(mut self, tol: f64) -> Self {
        self.tol = tol;
        self
    }

    pub fn coefficients(&self) -> Option<&Array1<f64>> {
        self.coefficients.as_ref()
    }

    pub fn intercept(&self) -> Option<f64> {
        self.intercept
    }

    pub fn n_iter(&self) -> Option<usize> {
        self.n_iter
    }
}

impl Estimator for LassoRegression {
    type Target = f64;

    fn fit(&mut self, x: &Array2<f64>, y: &Array1<f64>) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(MlError::InvalidParameter {
                name: "alpha",
                reason: format!("must be finite and non-negative, got {}", self.alpha),
            });
        }
        if self.max_iter == 0 {
            return Err(MlError::InvalidParameter {
                name: "max_iter",
                reason: "must be at least 1".to_string(),
            });
        }
        if !self.tol.is_finite() || self.tol <= 0.0 {
            return Err(MlError::InvalidParameter {
                name: "tol",
                reason: format!("must be finite and positive, got {}", self.tol),
            });
        }
        validate_training(x, y)?;

        let n_samples = x.nrows() as f64;
        let n_features = x.ncols();

        let (x_mean, y_mean) = if self.fit_intercept {
            let mut xm = Array1::<f64>::zeros(n_features);
            for j in 0..n_features {
                xm[j] = stable_mean(x.column(j).into_iter());
            }
            let ym = stable_mean(y.iter());
            if xm.iter().any(|v| !v.is_finite()) || !ym.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: "feature or target means overflowed".to_string(),
                });
            }
            (Some(xm), ym)
        } else {
            (None, 0.0)
        };

        let (xc, yc) = match &x_mean {
            Some(xm) => (x - xm, y - y_mean),
            None => (x.clone(), y.clone()),
        };
        if xc.iter().any(|v| !v.is_finite()) || yc.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "centered training data overflowed".to_string(),
            });
        }

        let mut col_sq = Array1::<f64>::zeros(n_features);
        for j in 0..n_features {
            let sq = xc.column(j).iter().map(|v| v * v).sum::<f64>() / n_samples;
            if !sq.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: format!("squared norm of feature {j} overflowed"),
                });
            }
            if sq == 0.0 && xc.column(j).iter().any(|v| *v != 0.0) {
                return Err(MlError::NonFiniteValue {
                    context: format!("squared norm of feature {j} underflowed to zero"),
                });
            }
            col_sq[j] = sq;
        }

        let mut w = Array1::<f64>::zeros(n_features);
        let mut residual = yc;
        let mut n_iter = 0usize;

        for iteration in 0..self.max_iter {
            n_iter = iteration + 1;
            let mut max_delta = 0.0_f64;
            let mut max_w = 0.0_f64;

            for j in 0..n_features {
                if col_sq[j] == 0.0 {
                    continue;
                }
                let col = xc.column(j);
                let rho = col.dot(&residual) / n_samples + col_sq[j] * w[j];
                if !rho.is_finite() {
                    return Err(MlError::NonFiniteValue {
                        context: format!("coordinate update statistic for feature {j} became non-finite"),
                    });
                }
                let new_w = soft_threshold(rho, self.alpha) / col_sq[j];
                if !new_w.is_finite() {
                    return Err(MlError::NonFiniteValue {
                        context: format!("coefficient {j} became non-finite"),
                    });
                }
                let delta = new_w - w[j];
                if delta != 0.0 {
                    residual.scaled_add(-delta, &col);
                    w[j] = new_w;
                }
                max_delta = max_delta.max(delta.abs());
                max_w = max_w.max(new_w.abs());
            }

            if residual.iter().any(|v| !v.is_finite()) {
                return Err(MlError::NonFiniteValue {
                    context: "residual became non-finite".to_string(),
                });
            }

            if max_delta <= self.tol * max_w.max(1.0) {
                break;
            }
        }

        let intercept = match &x_mean {
            Some(xm) => y_mean - xm.dot(&w),
            None => 0.0,
        };
        if !intercept.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "intercept overflowed".to_string(),
            });
        }

        self.coefficients = Some(w);
        self.intercept = Some(intercept);
        self.n_iter = Some(n_iter);
        Ok(())
    }
}

impl Predictor for LassoRegression {
    type Output = f64;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<f64>> {
        let (coefficients, intercept) = match (&self.coefficients, self.intercept) {
            (Some(c), Some(b)) => (c, b),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "LassoRegression",
                });
            }
        };

        linear_predict(x, coefficients, intercept)
    }
}