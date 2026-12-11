//! Classification estimators and binary/multiclass label utilities.
//!
//! Classification targets are `usize` class indices, not arbitrary Rust strings.
//! Use [`crate::preprocessing::LabelEncoder`] to convert sorted string categories
//! into indices before fitting; predictions are also indices that can be mapped
//! back with [`crate::preprocessing::LabelEncoder::inverse_transform`].
use ndarray::{Array1, Array2};
use serde::{Deserialize, Serialize};

use crate::error::{MlError, Result};
use crate::math::{log_sum_exp, softmax};
use crate::serialization::{deserialize_model, serialize_model, ModelSerialization};
use crate::traits::{Estimator, Predictor};

#[derive(Debug, Clone)]
/// Multiclass logistic regression with gradient descent.
///
/// Targets are `usize` class indices. The default learning rate is `0.01`,
/// maximum iterations `1000`, tolerance `1e-4`, and L2 alpha `0.0`.
pub struct LogisticRegression {
    learning_rate: f64,
    max_iter: usize,
    tol: f64,
    alpha: f64,
    fit_intercept: bool,
    classes: Option<Vec<usize>>,
    weights: Option<Array2<f64>>,
    intercepts: Option<Array1<f64>>,
    n_iter: Option<usize>,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self {
            learning_rate: 0.01,
            max_iter: 1000,
            tol: 1e-4,
            alpha: 0.0,
            fit_intercept: true,
            classes: None,
            weights: None,
            intercepts: None,
            n_iter: None,
        }
    }
}

impl LogisticRegression {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_learning_rate(mut self, learning_rate: f64) -> Self {
        self.learning_rate = learning_rate;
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

    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_fit_intercept(mut self, fit_intercept: bool) -> Self {
        self.fit_intercept = fit_intercept;
        self
    }

    pub fn classes(&self) -> Option<&[usize]> {
        self.classes.as_deref()
    }

    pub fn coefficients(&self) -> Option<&Array2<f64>> {
        self.weights.as_ref()
    }

    pub fn intercepts(&self) -> Option<&Array1<f64>> {
        self.intercepts.as_ref()
    }

    pub fn n_iter(&self) -> Option<usize> {
        self.n_iter
    }
}

fn all_finite_2d(a: &Array2<f64>) -> bool {
    a.iter().all(|v| v.is_finite())
}

fn compute_logits(x: &Array2<f64>, w: &Array2<f64>, b: &Array1<f64>) -> Array2<f64> {
    let mut logits = x.dot(&w.t());
    logits += b;
    logits
}

fn objective(logits: &Array2<f64>, targets: &[usize], w: &Array2<f64>, alpha: f64) -> Option<f64> {
    let n = logits.nrows() as f64;
    let mut total = 0.0_f64;
    for (i, &t) in targets.iter().enumerate() {
        let row = logits.row(i).to_owned();
        let lse = log_sum_exp(&row).ok()?;
        total += lse - logits[[i, t]];
    }
    let mut value = total / n;
    if alpha != 0.0 {
        let penalty = 0.5 * alpha * w.iter().map(|v| v * v).sum::<f64>();
        value += penalty;
    }
    if value.is_finite() { Some(value) } else { None }
}

fn track_best(
    best: &mut Option<(f64, Array2<f64>, Array1<f64>)>,
    value: Option<f64>,
    w: &Array2<f64>,
    b: &Array1<f64>,
) {
    if let Some(v) = value {
        let better = match best {
            Some((best_value, _, _)) => v < *best_value,
            None => true,
        };
        if better {
            *best = Some((v, w.clone(), b.clone()));
        }
    }
}

impl Estimator for LogisticRegression {
    type Target = usize;

    fn fit(&mut self, x: &Array2<f64>, y: &Array1<usize>) -> Result<()> {
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(MlError::InvalidParameter {
                name: "learning_rate",
                reason: format!("must be finite and positive, got {}", self.learning_rate),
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
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(MlError::InvalidParameter {
                name: "alpha",
                reason: format!("must be finite and non-negative, got {}", self.alpha),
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
        if !all_finite_2d(x) {
            return Err(MlError::NonFiniteValue {
                context: "training features".to_string(),
            });
        }

        let mut classes: Vec<usize> = y.iter().copied().collect();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() < 2 {
            return Err(MlError::InvalidParameter {
                name: "y",
                reason: "at least two distinct classes are required".to_string(),
            });
        }

        let n = x.nrows();
        let n_f = n as f64;
        let d = x.ncols();
        let k = classes.len();

        let targets: Vec<usize> = y
            .iter()
            .map(|label| classes.binary_search(label).unwrap_or(0))
            .collect();

        let mut w = Array2::<f64>::zeros((k, d));
        let mut b = Array1::<f64>::zeros(k);
        let mut n_iter = 0usize;
        let mut converged = false;
        let mut best: Option<(f64, Array2<f64>, Array1<f64>)> = None;

        for iteration in 0..self.max_iter {
            n_iter = iteration + 1;

            let logits = compute_logits(x, &w, &b);
            if !all_finite_2d(&logits) {
                return Err(MlError::NonFiniteValue {
                    context: "logits became non-finite during training".to_string(),
                });
            }

            let value = objective(&logits, &targets, &w, self.alpha);
            track_best(&mut best, value, &w, &b);

            let mut probs = Array2::<f64>::zeros((n, k));
            for i in 0..n {
                let row = logits.row(i).to_owned();
                let p = softmax(&row)?;
                probs.row_mut(i).assign(&p);
            }
            for (i, &t) in targets.iter().enumerate() {
                probs[[i, t]] -= 1.0;
            }

            let mut grad_w = probs.t().dot(x) / n_f;
            if self.alpha != 0.0 {
                grad_w += &(&w * self.alpha);
            }
            let grad_b = if self.fit_intercept {
                probs.sum_axis(ndarray::Axis(0)) / n_f
            } else {
                Array1::<f64>::zeros(k)
            };

            if !all_finite_2d(&grad_w) || grad_b.iter().any(|v| !v.is_finite()) {
                return Err(MlError::NonFiniteValue {
                    context: "gradient became non-finite during training".to_string(),
                });
            }

            let max_grad = grad_w
                .iter()
                .chain(grad_b.iter())
                .fold(0.0_f64, |acc, v| acc.max(v.abs()));
            if max_grad <= self.tol {
                converged = true;
                break;
            }

            w.scaled_add(-self.learning_rate, &grad_w);
            b.scaled_add(-self.learning_rate, &grad_b);

            if !all_finite_2d(&w) || b.iter().any(|v| !v.is_finite()) {
                return Err(MlError::NonFiniteValue {
                    context: "parameters became non-finite during training".to_string(),
                });
            }
        }

        if !converged {
            let logits = compute_logits(x, &w, &b);
            if !all_finite_2d(&logits) {
                return Err(MlError::NonFiniteValue {
                    context: "logits became non-finite during training".to_string(),
                });
            }
            let value = objective(&logits, &targets, &w, self.alpha);
            track_best(&mut best, value, &w, &b);
        }

        let (_, best_w, best_b) = best.ok_or_else(|| MlError::NonFiniteValue {
            context: "objective was never finite during training".to_string(),
        })?;

        self.classes = Some(classes);
        self.weights = Some(best_w);
        self.intercepts = Some(best_b);
        self.n_iter = Some(n_iter);
        Ok(())
    }
}

impl Predictor for LogisticRegression {
    type Output = usize;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<usize>> {
        let (classes, w, b) = match (&self.classes, &self.weights, &self.intercepts) {
            (Some(c), Some(w), Some(b)) => (c, w, b),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "LogisticRegression",
                });
            }
        };

        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "prediction matrix has no rows or no columns".to_string(),
            });
        }
        if x.ncols() != w.ncols() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} features", w.ncols()),
                actual: format!("{} features", x.ncols()),
            });
        }
        if !all_finite_2d(x) {
            return Err(MlError::NonFiniteValue {
                context: "prediction features".to_string(),
            });
        }

        let mut logits = x.dot(&w.t());
        logits += b;
        if !all_finite_2d(&logits) {
            return Err(MlError::NonFiniteValue {
                context: "logits overflowed".to_string(),
            });
        }

        let mut out = Vec::with_capacity(x.nrows());
        for row in logits.rows() {
            let mut best = 0usize;
            let mut best_val = row[0];
            for (j, &v) in row.iter().enumerate().skip(1) {
                if v > best_val {
                    best_val = v;
                    best = j;
                }
            }
            out.push(classes[best]);
        }

        Ok(Array1::from_vec(out))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
/// Distance function used by [`KNNClassifier`].
pub enum DistanceMetric {
    #[default]
    Euclidean,
    Manhattan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
/// Voting scheme used to combine [`KNNClassifier`] neighbors.
pub enum KnnWeights {
    #[default]
    Uniform,
    Distance,
}

#[derive(Debug, Clone)]
/// K-nearest-neighbor classifier.
///
/// Targets are `usize` class indices. The default uses `k = 5`, Euclidean
/// distance, and uniform neighbor weights.
pub struct KNNClassifier {
    k: usize,
    metric: DistanceMetric,
    weights: KnnWeights,
    train_x: Option<Array2<f64>>,
    train_y: Option<Array1<usize>>,
    classes: Option<Vec<usize>>,
}

impl Default for KNNClassifier {
    fn default() -> Self {
        Self {
            k: 5,
            metric: DistanceMetric::Euclidean,
            weights: KnnWeights::Uniform,
            train_x: None,
            train_y: None,
            classes: None,
        }
    }
}

impl KNNClassifier {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_k(mut self, k: usize) -> Self {
        self.k = k;
        self
    }

    pub fn with_metric(mut self, metric: DistanceMetric) -> Self {
        self.metric = metric;
        self
    }

    pub fn with_weights(mut self, weights: KnnWeights) -> Self {
        self.weights = weights;
        self
    }

    pub fn classes(&self) -> Option<&[usize]> {
        self.classes.as_deref()
    }
}

fn knn_distance(
    metric: DistanceMetric,
    a: ndarray::ArrayView1<f64>,
    b: ndarray::ArrayView1<f64>,
) -> f64 {
    match metric {
        DistanceMetric::Euclidean => a
            .iter()
            .zip(b.iter())
            .fold(0.0_f64, |acc, (p, q)| acc.hypot(p - q)),
        DistanceMetric::Manhattan => a.iter().zip(b.iter()).map(|(p, q)| (p - q).abs()).sum(),
    }
}

impl Estimator for KNNClassifier {
    type Target = usize;

    fn fit(&mut self, x: &Array2<f64>, y: &Array1<usize>) -> Result<()> {
        if self.k == 0 {
            return Err(MlError::InvalidParameter {
                name: "k",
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
        if !all_finite_2d(x) {
            return Err(MlError::NonFiniteValue {
                context: "training features".to_string(),
            });
        }
        if self.k > x.nrows() {
            return Err(MlError::InvalidParameter {
                name: "k",
                reason: format!(
                    "must not exceed the number of training samples ({}), got {}",
                    x.nrows(),
                    self.k
                ),
            });
        }

        let mut classes: Vec<usize> = y.iter().copied().collect();
        classes.sort_unstable();
        classes.dedup();

        self.train_x = Some(x.clone());
        self.train_y = Some(y.clone());
        self.classes = Some(classes);
        Ok(())
    }
}

impl Predictor for KNNClassifier {
    type Output = usize;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<usize>> {
        let (train_x, train_y, classes) = match (&self.train_x, &self.train_y, &self.classes) {
            (Some(tx), Some(ty), Some(c)) => (tx, ty, c),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "KNNClassifier",
                });
            }
        };

        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "prediction matrix has no rows or no columns".to_string(),
            });
        }
        if x.ncols() != train_x.ncols() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} features", train_x.ncols()),
                actual: format!("{} features", x.ncols()),
            });
        }
        if !all_finite_2d(x) {
            return Err(MlError::NonFiniteValue {
                context: "prediction features".to_string(),
            });
        }

        let n_train = train_x.nrows();
        let k = self.k.min(n_train);
        let mut out = Vec::with_capacity(x.nrows());

        for row in x.rows() {
            let mut dists: Vec<(f64, usize)> = Vec::with_capacity(n_train);
            for (i, t) in train_x.rows().into_iter().enumerate() {
                let d = knn_distance(self.metric, row, t);
                if !d.is_finite() {
                    return Err(MlError::NonFiniteValue {
                        context: "distance overflowed".to_string(),
                    });
                }
                dists.push((d, i));
            }
            dists.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            let neighbors = &dists[..k];

            let mut votes = vec![0.0_f64; classes.len()];
            match self.weights {
                KnnWeights::Uniform => {
                    for &(_, i) in neighbors {
                        if let Ok(c) = classes.binary_search(&train_y[i]) {
                            votes[c] += 1.0;
                        }
                    }
                }
                KnnWeights::Distance => {
                    let has_zero = neighbors.iter().any(|&(d, _)| d == 0.0);
                    let min_distance = neighbors
                        .iter()
                        .map(|&(d, _)| d)
                        .filter(|&d| d > 0.0)
                        .fold(f64::INFINITY, f64::min);
                    for &(d, i) in neighbors {
                        let weight = if has_zero {
                            if d == 0.0 { 1.0 } else { 0.0 }
                        } else {
                            min_distance / d
                        };
                        if let Ok(c) = classes.binary_search(&train_y[i]) {
                            votes[c] += weight;
                        }
                    }
                }
            }

            let mut best = 0usize;
            let mut best_votes = votes[0];
            for (c, &v) in votes.iter().enumerate().skip(1) {
                if v > best_votes {
                    best_votes = v;
                    best = c;
                }
            }
            out.push(classes[best]);
        }

        Ok(Array1::from_vec(out))
    }
}

fn mean_and_variance(values: &[f64]) -> (f64, f64) {
    let max_abs = values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
    if max_abs == 0.0 {
        return (0.0, 0.0);
    }
    let n = values.len() as f64;
    let mut m = 0.0_f64;
    for (i, v) in values.iter().enumerate() {
        m += (v / max_abs - m) / (i as f64 + 1.0);
    }
    let mut sum_sq = 0.0_f64;
    for v in values {
        let d = v / max_abs - m;
        sum_sq += d * d;
    }
    let var_norm = sum_sq / n;
    (m * max_abs, var_norm * max_abs * max_abs)
}

#[derive(Debug, Clone)]
/// Gaussian naive-Bayes classifier.
///
/// Targets are `usize` class indices. The default variance smoothing is `1e-9`.
pub struct GaussianNB {
    var_smoothing: f64,
    classes: Option<Vec<usize>>,
    means: Option<Array2<f64>>,
    variances: Option<Array2<f64>>,
    priors: Option<Array1<f64>>,
}

impl Default for GaussianNB {
    fn default() -> Self {
        Self {
            var_smoothing: 1e-9,
            classes: None,
            means: None,
            variances: None,
            priors: None,
        }
    }
}

impl GaussianNB {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_var_smoothing(mut self, var_smoothing: f64) -> Self {
        self.var_smoothing = var_smoothing;
        self
    }

    pub fn classes(&self) -> Option<&[usize]> {
        self.classes.as_deref()
    }

    pub fn means(&self) -> Option<&Array2<f64>> {
        self.means.as_ref()
    }

    pub fn variances(&self) -> Option<&Array2<f64>> {
        self.variances.as_ref()
    }

    pub fn priors(&self) -> Option<&Array1<f64>> {
        self.priors.as_ref()
    }
}

impl Estimator for GaussianNB {
    type Target = usize;

    fn fit(&mut self, x: &Array2<f64>, y: &Array1<usize>) -> Result<()> {
        if !self.var_smoothing.is_finite() || self.var_smoothing < 0.0 {
            return Err(MlError::InvalidParameter {
                name: "var_smoothing",
                reason: format!(
                    "must be finite and non-negative, got {}",
                    self.var_smoothing
                ),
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
        if !all_finite_2d(x) {
            return Err(MlError::NonFiniteValue {
                context: "training features".to_string(),
            });
        }

        let mut classes: Vec<usize> = y.iter().copied().collect();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() < 2 {
            return Err(MlError::InvalidParameter {
                name: "y",
                reason: "at least two distinct classes are required".to_string(),
            });
        }

        let n = x.nrows();
        let d = x.ncols();
        let k = classes.len();

        let mut members: Vec<Vec<usize>> = vec![Vec::new(); k];
        for (i, label) in y.iter().enumerate() {
            if let Ok(c) = classes.binary_search(label) {
                members[c].push(i);
            }
        }

        let mut means = Array2::<f64>::zeros((k, d));
        let mut variances = Array2::<f64>::zeros((k, d));
        let mut priors = Array1::<f64>::zeros(k);

        for c in 0..k {
            priors[c] = members[c].len() as f64 / n as f64;
            for j in 0..d {
                let values: Vec<f64> = members[c].iter().map(|&i| x[[i, j]]).collect();
                let (m, v) = mean_and_variance(&values);
                if !m.is_finite() || !v.is_finite() {
                    return Err(MlError::NonFiniteValue {
                        context: format!(
                            "statistics of feature {j} for class index {c} overflowed"
                        ),
                    });
                }
                means[[c, j]] = m;
                variances[[c, j]] = v;
            }
        }

        let mut max_global_var = 0.0_f64;
        for j in 0..d {
            let column: Vec<f64> = x.column(j).iter().copied().collect();
            let (m, v) = mean_and_variance(&column);
            if !m.is_finite() || !v.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: format!("global statistics of feature {j} overflowed"),
                });
            }
            max_global_var = max_global_var.max(v);
        }

        let epsilon = self.var_smoothing * max_global_var;
        if !epsilon.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "variance smoothing term overflowed".to_string(),
            });
        }
        variances.mapv_inplace(|v| v + epsilon);

        if variances.iter().any(|v| !v.is_finite()) {
            return Err(MlError::NonFiniteValue {
                context: "smoothed variances overflowed".to_string(),
            });
        }
        if variances.iter().any(|v| *v <= 0.0) {
            return Err(MlError::Singular {
                context: "a feature variance is zero after smoothing; likelihood is undefined"
                    .to_string(),
            });
        }

        self.classes = Some(classes);
        self.means = Some(means);
        self.variances = Some(variances);
        self.priors = Some(priors);
        Ok(())
    }
}

impl Predictor for GaussianNB {
    type Output = usize;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<usize>> {
        let (classes, means, variances, priors) =
            match (&self.classes, &self.means, &self.variances, &self.priors) {
                (Some(c), Some(m), Some(v), Some(p)) => (c, m, v, p),
                _ => {
                    return Err(MlError::NotFitted {
                        estimator: "GaussianNB",
                    });
                }
            };

        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "prediction matrix has no rows or no columns".to_string(),
            });
        }
        if x.ncols() != means.ncols() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} features", means.ncols()),
                actual: format!("{} features", x.ncols()),
            });
        }
        if !all_finite_2d(x) {
            return Err(MlError::NonFiniteValue {
                context: "prediction features".to_string(),
            });
        }

        let ln_two_pi = (2.0 * std::f64::consts::PI).ln();
        let k = classes.len();
        let mut out = Vec::with_capacity(x.nrows());

        for row in x.rows() {
            let mut best = 0usize;
            let mut best_ll = f64::NEG_INFINITY;
            for c in 0..k {
                let mut ll = priors[c].ln();
                for (j, &value) in row.iter().enumerate() {
                    let var = variances[[c, j]];
                    let z = (value - means[[c, j]]) / var.sqrt();
                    ll -= 0.5 * (ln_two_pi + var.ln() + z * z);
                }
                if !ll.is_finite() {
                    return Err(MlError::NonFiniteValue {
                        context: "log probability became non-finite".to_string(),
                    });
                }
                if ll > best_ll {
                    best_ll = ll;
                    best = c;
                }
            }
            out.push(classes[best]);
        }

        Ok(Array1::from_vec(out))
    }
}

#[derive(Debug, Clone)]
/// Multinomial naive-Bayes classifier for non-negative count features.
///
/// Targets are `usize` class indices. The default additive smoothing is `1.0`.
pub struct MultinomialNB {
    alpha: f64,
    classes: Option<Vec<usize>>,
    feature_log_prob: Option<Array2<f64>>,
    priors: Option<Array1<f64>>,
}

impl Default for MultinomialNB {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            classes: None,
            feature_log_prob: None,
            priors: None,
        }
    }
}

impl MultinomialNB {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn classes(&self) -> Option<&[usize]> {
        self.classes.as_deref()
    }

    pub fn feature_log_prob(&self) -> Option<&Array2<f64>> {
        self.feature_log_prob.as_ref()
    }

    pub fn priors(&self) -> Option<&Array1<f64>> {
        self.priors.as_ref()
    }
}

fn validate_counts(x: &Array2<f64>, what: &str) -> Result<()> {
    if !all_finite_2d(x) {
        return Err(MlError::NonFiniteValue {
            context: what.to_string(),
        });
    }
    if x.iter().any(|v| *v < 0.0) {
        return Err(MlError::InvalidParameter {
            name: "x",
            reason: format!("{what} must be non-negative"),
        });
    }
    Ok(())
}

impl Estimator for MultinomialNB {
    type Target = usize;

    fn fit(&mut self, x: &Array2<f64>, y: &Array1<usize>) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(MlError::InvalidParameter {
                name: "alpha",
                reason: format!("must be finite and non-negative, got {}", self.alpha),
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
        validate_counts(x, "training features")?;

        let mut classes: Vec<usize> = y.iter().copied().collect();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() < 2 {
            return Err(MlError::InvalidParameter {
                name: "y",
                reason: "at least two distinct classes are required".to_string(),
            });
        }

        let n = x.nrows();
        let d = x.ncols();
        let k = classes.len();

        let mut counts = Array2::<f64>::zeros((k, d));
        let mut class_counts = vec![0usize; k];
        for (i, label) in y.iter().enumerate() {
            if let Ok(c) = classes.binary_search(label) {
                class_counts[c] += 1;
                for j in 0..d {
                    counts[[c, j]] += x[[i, j]];
                }
            }
        }
        if !all_finite_2d(&counts) {
            return Err(MlError::NonFiniteValue {
                context: "feature counts overflowed".to_string(),
            });
        }

        let mut priors = Array1::<f64>::zeros(k);
        let mut log_prob = Array2::<f64>::zeros((k, d));
        for c in 0..k {
            priors[c] = class_counts[c] as f64 / n as f64;
            let total: f64 = counts.row(c).sum();
            let denom = total + self.alpha * d as f64;
            if !total.is_finite() || !denom.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: format!("smoothed total for class index {c} overflowed"),
                });
            }
            if denom == 0.0 {
                return Err(MlError::InvalidParameter {
                    name: "alpha",
                    reason: format!(
                        "class index {c} has zero total feature count and alpha is 0; conditional probabilities are undefined"
                    ),
                });
            }
            let log_denom = denom.ln();
            for j in 0..d {
                let numer = counts[[c, j]] + self.alpha;
                if !numer.is_finite() {
                    return Err(MlError::NonFiniteValue {
                        context: format!("smoothed count of feature {j} overflowed"),
                    });
                }
                log_prob[[c, j]] = if numer == 0.0 {
                    f64::NEG_INFINITY
                } else {
                    numer.ln() - log_denom
                };
            }
        }

        if log_prob.iter().any(|v| v.is_nan() || *v == f64::INFINITY) {
            return Err(MlError::NonFiniteValue {
                context: "feature log probabilities are invalid".to_string(),
            });
        }

        self.classes = Some(classes);
        self.feature_log_prob = Some(log_prob);
        self.priors = Some(priors);
        Ok(())
    }
}

impl Predictor for MultinomialNB {
    type Output = usize;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<usize>> {
        let (classes, log_prob, priors) =
            match (&self.classes, &self.feature_log_prob, &self.priors) {
                (Some(c), Some(l), Some(p)) => (c, l, p),
                _ => {
                    return Err(MlError::NotFitted {
                        estimator: "MultinomialNB",
                    });
                }
            };

        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "prediction matrix has no rows or no columns".to_string(),
            });
        }
        if x.ncols() != log_prob.ncols() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} features", log_prob.ncols()),
                actual: format!("{} features", x.ncols()),
            });
        }
        validate_counts(x, "prediction features")?;

        let k = classes.len();
        let mut out = Vec::with_capacity(x.nrows());

        for row in x.rows() {
            let mut best: Option<usize> = None;
            let mut best_ll = f64::NEG_INFINITY;
            for c in 0..k {
                let mut ll = priors[c].ln();
                for (j, &value) in row.iter().enumerate() {
                    if value == 0.0 {
                        continue;
                    }
                    ll += value * log_prob[[c, j]];
                }
                if ll.is_nan() || ll == f64::INFINITY {
                    return Err(MlError::NonFiniteValue {
                        context: "log probability became invalid".to_string(),
                    });
                }
                if ll > best_ll || (best.is_none() && ll.is_finite()) {
                    best_ll = ll;
                    best = Some(c);
                }
            }
            match best {
                Some(c) => out.push(classes[c]),
                None => {
                    return Err(MlError::Singular {
                        context: "sample has zero likelihood under every class".to_string(),
                    });
                }
            }
        }

        Ok(Array1::from_vec(out))
    }
}

#[derive(Debug, Clone)]
/// Bernoulli naive-Bayes classifier for binary or thresholded features.
///
/// Targets are `usize` class indices. The default threshold is `0.0` and
/// additive smoothing is `1.0`.
pub struct BernoulliNB {
    alpha: f64,
    binarize: f64,
    classes: Option<Vec<usize>>,
    feature_log_prob: Option<Array2<f64>>,
    feature_log_prob_neg: Option<Array2<f64>>,
    priors: Option<Array1<f64>>,
}

impl Default for BernoulliNB {
    fn default() -> Self {
        Self {
            alpha: 1.0,
            binarize: 0.0,
            classes: None,
            feature_log_prob: None,
            feature_log_prob_neg: None,
            priors: None,
        }
    }
}

impl BernoulliNB {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_alpha(mut self, alpha: f64) -> Self {
        self.alpha = alpha;
        self
    }

    pub fn with_binarize(mut self, binarize: f64) -> Self {
        self.binarize = binarize;
        self
    }

    pub fn classes(&self) -> Option<&[usize]> {
        self.classes.as_deref()
    }

    pub fn feature_log_prob(&self) -> Option<&Array2<f64>> {
        self.feature_log_prob.as_ref()
    }

    pub fn feature_log_prob_neg(&self) -> Option<&Array2<f64>> {
        self.feature_log_prob_neg.as_ref()
    }

    pub fn priors(&self) -> Option<&Array1<f64>> {
        self.priors.as_ref()
    }
}

fn smoothed_log(numer: f64, log_denom: f64) -> f64 {
    if numer == 0.0 {
        f64::NEG_INFINITY
    } else {
        numer.ln() - log_denom
    }
}

impl Estimator for BernoulliNB {
    type Target = usize;

    fn fit(&mut self, x: &Array2<f64>, y: &Array1<usize>) -> Result<()> {
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(MlError::InvalidParameter {
                name: "alpha",
                reason: format!("must be finite and non-negative, got {}", self.alpha),
            });
        }
        if !self.binarize.is_finite() {
            return Err(MlError::InvalidParameter {
                name: "binarize",
                reason: format!("must be finite, got {}", self.binarize),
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
        if !all_finite_2d(x) {
            return Err(MlError::NonFiniteValue {
                context: "training features".to_string(),
            });
        }

        let mut classes: Vec<usize> = y.iter().copied().collect();
        classes.sort_unstable();
        classes.dedup();
        if classes.len() < 2 {
            return Err(MlError::InvalidParameter {
                name: "y",
                reason: "at least two distinct classes are required".to_string(),
            });
        }

        let n = x.nrows();
        let d = x.ncols();
        let k = classes.len();

        let mut present = Array2::<f64>::zeros((k, d));
        let mut class_counts = vec![0usize; k];
        for (i, label) in y.iter().enumerate() {
            if let Ok(c) = classes.binary_search(label) {
                class_counts[c] += 1;
                for j in 0..d {
                    if x[[i, j]] > self.binarize {
                        present[[c, j]] += 1.0;
                    }
                }
            }
        }

        let mut priors = Array1::<f64>::zeros(k);
        let mut log_pos = Array2::<f64>::zeros((k, d));
        let mut log_neg = Array2::<f64>::zeros((k, d));
        for c in 0..k {
            let n_c = class_counts[c] as f64;
            priors[c] = n_c / n as f64;
            let denom = n_c + 2.0 * self.alpha;
            if !denom.is_finite() || denom <= 0.0 {
                return Err(MlError::InvalidParameter {
                    name: "alpha",
                    reason: format!(
                        "smoothed sample count for class index {c} is not positive; probabilities are undefined"
                    ),
                });
            }
            let log_denom = denom.ln();
            for j in 0..d {
                let on = present[[c, j]];
                log_pos[[c, j]] = smoothed_log(on + self.alpha, log_denom);
                log_neg[[c, j]] = smoothed_log(n_c - on + self.alpha, log_denom);
            }
        }

        if log_pos
            .iter()
            .chain(log_neg.iter())
            .any(|v| v.is_nan() || *v == f64::INFINITY)
        {
            return Err(MlError::NonFiniteValue {
                context: "feature log probabilities are invalid".to_string(),
            });
        }

        self.classes = Some(classes);
        self.feature_log_prob = Some(log_pos);
        self.feature_log_prob_neg = Some(log_neg);
        self.priors = Some(priors);
        Ok(())
    }
}

impl Predictor for BernoulliNB {
    type Output = usize;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<usize>> {
        let (classes, log_pos, log_neg, priors) = match (
            &self.classes,
            &self.feature_log_prob,
            &self.feature_log_prob_neg,
            &self.priors,
        ) {
            (Some(c), Some(p), Some(n), Some(pr)) => (c, p, n, pr),
            _ => {
                return Err(MlError::NotFitted {
                    estimator: "BernoulliNB",
                });
            }
        };

        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "prediction matrix has no rows or no columns".to_string(),
            });
        }
        if x.ncols() != log_pos.ncols() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} features", log_pos.ncols()),
                actual: format!("{} features", x.ncols()),
            });
        }
        if !all_finite_2d(x) {
            return Err(MlError::NonFiniteValue {
                context: "prediction features".to_string(),
            });
        }

        let k = classes.len();
        let mut out = Vec::with_capacity(x.nrows());

        for row in x.rows() {
            let mut best: Option<usize> = None;
            let mut best_ll = f64::NEG_INFINITY;
            for c in 0..k {
                let mut ll = priors[c].ln();
                for (j, &value) in row.iter().enumerate() {
                    ll += if value > self.binarize {
                        log_pos[[c, j]]
                    } else {
                        log_neg[[c, j]]
                    };
                }
                if ll.is_nan() || ll == f64::INFINITY {
                    return Err(MlError::NonFiniteValue {
                        context: "log probability became invalid".to_string(),
                    });
                }
                if ll > best_ll || (best.is_none() && ll.is_finite()) {
                    best_ll = ll;
                    best = Some(c);
                }
            }
            match best {
                Some(c) => out.push(classes[c]),
                None => {
                    return Err(MlError::Singular {
                        context: "sample has zero likelihood under every class".to_string(),
                    });
                }
            }
        }

        Ok(Array1::from_vec(out))
    }
}

#[derive(Serialize, Deserialize)]
struct LogisticRegressionState {
    learning_rate: f64,
    max_iter: usize,
    tol: f64,
    alpha: f64,
    fit_intercept: bool,
    classes: Option<Vec<usize>>,
    weights: Option<Array2<f64>>,
    intercepts: Option<Array1<f64>>,
    n_iter: Option<usize>,
}

#[derive(Serialize, Deserialize)]
struct KNNClassifierState {
    k: usize,
    metric: DistanceMetric,
    weights: KnnWeights,
    train_x: Option<Array2<f64>>,
    train_y: Option<Array1<usize>>,
    classes: Option<Vec<usize>>,
}

#[derive(Serialize, Deserialize)]
struct GaussianNBState {
    var_smoothing: f64,
    classes: Option<Vec<usize>>,
    means: Option<Array2<f64>>,
    variances: Option<Array2<f64>>,
    priors: Option<Array1<f64>>,
}

#[derive(Serialize, Deserialize)]
struct MultinomialNBState {
    alpha: f64,
    classes: Option<Vec<usize>>,
    feature_log_prob: Option<Vec<Vec<Option<f64>>>>,
    priors: Option<Array1<f64>>,
}

#[derive(Serialize, Deserialize)]
struct BernoulliNBState {
    alpha: f64,
    binarize: f64,
    classes: Option<Vec<usize>>,
    feature_log_prob: Option<Vec<Vec<Option<f64>>>>,
    feature_log_prob_neg: Option<Vec<Vec<Option<f64>>>>,
    priors: Option<Array1<f64>>,
}

fn invalid_serialized_state(message: impl Into<String>) -> MlError {
    MlError::Serialization(message.into())
}

fn validate_positive_finite(
    estimator: &str,
    parameter: &str,
    value: f64,
) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(invalid_serialized_state(format!(
            "{estimator} has an invalid {parameter}"
        )));
    }
    Ok(())
}

fn validate_nonnegative_finite(
    estimator: &str,
    parameter: &str,
    value: f64,
) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(invalid_serialized_state(format!(
            "{estimator} has an invalid {parameter}"
        )));
    }
    Ok(())
}

fn validate_sorted_classes(
    estimator: &str,
    classes: &[usize],
    min_classes: usize,
) -> Result<()> {
    if classes.len() < min_classes || classes.windows(2).any(|pair| pair[0] >= pair[1]) {
        return Err(invalid_serialized_state(format!(
            "{estimator} has invalid class labels"
        )));
    }
    Ok(())
}

fn validate_priors(
    estimator: &str,
    classes: &[usize],
    priors: &Array1<f64>,
) -> Result<()> {
    if priors.len() != classes.len() {
        return Err(invalid_serialized_state(format!(
            "{estimator} prior dimensions do not match its classes"
        )));
    }

    if priors
        .iter()
        .any(|prior| !prior.is_finite() || *prior <= 0.0 || *prior > 1.0)
    {
        return Err(invalid_serialized_state(format!(
            "{estimator} contains invalid class priors"
        )));
    }

    let sum: f64 = priors.iter().sum();
    if !sum.is_finite() || (sum - 1.0).abs() > 1e-8 {
        return Err(invalid_serialized_state(format!(
            "{estimator} class priors do not sum to one"
        )));
    }

    Ok(())
}

fn validate_logistic_configuration(state: &LogisticRegressionState) -> Result<()> {
    validate_positive_finite(
        "LogisticRegression",
        "learning_rate",
        state.learning_rate,
    )?;
    validate_nonnegative_finite("LogisticRegression", "max_iter", state.max_iter as f64)?;

    if state.max_iter == 0 {
        return Err(invalid_serialized_state(
            "LogisticRegression has an invalid max_iter",
        ));
    }

    validate_positive_finite("LogisticRegression", "tol", state.tol)?;
    validate_nonnegative_finite("LogisticRegression", "alpha", state.alpha)
}

fn validate_logistic_fitted_state(state: &LogisticRegressionState) -> Result<()> {
    match (
        &state.classes,
        &state.weights,
        &state.intercepts,
        state.n_iter,
    ) {
        (None, None, None, None) => Ok(()),
        (Some(classes), Some(weights), Some(intercepts), Some(n_iter)) => {
            validate_sorted_classes("LogisticRegression", classes, 2)?;

            if n_iter == 0 || n_iter > state.max_iter {
                return Err(invalid_serialized_state(
                    "LogisticRegression has an invalid iteration count",
                ));
            }

            if weights.nrows() != classes.len() || weights.ncols() == 0 {
                return Err(invalid_serialized_state(
                    "LogisticRegression weight dimensions do not match its classes",
                ));
            }

            if intercepts.len() != classes.len() {
                return Err(invalid_serialized_state(
                    "LogisticRegression intercept dimensions do not match its classes",
                ));
            }

            if !all_finite_2d(weights) || intercepts.iter().any(|value| !value.is_finite()) {
                return Err(invalid_serialized_state(
                    "LogisticRegression contains non-finite learned parameters",
                ));
            }

            if !state.fit_intercept && intercepts.iter().any(|value| *value != 0.0) {
                return Err(invalid_serialized_state(
                    "LogisticRegression has non-zero intercepts while fit_intercept is false",
                ));
            }

            Ok(())
        }
        _ => Err(invalid_serialized_state(
            "LogisticRegression has inconsistent fitted and unfitted state",
        )),
    }
}

impl ModelSerialization for LogisticRegression {
    fn to_json(&self) -> Result<String> {
        let state = LogisticRegressionState {
            learning_rate: self.learning_rate,
            max_iter: self.max_iter,
            tol: self.tol,
            alpha: self.alpha,
            fit_intercept: self.fit_intercept,
            classes: self.classes.clone(),
            weights: self.weights.clone(),
            intercepts: self.intercepts.clone(),
            n_iter: self.n_iter,
        };

        serialize_model("LogisticRegression", &state)
    }

    fn from_json(json: &str) -> Result<Self> {
        let state: LogisticRegressionState =
            deserialize_model(json, "LogisticRegression")?;

        validate_logistic_configuration(&state)?;
        validate_logistic_fitted_state(&state)?;

        Ok(Self {
            learning_rate: state.learning_rate,
            max_iter: state.max_iter,
            tol: state.tol,
            alpha: state.alpha,
            fit_intercept: state.fit_intercept,
            classes: state.classes,
            weights: state.weights,
            intercepts: state.intercepts,
            n_iter: state.n_iter,
        })
    }
}

impl ModelSerialization for KNNClassifier {
    fn to_json(&self) -> Result<String> {
        let state = KNNClassifierState {
            k: self.k,
            metric: self.metric,
            weights: self.weights,
            train_x: self.train_x.clone(),
            train_y: self.train_y.clone(),
            classes: self.classes.clone(),
        };

        serialize_model("KNNClassifier", &state)
    }

    fn from_json(json: &str) -> Result<Self> {
        let state: KNNClassifierState = deserialize_model(json, "KNNClassifier")?;

        if state.k == 0 {
            return Err(invalid_serialized_state(
                "KNNClassifier has an invalid k",
            ));
        }

        match (&state.train_x, &state.train_y, &state.classes) {
            (None, None, None) => {}
            (Some(train_x), Some(train_y), Some(classes)) => {
                if train_x.nrows() == 0 || train_x.ncols() == 0 {
                    return Err(invalid_serialized_state(
                        "KNNClassifier has an empty training feature matrix",
                    ));
                }

                if train_y.len() != train_x.nrows() {
                    return Err(invalid_serialized_state(
                        "KNNClassifier training labels do not match its training samples",
                    ));
                }

                if state.k > train_x.nrows() {
                    return Err(invalid_serialized_state(
                        "KNNClassifier k exceeds the number of training samples",
                    ));
                }

                if !all_finite_2d(train_x) {
                    return Err(invalid_serialized_state(
                        "KNNClassifier contains non-finite training features",
                    ));
                }

                validate_sorted_classes("KNNClassifier", classes, 1)?;

                let mut expected_classes: Vec<usize> = train_y.iter().copied().collect();
                expected_classes.sort_unstable();
                expected_classes.dedup();

                if &expected_classes != classes {
                    return Err(invalid_serialized_state(
                        "KNNClassifier class labels do not match its training labels",
                    ));
                }
            }
            _ => {
                return Err(invalid_serialized_state(
                    "KNNClassifier has inconsistent fitted and unfitted state",
                ));
            }
        }

        Ok(Self {
            k: state.k,
            metric: state.metric,
            weights: state.weights,
            train_x: state.train_x,
            train_y: state.train_y,
            classes: state.classes,
        })
    }
}

impl ModelSerialization for GaussianNB {
    fn to_json(&self) -> Result<String> {
        let state = GaussianNBState {
            var_smoothing: self.var_smoothing,
            classes: self.classes.clone(),
            means: self.means.clone(),
            variances: self.variances.clone(),
            priors: self.priors.clone(),
        };

        serialize_model("GaussianNB", &state)
    }

    fn from_json(json: &str) -> Result<Self> {
        let state: GaussianNBState = deserialize_model(json, "GaussianNB")?;

        validate_nonnegative_finite(
            "GaussianNB",
            "var_smoothing",
            state.var_smoothing,
        )?;

        match (
            &state.classes,
            &state.means,
            &state.variances,
            &state.priors,
        ) {
            (None, None, None, None) => {}
            (Some(classes), Some(means), Some(variances), Some(priors)) => {
                validate_sorted_classes("GaussianNB", classes, 2)?;
                validate_priors("GaussianNB", classes, priors)?;

                if means.nrows() != classes.len()
                    || variances.nrows() != classes.len()
                    || means.ncols() == 0
                    || means.ncols() != variances.ncols()
                {
                    return Err(invalid_serialized_state(
                        "GaussianNB learned parameter dimensions are inconsistent",
                    ));
                }

                if !all_finite_2d(means)
                    || variances
                        .iter()
                        .any(|value| !value.is_finite() || *value <= 0.0)
                {
                    return Err(invalid_serialized_state(
                        "GaussianNB contains invalid learned parameters",
                    ));
                }
            }
            _ => {
                return Err(invalid_serialized_state(
                    "GaussianNB has inconsistent fitted and unfitted state",
                ));
            }
        }

        Ok(Self {
            var_smoothing: state.var_smoothing,
            classes: state.classes,
            means: state.means,
            variances: state.variances,
            priors: state.priors,
        })
    }
}

fn encode_log_probability_matrix(matrix: &Array2<f64>) -> Vec<Vec<Option<f64>>> {
    matrix
        .rows()
        .into_iter()
        .map(|row| {
            row.iter()
                .map(|value| {
                    if *value == f64::NEG_INFINITY {
                        None
                    } else {
                        Some(*value)
                    }
                })
                .collect()
        })
        .collect()
}

fn decode_log_probability_matrix(
    estimator: &str,
    field: &str,
    rows: Vec<Vec<Option<f64>>>,
) -> Result<Array2<f64>> {
    if rows.is_empty() || rows[0].is_empty() {
        return Err(invalid_serialized_state(format!(
            "{estimator} has an empty {field} matrix"
        )));
    }

    let n_rows = rows.len();
    let n_cols = rows[0].len();
    let mut values = Vec::with_capacity(n_rows.saturating_mul(n_cols));

    for row in rows {
        if row.len() != n_cols {
            return Err(invalid_serialized_state(format!(
                "{estimator} has inconsistent dimensions in {field}"
            )));
        }

        for value in row {
            match value {
                Some(value) if value.is_finite() => values.push(value),
                Some(_) => {
                    return Err(invalid_serialized_state(format!(
                        "{estimator} contains a non-finite value in {field}"
                    )));
                }
                None => values.push(f64::NEG_INFINITY),
            }
        }
    }

    Array2::from_shape_vec((n_rows, n_cols), values).map_err(|error| {
        invalid_serialized_state(format!(
            "{estimator} has invalid {field} dimensions: {error}"
        ))
    })
}

fn validate_log_probability_values(
    estimator: &str,
    field: &str,
    matrix: &Array2<f64>,
) -> Result<()> {
    if matrix.iter().any(|value| {
        value.is_nan() || *value == f64::INFINITY || *value > 1e-10
    }) {
        return Err(invalid_serialized_state(format!(
            "{estimator} contains invalid values in {field}"
        )));
    }

    Ok(())
}

fn log_sum_exp_values(values: ndarray::ArrayView1<'_, f64>) -> Option<f64> {
    let max = values
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    if !max.is_finite() {
        return None;
    }

    let sum: f64 = values.iter().map(|value| (*value - max).exp()).sum();
    if !sum.is_finite() || sum <= 0.0 {
        return None;
    }

    let result = max + sum.ln();
    if result.is_finite() {
        Some(result)
    } else {
        None
    }
}

fn validate_multinomial_log_prob(
    matrix: &Array2<f64>,
) -> Result<()> {
    validate_log_probability_values(
        "MultinomialNB",
        "feature log probabilities",
        matrix,
    )?;

    for row in matrix.rows() {
        let normalizer = log_sum_exp_values(row).ok_or_else(|| {
            invalid_serialized_state(
                "MultinomialNB has a class with no finite feature log probabilities",
            )
        })?;

        if normalizer.abs() > 1e-8 {
            return Err(invalid_serialized_state(
                "MultinomialNB feature log probabilities are not normalized",
            ));
        }
    }

    Ok(())
}

impl ModelSerialization for MultinomialNB {
    fn to_json(&self) -> Result<String> {
        let state = MultinomialNBState {
            alpha: self.alpha,
            classes: self.classes.clone(),
            feature_log_prob: self
                .feature_log_prob
                .as_ref()
                .map(encode_log_probability_matrix),
            priors: self.priors.clone(),
        };

        serialize_model("MultinomialNB", &state)
    }

    fn from_json(json: &str) -> Result<Self> {
        let state: MultinomialNBState = deserialize_model(json, "MultinomialNB")?;

        validate_nonnegative_finite("MultinomialNB", "alpha", state.alpha)?;

        let feature_log_prob = match (
            &state.classes,
            &state.feature_log_prob,
            &state.priors,
        ) {
            (None, None, None) => None,
            (Some(classes), Some(_), Some(priors)) => {
                validate_sorted_classes("MultinomialNB", classes, 2)?;
                validate_priors("MultinomialNB", classes, priors)?;

                let rows = state.feature_log_prob.ok_or_else(|| {
                    invalid_serialized_state(
                        "MultinomialNB is missing feature log probabilities",
                    )
                })?;

                let matrix = decode_log_probability_matrix(
                    "MultinomialNB",
                    "feature log probabilities",
                    rows,
                )?;

                if matrix.nrows() != classes.len() || matrix.ncols() == 0 {
                    return Err(invalid_serialized_state(
                        "MultinomialNB feature log probability dimensions do not match its classes",
                    ));
                }

                validate_multinomial_log_prob(&matrix)?;
                Some(matrix)
            }
            _ => {
                return Err(invalid_serialized_state(
                    "MultinomialNB has inconsistent fitted and unfitted state",
                ));
            }
        };

        Ok(Self {
            alpha: state.alpha,
            classes: state.classes,
            feature_log_prob,
            priors: state.priors,
        })
    }
}

fn log_add_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }

    let max = a.max(b);
    max + ((a - max).exp() + (b - max).exp()).ln()
}

fn validate_bernoulli_log_prob(
    log_pos: &Array2<f64>,
    log_neg: &Array2<f64>,
) -> Result<()> {
    validate_log_probability_values(
        "BernoulliNB",
        "positive feature log probabilities",
        log_pos,
    )?;
    validate_log_probability_values(
        "BernoulliNB",
        "negative feature log probabilities",
        log_neg,
    )?;

    if log_pos.dim() != log_neg.dim() {
        return Err(invalid_serialized_state(
            "BernoulliNB positive and negative feature log probability dimensions differ",
        ));
    }

    for (&positive, &negative) in log_pos.iter().zip(log_neg.iter()) {
        let normalizer = log_add_exp(positive, negative);

        if !normalizer.is_finite() || normalizer.abs() > 1e-8 {
            return Err(invalid_serialized_state(
                "BernoulliNB positive and negative feature probabilities are inconsistent",
            ));
        }
    }

    Ok(())
}

impl ModelSerialization for BernoulliNB {
    fn to_json(&self) -> Result<String> {
        let state = BernoulliNBState {
            alpha: self.alpha,
            binarize: self.binarize,
            classes: self.classes.clone(),
            feature_log_prob: self
                .feature_log_prob
                .as_ref()
                .map(encode_log_probability_matrix),
            feature_log_prob_neg: self
                .feature_log_prob_neg
                .as_ref()
                .map(encode_log_probability_matrix),
            priors: self.priors.clone(),
        };

        serialize_model("BernoulliNB", &state)
    }

    fn from_json(json: &str) -> Result<Self> {
        let state: BernoulliNBState = deserialize_model(json, "BernoulliNB")?;

        validate_nonnegative_finite("BernoulliNB", "alpha", state.alpha)?;
        if !state.binarize.is_finite() {
            return Err(invalid_serialized_state(
                "BernoulliNB has an invalid binarize threshold",
            ));
        }

        let (feature_log_prob, feature_log_prob_neg) = match (
            &state.classes,
            &state.feature_log_prob,
            &state.feature_log_prob_neg,
            &state.priors,
        ) {
            (None, None, None, None) => (None, None),
            (Some(classes), Some(_), Some(_), Some(priors)) => {
                validate_sorted_classes("BernoulliNB", classes, 2)?;
                validate_priors("BernoulliNB", classes, priors)?;

                let positive_rows = state.feature_log_prob.ok_or_else(|| {
                    invalid_serialized_state(
                        "BernoulliNB is missing positive feature log probabilities",
                    )
                })?;
                let negative_rows = state.feature_log_prob_neg.ok_or_else(|| {
                    invalid_serialized_state(
                        "BernoulliNB is missing negative feature log probabilities",
                    )
                })?;

                let log_pos = decode_log_probability_matrix(
                    "BernoulliNB",
                    "positive feature log probabilities",
                    positive_rows,
                )?;
                let log_neg = decode_log_probability_matrix(
                    "BernoulliNB",
                    "negative feature log probabilities",
                    negative_rows,
                )?;

                if log_pos.nrows() != classes.len() || log_pos.ncols() == 0 {
                    return Err(invalid_serialized_state(
                        "BernoulliNB feature log probability dimensions do not match its classes",
                    ));
                }

                validate_bernoulli_log_prob(&log_pos, &log_neg)?;
                (Some(log_pos), Some(log_neg))
            }
            _ => {
                return Err(invalid_serialized_state(
                    "BernoulliNB has inconsistent fitted and unfitted state",
                ));
            }
        };

        Ok(Self {
            alpha: state.alpha,
            binarize: state.binarize,
            classes: state.classes,
            feature_log_prob,
            feature_log_prob_neg,
            priors: state.priors,
        })
    }
}