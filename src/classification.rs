use ndarray::{Array1, Array2};

use crate::error::{MlError, Result};
use crate::math::{log_sum_exp, softmax};
use crate::traits::{Estimator, Predictor};

#[derive(Debug, Clone)]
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DistanceMetric {
    #[default]
    Euclidean,
    Manhattan,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KnnWeights {
    #[default]
    Uniform,
    Distance,
}

#[derive(Debug, Clone)]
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

fn knn_distance(metric: DistanceMetric, a: ndarray::ArrayView1<f64>, b: ndarray::ArrayView1<f64>) -> f64 {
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