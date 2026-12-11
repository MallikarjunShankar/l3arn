//! Preprocessing transformers for numeric features and string categories.
//!
//! Numeric transformers implement [`crate::traits::Transformer`] and operate on
//! `Array2<f64>` values. [`LabelEncoder`] and [`OneHotEncoder`] are specialized
//! APIs for `Array1<String>` and `Array2<String>` respectively, with their own
//! fit, transform, inverse-transform, and fitted-state methods.
use std::collections::HashMap;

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
/// Standardizes each feature to zero mean and unit variance.
///
/// Constant training columns retain scale `1.0`. The transformer is fitted
/// through [`crate::traits::Transformer::fit`] and rejects mismatched,
/// non-finite, or empty input.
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
/// Scales each feature to the unit interval using its fitted minimum and range.
///
/// Constant training columns use range `1.0`, leaving a constant value at its
/// minimum instead of dividing by zero.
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
/// Strategy used by [`SimpleImputer`] to replace `NaN` values.
pub enum ImputeStrategy {
    #[default]
    Mean,
    Median,
    MostFrequent,
    Constant,
}

fn validate_impute_input(x: &Array2<f64>, n_features: Option<usize>) -> Result<()> {
    if x.nrows() == 0 || x.ncols() == 0 {
        return Err(MlError::EmptyInput {
            context: "input matrix has no rows or no columns".to_string(),
        });
    }
    if let Some(n) = n_features {
        if x.ncols() != n {
            return Err(MlError::ShapeMismatch {
                expected: format!("{n} features"),
                actual: format!("{} features", x.ncols()),
            });
        }
    }
    if x.iter().any(|v| v.is_infinite()) {
        return Err(MlError::NonFiniteValue {
            context: "input matrix contains infinity".to_string(),
        });
    }
    Ok(())
}

#[derive(Debug, Clone)]
/// Replaces `NaN` feature values with one fitted statistic per feature.
///
/// The default is [`ImputeStrategy::Mean`]. For `Constant`, set a finite
/// replacement with [`SimpleImputer::with_fill_value`].
pub struct SimpleImputer {
    strategy: ImputeStrategy,
    fill_value: f64,
    statistics: Option<Array1<f64>>,
}

impl Default for SimpleImputer {
    fn default() -> Self {
        Self {
            strategy: ImputeStrategy::Mean,
            fill_value: 0.0,
            statistics: None,
        }
    }
}

impl SimpleImputer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_strategy(mut self, strategy: ImputeStrategy) -> Self {
        self.strategy = strategy;
        self
    }

    pub fn with_fill_value(mut self, fill_value: f64) -> Self {
        self.fill_value = fill_value;
        self
    }

    pub fn statistics(&self) -> Option<&Array1<f64>> {
        self.statistics.as_ref()
    }
}

impl Transformer for SimpleImputer {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()> {
        validate_impute_input(x, None)?;

        if self.strategy == ImputeStrategy::Constant && !self.fill_value.is_finite() {
            return Err(MlError::InvalidParameter {
                name: "fill_value",
                reason: format!("must be finite, got {}", self.fill_value),
            });
        }

        let n_features = x.ncols();
        let mut stats = Array1::<f64>::zeros(n_features);

        for j in 0..n_features {
            let mut values: Vec<f64> = x.column(j).iter().copied().filter(|v| !v.is_nan()).collect();
            if values.is_empty() {
                return Err(MlError::EmptyInput {
                    context: format!("feature {j} contains only missing values"),
                });
            }

            let stat = match self.strategy {
                ImputeStrategy::Mean => {
                    let max_abs = values.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
                    if max_abs == 0.0 {
                        0.0
                    } else {
                        let mut m = 0.0_f64;
                        for (i, v) in values.iter().enumerate() {
                            m += (v / max_abs - m) / (i as f64 + 1.0);
                        }
                        m * max_abs
                    }
                }
                ImputeStrategy::Median => {
                    values.sort_by(|a, b| a.total_cmp(b));
                    let len = values.len();
                    if len % 2 == 1 {
                        values[len / 2]
                    } else {
                        let lo = values[len / 2 - 1];
                        let hi = values[len / 2];
                        if lo == hi {
                            lo
                        } else if (lo < 0.0) == (hi < 0.0) {
                            lo + (hi - lo) / 2.0
                        } else {
                            lo / 2.0 + hi / 2.0
                        }
                    }
                }
                ImputeStrategy::MostFrequent => {
                    values.sort_by(|a, b| a.total_cmp(b));
                    let mut best = values[0];
                    let mut best_count = 0usize;
                    let mut i = 0;
                    while i < values.len() {
                        let mut k = i;
                        while k < values.len() && values[k] == values[i] {
                            k += 1;
                        }
                        let count = k - i;
                        if count > best_count {
                            best_count = count;
                            best = values[i];
                        }
                        i = k;
                    }
                    best
                }
                ImputeStrategy::Constant => self.fill_value,
            };

            if !stat.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: format!("imputation statistic of feature {j} is not finite"),
                });
            }
            stats[j] = stat;
        }

        self.statistics = Some(stats);
        Ok(())
    }

    fn transform(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let stats = match &self.statistics {
            Some(s) => s,
            None => {
                return Err(MlError::NotFitted {
                    estimator: "SimpleImputer",
                });
            }
        };
        validate_impute_input(x, Some(stats.len()))?;

        let mut out = x.clone();
        for ((_, j), v) in out.indexed_iter_mut() {
            if v.is_nan() {
                *v = stats[j];
            }
        }
        Ok(out)
    }
}

#[derive(Debug, Clone, Default)]
/// Converts sorted string labels to contiguous `usize` indices.
///
/// This is a specialized string-label API, not a [`crate::traits::Transformer`]:
/// it accepts `Array1<String>` targets and exposes
/// [`LabelEncoder::inverse_transform`].
pub struct LabelEncoder {
    classes: Option<Vec<String>>,
}

impl LabelEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn classes(&self) -> Option<&[String]> {
        self.classes.as_deref()
    }

    pub fn fit(&mut self, y: &Array1<String>) -> Result<()> {
        if y.is_empty() {
            return Err(MlError::EmptyInput {
                context: "label array is empty".to_string(),
            });
        }

        let mut classes: Vec<String> = y.iter().cloned().collect();
        classes.sort();
        classes.dedup();

        self.classes = Some(classes);
        Ok(())
    }

    pub fn transform(&self, y: &Array1<String>) -> Result<Array1<usize>> {
        let classes = self.classes.as_ref().ok_or(MlError::NotFitted {
            estimator: "LabelEncoder",
        })?;
        if y.is_empty() {
            return Err(MlError::EmptyInput {
                context: "label array is empty".to_string(),
            });
        }

        let lookup: HashMap<&str, usize> = classes
            .iter()
            .enumerate()
            .map(|(i, c)| (c.as_str(), i))
            .collect();

        let mut out = Vec::with_capacity(y.len());
        for label in y.iter() {
            match lookup.get(label.as_str()) {
                Some(&i) => out.push(i),
                None => {
                    return Err(MlError::InvalidParameter {
                        name: "y",
                        reason: format!("unknown label `{label}`"),
                    });
                }
            }
        }

        Ok(Array1::from_vec(out))
    }

    pub fn fit_transform(&mut self, y: &Array1<String>) -> Result<Array1<usize>> {
        self.fit(y)?;
        self.transform(y)
    }

    pub fn inverse_transform(&self, y: &Array1<usize>) -> Result<Array1<String>> {
        let classes = self.classes.as_ref().ok_or(MlError::NotFitted {
            estimator: "LabelEncoder",
        })?;
        if y.is_empty() {
            return Err(MlError::EmptyInput {
                context: "label array is empty".to_string(),
            });
        }

        let mut out = Vec::with_capacity(y.len());
        for &i in y.iter() {
            match classes.get(i) {
                Some(c) => out.push(c.clone()),
                None => {
                    return Err(MlError::InvalidParameter {
                        name: "y",
                        reason: format!(
                            "label {i} is out of range for {} classes",
                            classes.len()
                        ),
                    });
                }
            }
        }

        Ok(Array1::from_vec(out))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
/// Behavior for categories observed during [`OneHotEncoder`] transform that were
/// not present during fit.
pub enum UnknownCategoryHandling {
    #[default]
    Error,
    Ignore,
}

#[derive(Debug, Clone, Default)]
/// Encodes string categories as binary numeric columns.
///
/// This is a specialized `Array2<String>` API, not a
/// [`crate::traits::Transformer`]. Categories are sorted independently for each
/// input column. The default unknown-category policy is [`UnknownCategoryHandling::Error`].
pub struct OneHotEncoder {
    handle_unknown: UnknownCategoryHandling,
    categories: Option<Vec<Vec<String>>>,
}

impl OneHotEncoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_handle_unknown(mut self, handle_unknown: UnknownCategoryHandling) -> Self {
        self.handle_unknown = handle_unknown;
        self
    }

    pub fn categories(&self) -> Option<&[Vec<String>]> {
        self.categories.as_deref()
    }

    pub fn fit(&mut self, x: &Array2<String>) -> Result<()> {
        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "input matrix has no rows or no columns".to_string(),
            });
        }

        let mut categories = Vec::with_capacity(x.ncols());
        for j in 0..x.ncols() {
            let mut cats: Vec<String> = x.column(j).iter().cloned().collect();
            cats.sort();
            cats.dedup();
            categories.push(cats);
        }

        self.categories = Some(categories);
        Ok(())
    }

    pub fn transform(&self, x: &Array2<String>) -> Result<Array2<f64>> {
        let categories = self.categories.as_ref().ok_or(MlError::NotFitted {
            estimator: "OneHotEncoder",
        })?;
        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "input matrix has no rows or no columns".to_string(),
            });
        }
        if x.ncols() != categories.len() {
            return Err(MlError::ShapeMismatch {
                expected: format!("{} input columns", categories.len()),
                actual: format!("{} input columns", x.ncols()),
            });
        }

        let mut offsets = Vec::with_capacity(categories.len());
        let mut total = 0usize;
        for cats in categories {
            offsets.push(total);
            total += cats.len();
        }

        let mut out = Array2::<f64>::zeros((x.nrows(), total));
        for ((i, j), value) in x.indexed_iter() {
            let cats = &categories[j];
            match cats.binary_search_by(|c| c.as_str().cmp(value.as_str())) {
                Ok(idx) => out[[i, offsets[j] + idx]] = 1.0,
                Err(_) => {
                    if self.handle_unknown == UnknownCategoryHandling::Error {
                        return Err(MlError::InvalidParameter {
                            name: "x",
                            reason: format!(
                                "unknown category `{value}` in column {j} on row {i}"
                            ),
                        });
                    }
                }
            }
        }

        Ok(out)
    }

    pub fn fit_transform(&mut self, x: &Array2<String>) -> Result<Array2<f64>> {
        self.fit(x)?;
        self.transform(x)
    }

    pub fn inverse_transform(&self, x: &Array2<f64>) -> Result<Array2<String>> {
        let categories = self.categories.as_ref().ok_or(MlError::NotFitted {
            estimator: "OneHotEncoder",
        })?;
        if x.nrows() == 0 || x.ncols() == 0 {
            return Err(MlError::EmptyInput {
                context: "input matrix has no rows or no columns".to_string(),
            });
        }

        let total: usize = categories.iter().map(|c| c.len()).sum();
        if x.ncols() != total {
            return Err(MlError::ShapeMismatch {
                expected: format!("{total} encoded features"),
                actual: format!("{} encoded features", x.ncols()),
            });
        }

        let n_rows = x.nrows();
        let n_cols = categories.len();
        let mut out: Vec<String> = Vec::with_capacity(n_rows * n_cols);

        for i in 0..n_rows {
            let mut offset = 0usize;
            for (j, cats) in categories.iter().enumerate() {
                let mut active: Option<usize> = None;
                for k in 0..cats.len() {
                    let v = x[[i, offset + k]];
                    if v == 1.0 {
                        if active.is_some() {
                            return Err(MlError::InvalidParameter {
                                name: "x",
                                reason: format!(
                                    "multiple active values for column {j} on row {i}"
                                ),
                            });
                        }
                        active = Some(k);
                    } else if v != 0.0 {
                        return Err(MlError::InvalidParameter {
                            name: "x",
                            reason: format!(
                                "invalid value {v} for column {j} on row {i}; expected 0 or 1"
                            ),
                        });
                    }
                }
                match active {
                    Some(k) => out.push(cats[k].clone()),
                    None => {
                        return Err(MlError::InvalidParameter {
                            name: "x",
                            reason: format!("no active value for column {j} on row {i}"),
                        });
                    }
                }
                offset += cats.len();
            }
        }

        Array2::from_shape_vec((n_rows, n_cols), out).map_err(|e| MlError::ShapeMismatch {
            expected: format!("{n_rows}x{n_cols} matrix"),
            actual: e.to_string(),
        })
    }
}

fn max_output_elements() -> u128 {
    (isize::MAX as u128) / (std::mem::size_of::<f64>() as u128)
}

fn polynomial_output_width(n_features: usize, degree: usize, include_bias: bool) -> Result<usize> {
    let limit = max_output_elements();
    let overflow = || MlError::InvalidParameter {
        name: "degree",
        reason: format!(
            "polynomial expansion of {n_features} features to degree {degree} is too large"
        ),
    };

    let n = n_features as u128;
    let mut count: u128 = 1;
    if n_features == 1 {
        count = (degree as u128) + 1;
    } else {
        for k in 1..=(degree as u128) {
            count = count
                .checked_mul(n + k)
                .ok_or_else(overflow)?
                / k;
            if count > limit {
                return Err(overflow());
            }
        }
    }
    if count > limit {
        return Err(overflow());
    }

    let width = (count - 1) + u128::from(include_bias);
    if width > limit {
        return Err(overflow());
    }
    Ok(width as usize)
}

fn polynomial_terms(n_features: usize, degree: usize) -> Vec<Vec<usize>> {
    let mut terms = Vec::new();
    for d in 1..=degree {
        let mut idx = vec![0usize; d];
        loop {
            terms.push(idx.clone());
            let mut pos = None;
            for i in (0..d).rev() {
                if idx[i] + 1 < n_features {
                    pos = Some(i);
                    break;
                }
            }
            match pos {
                Some(i) => {
                    idx[i] += 1;
                    let v = idx[i];
                    for k in (i + 1)..d {
                        idx[k] = v;
                    }
                }
                None => break,
            }
        }
    }
    terms
}

#[derive(Debug, Clone)]
/// Expands numeric feature rows with monomial terms up to a configured degree.
///
/// The default degree is `2` and no bias column is included.
pub struct PolynomialFeatures {
    degree: usize,
    include_bias: bool,
    n_features: Option<usize>,
}

impl Default for PolynomialFeatures {
    fn default() -> Self {
        Self {
            degree: 2,
            include_bias: false,
            n_features: None,
        }
    }
}

impl PolynomialFeatures {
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

    pub fn n_input_features(&self) -> Option<usize> {
        self.n_features
    }
}

impl Transformer for PolynomialFeatures {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()> {
        if self.degree == 0 {
            return Err(MlError::InvalidParameter {
                name: "degree",
                reason: "must be at least 1".to_string(),
            });
        }
        validate_fit_input(x)?;
        polynomial_output_width(x.ncols(), self.degree, self.include_bias)?;

        self.n_features = Some(x.ncols());
        Ok(())
    }

    fn transform(&self, x: &Array2<f64>) -> Result<Array2<f64>> {
        let n_features = self.n_features.ok_or(MlError::NotFitted {
            estimator: "PolynomialFeatures",
        })?;
        validate_apply_input(x, n_features)?;

        let width = polynomial_output_width(n_features, self.degree, self.include_bias)?;
        let rows = x.nrows();
        match rows.checked_mul(width) {
            Some(total) if (total as u128) <= max_output_elements() => {}
            _ => {
                return Err(MlError::InvalidParameter {
                    name: "degree",
                    reason: format!(
                        "expanded matrix of {rows} rows and {width} columns is too large"
                    ),
                });
            }
        }

        let terms = polynomial_terms(n_features, self.degree);
        let offset = usize::from(self.include_bias);
        let mut out = Array2::<f64>::zeros((rows, width));

        for i in 0..rows {
            if self.include_bias {
                out[[i, 0]] = 1.0;
            }
            for (t, term) in terms.iter().enumerate() {
                let mut product = 1.0_f64;
                for &f in term {
                    product *= x[[i, f]];
                }
                out[[i, offset + t]] = product;
            }
        }

        check_output(&out, "polynomial expansion")?;
        Ok(out)
    }
}