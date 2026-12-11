//! Regression, classification, and clustering evaluation metrics.
//!
//! Metric functions validate array lengths and, where applicable, finite values
//! and the cluster/label conditions required for a defined result. Classification
//! labels are `usize`; clustering labels use `usize`, with DBSCAN's
//! [`crate::clustering::NOISE`] sentinel excluded from clustering validation
//! where supported.
use std::collections::{BTreeMap, BTreeSet};

use ndarray::{Array1, Array2};

use crate::clustering::NOISE;
use crate::error::{MlError, Result};

fn validate_inputs(actual: &Array1<f64>, predicted: &Array1<f64>) -> Result<()> {
    if actual.is_empty() || predicted.is_empty() {
        return Err(MlError::EmptyInput {
            context: "actual and predicted values must not be empty".to_string(),
        });
    }

    if actual.len() != predicted.len() {
        return Err(MlError::ShapeMismatch {
            expected: format!("{} predicted values", actual.len()),
            actual: format!("{} predicted values", predicted.len()),
        });
    }

    if actual.iter().any(|v| !v.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: "actual values".to_string(),
        });
    }

    if predicted.iter().any(|v| !v.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: "predicted values".to_string(),
        });
    }

    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct ScaledMagnitude {
    scale: f64,
    factor: f64,
}

impl ScaledMagnitude {
    fn zero() -> Self {
        Self {
            scale: 0.0,
            factor: 1.0,
        }
    }

    fn difference(a: f64, b: f64) -> Self {
        let diff = a - b;

        if diff.is_finite() {
            return Self {
                scale: diff.abs(),
                factor: 1.0,
            };
        }

        let scale = a.abs().max(b.abs());

        Self {
            scale,
            factor: a.abs() / scale + b.abs() / scale,
        }
    }

    fn is_greater_than(self, other: Self) -> bool {
        if self.scale == 0.0 {
            return false;
        }

        if other.scale == 0.0 {
            return true;
        }

        if self.scale >= other.scale {
            (other.scale / self.scale) * (other.factor / self.factor) < 1.0
        } else {
            (self.scale / other.scale) * (self.factor / other.factor) > 1.0
        }
    }

    fn ratio(self, other: Self) -> f64 {
        if self.scale == 0.0 {
            return 0.0;
        }

        (self.scale / other.scale) * (self.factor / other.factor)
    }
}

#[derive(Debug, Clone)]
struct ErrorSummary {
    max: ScaledMagnitude,
    sum_abs: f64,
    sum_sq: f64,
}

impl ErrorSummary {
    fn new() -> Self {
        Self {
            max: ScaledMagnitude::zero(),
            sum_abs: 0.0,
            sum_sq: 0.0,
        }
    }

    fn add(&mut self, actual: f64, predicted: f64) -> Result<()> {
        let magnitude = ScaledMagnitude::difference(actual, predicted);

        if magnitude.scale == 0.0 {
            return Ok(());
        }

        if self.max.scale == 0.0 {
            self.max = magnitude;
            self.sum_abs = 1.0;
            self.sum_sq = 1.0;
            return Ok(());
        }

        if magnitude.is_greater_than(self.max) {
            let ratio = self.max.ratio(magnitude);

            self.sum_abs = self.sum_abs * ratio + 1.0;
            self.sum_sq = self.sum_sq * ratio * ratio + 1.0;
            self.max = magnitude;
        } else {
            let ratio = magnitude.ratio(self.max);

            self.sum_abs += ratio;
            self.sum_sq += ratio * ratio;
        }

        if !self.sum_abs.is_finite() || !self.sum_sq.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "error accumulation overflowed".to_string(),
            });
        }

        Ok(())
    }

    fn from_arrays(actual: &Array1<f64>, predicted: &Array1<f64>) -> Result<Self> {
        let mut summary = Self::new();

        for (&a, &p) in actual.iter().zip(predicted.iter()) {
            summary.add(a, p)?;
        }

        Ok(summary)
    }

    fn mean_absolute_error(&self, n: usize) -> Result<f64> {
        let fraction = self.sum_abs / n as f64;

        checked_scaled_product(
            self.max.scale,
            self.max.factor * fraction,
            "mean absolute error",
        )
    }

    fn root_mean_squared_error(&self, n: usize) -> Result<f64> {
        let fraction = (self.sum_sq / n as f64).sqrt();

        checked_scaled_product(
            self.max.scale,
            self.max.factor * fraction,
            "root mean squared error",
        )
    }
}

fn checked_scaled_product(scale: f64, factor: f64, context: &str) -> Result<f64> {
    if !factor.is_finite() || !scale.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: format!("{context} overflowed"),
        });
    }

    if factor == 0.0 || scale == 0.0 {
        return Ok(0.0);
    }

    if factor > 1.0 && scale > f64::MAX / factor {
        return Err(MlError::NonFiniteValue {
            context: format!("{context} overflowed"),
        });
    }

    let result = scale * factor;

    if !result.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: format!("{context} overflowed"),
        });
    }

    Ok(result)
}

fn stable_mean(values: &Array1<f64>) -> Result<f64> {
    let scale = values
        .iter()
        .fold(0.0_f64, |max, value| max.max(value.abs()));

    if scale == 0.0 {
        return Ok(0.0);
    }

    let mut mean = 0.0_f64;

    for (i, &value) in values.iter().enumerate() {
        let count = i as f64 + 1.0;
        mean += (value / scale - mean) / count;
    }

    let result = mean * scale;

    if !result.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "mean calculation overflowed".to_string(),
        });
    }

    Ok(result)
}

/// Returns mean absolute error for two equally sized, finite `f64` arrays.
///
/// Empty or mismatched arrays are errors.
pub fn mean_absolute_error(
    actual: &Array1<f64>,
    predicted: &Array1<f64>,
) -> Result<f64> {
    validate_inputs(actual, predicted)?;

    let summary = ErrorSummary::from_arrays(actual, predicted)?;

    summary.mean_absolute_error(actual.len())
}

/// Returns mean squared error for two equally sized, finite `f64` arrays.
pub fn mean_squared_error(
    actual: &Array1<f64>,
    predicted: &Array1<f64>,
) -> Result<f64> {
    validate_inputs(actual, predicted)?;

    let summary = ErrorSummary::from_arrays(actual, predicted)?;

    let rmse = summary.root_mean_squared_error(actual.len())?;
    let result = rmse * rmse;

    if !result.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "mean squared error overflowed".to_string(),
        });
    }

    Ok(result)
}

/// Returns the square root of mean squared error for finite, equal-length arrays.
pub fn root_mean_squared_error(
    actual: &Array1<f64>,
    predicted: &Array1<f64>,
) -> Result<f64> {
    validate_inputs(actual, predicted)?;

    let summary = ErrorSummary::from_arrays(actual, predicted)?;

    summary.root_mean_squared_error(actual.len())
}

fn checked_scaled_ratio(
    numerator: ScaledMagnitude,
    denominator: ScaledMagnitude,
    multiplier: f64,
) -> Result<f64> {
    if numerator.scale == 0.0 {
        return Ok(0.0);
    }

    let factor = (numerator.factor / denominator.factor) * multiplier;
    let scale_ratio = numerator.scale / denominator.scale;

    let result = if scale_ratio.is_finite() {
        scale_ratio * factor
    } else {
        let log_ratio =
            numerator.scale.ln() - denominator.scale.ln() + factor.ln();

        log_ratio.exp()
    };

    if !result.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "R2 score calculation overflowed".to_string(),
        });
    }

    Ok(result)
}

/// Returns the coefficient of determination.
///
/// R2 is undefined for constant actual values (zero variance), in which case
/// this function returns a singular-matrix error.
pub fn r2_score(
    actual: &Array1<f64>,
    predicted: &Array1<f64>,
) -> Result<f64> {
    validate_inputs(actual, predicted)?;

    let first = actual[0];

    if actual.iter().all(|&value| value == first) {
        return Err(MlError::Singular {
            context: "R2 score is undefined when actual values have zero variance"
                .to_string(),
        });
    }

    let mean = stable_mean(actual)?;

    let residuals = ErrorSummary::from_arrays(actual, predicted)?;

    let mut total = ErrorSummary::new();

    for &value in actual.iter() {
        total.add(value, mean)?;
    }

    if total.sum_sq == 0.0 || total.max.scale == 0.0 {
        return Err(MlError::Singular {
            context: "R2 score is undefined when actual values have zero variance"
                .to_string(),
        });
    }

    if residuals.max.scale == 0.0 {
        return Ok(1.0);
    }

    let sum_ratio = (residuals.sum_sq / total.sum_sq).sqrt();

    let root_ratio = checked_scaled_ratio(
        residuals.max,
        total.max,
        sum_ratio,
    )?;

    let ratio = root_ratio * root_ratio;

    if !ratio.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "R2 residual ratio overflowed".to_string(),
        });
    }

    let score = 1.0 - ratio;

    if !score.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "R2 score calculation overflowed".to_string(),
        });
    }

    Ok(score)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Class-averaging mode for precision, recall, and F1.
pub enum Average {
    Binary { positive_label: usize },
    Micro,
    Macro,
    Weighted,
}

#[derive(Debug, Clone, Copy, Default)]
struct ClassCounts {
    true_positive: usize,
    false_positive: usize,
    false_negative: usize,
    support: usize,
}

#[derive(Debug, Clone, Copy)]
enum MetricKind {
    Precision,
    Recall,
    F1,
}

fn checked_count_add(a: usize, b: usize, context: &str) -> Result<usize> {
    a.checked_add(b).ok_or_else(|| MlError::NonFiniteValue {
        context: format!("{context} overflowed"),
    })
}

fn checked_increment(value: &mut usize, context: &str) -> Result<()> {
    *value = checked_count_add(*value, 1, context)?;
    Ok(())
}

fn validate_classification_inputs(
    actual: &Array1<usize>,
    predicted: &Array1<usize>,
) -> Result<()> {
    if actual.is_empty() || predicted.is_empty() {
        return Err(MlError::EmptyInput {
            context: "actual and predicted labels must not be empty".to_string(),
        });
    }

    if actual.len() != predicted.len() {
        return Err(MlError::ShapeMismatch {
            expected: format!("{} predicted labels", actual.len()),
            actual: format!("{} predicted labels", predicted.len()),
        });
    }

    Ok(())
}

fn build_confusion_matrix(
    actual: &Array1<usize>,
    predicted: &Array1<usize>,
) -> Result<(Array2<usize>, Vec<usize>)> {
    validate_classification_inputs(actual, predicted)?;

    let unique_classes: BTreeSet<usize> = actual
        .iter()
        .chain(predicted.iter())
        .copied()
        .collect();

    let classes: Vec<usize> = unique_classes.into_iter().collect();
    let n_classes = classes.len();

    let cells = n_classes.checked_mul(n_classes).ok_or_else(|| {
        MlError::InvalidParameter {
            name: "classes",
            reason: "confusion matrix dimensions exceed the supported size".to_string(),
        }
    })?;

    if cells > (isize::MAX as usize / std::mem::size_of::<usize>()) {
        return Err(MlError::InvalidParameter {
            name: "classes",
            reason: "confusion matrix dimensions exceed the supported size".to_string(),
        });
    }

    let mut matrix = Array2::<usize>::zeros((n_classes, n_classes));

    for (&actual_label, &predicted_label) in actual.iter().zip(predicted.iter()) {
        let actual_index = classes.binary_search(&actual_label).map_err(|_| {
            MlError::InvalidParameter {
                name: "actual",
                reason: "class ordering could not be resolved".to_string(),
            }
        })?;

        let predicted_index = classes.binary_search(&predicted_label).map_err(|_| {
            MlError::InvalidParameter {
                name: "predicted",
                reason: "class ordering could not be resolved".to_string(),
            }
        })?;

        checked_increment(
            &mut matrix[[actual_index, predicted_index]],
            "confusion matrix count",
        )?;
    }

    Ok((matrix, classes))
}

/// Builds a confusion matrix and returns its sorted class labels.
///
/// Rows represent actual labels and columns represent predicted labels.
pub fn confusion_matrix(
    actual: &Array1<usize>,
    predicted: &Array1<usize>,
) -> Result<(Array2<usize>, Vec<usize>)> {
    build_confusion_matrix(actual, predicted)
}

fn checked_sum<I>(values: I, context: &str) -> Result<usize>
where
    I: IntoIterator<Item = usize>,
{
    values
        .into_iter()
        .try_fold(0usize, |sum, value| checked_count_add(sum, value, context))
}

fn classification_summary(
    actual: &Array1<usize>,
    predicted: &Array1<usize>,
) -> Result<(Vec<usize>, Vec<ClassCounts>)> {
    let (matrix, classes) = build_confusion_matrix(actual, predicted)?;

    let mut counts = Vec::with_capacity(classes.len());

    for i in 0..classes.len() {
        let true_positive = matrix[[i, i]];

        let support = checked_sum(
            matrix.row(i).iter().copied(),
            "actual class support",
        )?;

        let predicted_count = checked_sum(
            matrix.column(i).iter().copied(),
            "predicted class count",
        )?;

        let false_positive = predicted_count
            .checked_sub(true_positive)
            .ok_or_else(|| MlError::NonFiniteValue {
                context: "false positive count calculation failed".to_string(),
            })?;

        let false_negative = support
            .checked_sub(true_positive)
            .ok_or_else(|| MlError::NonFiniteValue {
                context: "false negative count calculation failed".to_string(),
            })?;

        counts.push(ClassCounts {
            true_positive,
            false_positive,
            false_negative,
            support,
        });
    }

    Ok((classes, counts))
}

fn binary_class_index(
    average: Average,
    classes: &[usize],
) -> Result<Option<usize>> {
    let positive_label = match average {
        Average::Binary { positive_label } => positive_label,
        _ => return Ok(None),
    };

    if classes.len() != 2 {
        return Err(MlError::InvalidParameter {
            name: "average",
            reason: format!(
                "binary averaging requires exactly two classes, found {}",
                classes.len()
            ),
        });
    }

    let index = classes.binary_search(&positive_label).map_err(|_| {
        MlError::InvalidParameter {
            name: "positive_label",
            reason: format!(
                "positive label {} is not present in the actual and predicted labels",
                positive_label
            ),
        }
    })?;

    Ok(Some(index))
}

fn count_ratio(numerator: usize, denominator: usize) -> f64 {
    if denominator == 0 {
        0.0
    } else {
        numerator as f64 / denominator as f64
    }
}

fn class_metric(counts: ClassCounts, kind: MetricKind) -> f64 {
    let precision = count_ratio(
        counts.true_positive,
        counts.true_positive + counts.false_positive,
    );

    let recall = count_ratio(
        counts.true_positive,
        counts.true_positive + counts.false_negative,
    );

    match kind {
        MetricKind::Precision => precision,
        MetricKind::Recall => recall,
        MetricKind::F1 => {
            if precision + recall == 0.0 {
                0.0
            } else {
                2.0 * precision * recall / (precision + recall)
            }
        }
    }
}

fn aggregate_counts(counts: &[ClassCounts]) -> Result<ClassCounts> {
    let mut total = ClassCounts::default();

    for class in counts {
        total.true_positive = checked_count_add(
            total.true_positive,
            class.true_positive,
            "true positive count",
        )?;

        total.false_positive = checked_count_add(
            total.false_positive,
            class.false_positive,
            "false positive count",
        )?;

        total.false_negative = checked_count_add(
            total.false_negative,
            class.false_negative,
            "false negative count",
        )?;

        total.support = checked_count_add(
            total.support,
            class.support,
            "total class support",
        )?;
    }

    Ok(total)
}

fn calculate_metric(
    actual: &Array1<usize>,
    predicted: &Array1<usize>,
    average: Average,
    kind: MetricKind,
) -> Result<f64> {
    let (classes, counts) = classification_summary(actual, predicted)?;

    if let Some(index) = binary_class_index(average, &classes)? {
        return Ok(class_metric(counts[index], kind));
    }

    match average {
        Average::Binary { .. } => unreachable!(),

        Average::Micro => {
            let total = aggregate_counts(&counts)?;
            Ok(class_metric(total, kind))
        }

        Average::Macro => {
            let sum: f64 = counts
                .iter()
                .map(|class| class_metric(*class, kind))
                .sum();

            Ok(sum / counts.len() as f64)
        }

        Average::Weighted => {
            let total_support = actual.len() as f64;

            let weighted_sum: f64 = counts
                .iter()
                .map(|class| {
                    let weight = class.support as f64 / total_support;
                    class_metric(*class, kind) * weight
                })
                .sum();

            if !weighted_sum.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: "weighted classification metric overflowed".to_string(),
                });
            }

            Ok(weighted_sum)
        }
    }
}

/// Returns the fraction of matching actual and predicted labels.
pub fn accuracy(
    actual: &Array1<usize>,
    predicted: &Array1<usize>,
) -> Result<f64> {
    let (_, counts) = classification_summary(actual, predicted)?;

    let correct = checked_sum(
        counts.iter().map(|class| class.true_positive),
        "correct prediction count",
    )?;

    Ok(correct as f64 / actual.len() as f64)
}

/// Calculates precision using the requested averaging mode.
pub fn precision(
    actual: &Array1<usize>,
    predicted: &Array1<usize>,
    average: Average,
) -> Result<f64> {
    calculate_metric(actual, predicted, average, MetricKind::Precision)
}

/// Calculates recall using the requested averaging mode.
pub fn recall(
    actual: &Array1<usize>,
    predicted: &Array1<usize>,
    average: Average,
) -> Result<f64> {
    calculate_metric(actual, predicted, average, MetricKind::Recall)
}

/// Calculates F1 using the requested averaging mode.
pub fn f1_score(
    actual: &Array1<usize>,
    predicted: &Array1<usize>,
    average: Average,
) -> Result<f64> {
    calculate_metric(actual, predicted, average, MetricKind::F1)
}

/// Returns macro-averaged recall, also called balanced accuracy.
///
/// Empty or mismatched label arrays are errors.
pub fn balanced_accuracy(
    actual: &Array1<usize>,
    predicted: &Array1<usize>,
) -> Result<f64> {
    let (_, counts) = classification_summary(actual, predicted)?;

    let mut recall_sum = 0.0_f64;
    let mut class_count = 0usize;

    for class in &counts {
        if class.support == 0 {
            continue;
        }

        recall_sum += count_ratio(
            class.true_positive,
            class.support,
        );

        checked_increment(&mut class_count, "balanced accuracy class count")?;
    }

    if class_count == 0 {
        return Err(MlError::EmptyInput {
            context: "balanced accuracy requires at least one actual class".to_string(),
        });
    }

    let result = recall_sum / class_count as f64;

    if !result.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "balanced accuracy calculation overflowed".to_string(),
        });
    }

    Ok(result)
}

struct InternalClusterData {
    groups: Vec<Vec<usize>>,
    sample_count: usize,
}

fn validate_internal_clustering_inputs(
    x: &Array2<f64>,
    labels: &Array1<usize>,
) -> Result<InternalClusterData> {
    if x.nrows() == 0 || x.ncols() == 0 || labels.is_empty() {
        return Err(MlError::EmptyInput {
            context: "clustering features and labels must not be empty".to_string(),
        });
    }

    if x.nrows() != labels.len() {
        return Err(MlError::ShapeMismatch {
            expected: format!("{} cluster labels", x.nrows()),
            actual: format!("{} cluster labels", labels.len()),
        });
    }

    if x.iter().any(|value| !value.is_finite()) {
        return Err(MlError::NonFiniteValue {
            context: "clustering features".to_string(),
        });
    }

    let mut grouped: BTreeMap<usize, Vec<usize>> = BTreeMap::new();

    for (index, &label) in labels.iter().enumerate() {
        if label != NOISE {
            grouped.entry(label).or_default().push(index);
        }
    }

    if grouped.len() < 2 {
        return Err(MlError::InvalidParameter {
            name: "labels",
            reason: "at least two non-noise clusters are required".to_string(),
        });
    }

    let sample_count = grouped.values().try_fold(0usize, |total, group| {
        checked_count_add(total, group.len(), "non-noise sample count")
    })?;

    if sample_count < 2 {
        return Err(MlError::InvalidParameter {
            name: "labels",
            reason: "at least two non-noise samples are required".to_string(),
        });
    }

    Ok(InternalClusterData {
        groups: grouped.into_values().collect(),
        sample_count,
    })
}

fn clustering_stable_mean<I>(values: I, context: &str) -> Result<f64>
where
    I: Iterator<Item = f64> + Clone,
{
    let scale = values
        .clone()
        .fold(0.0_f64, |max, value| max.max(value.abs()));

    if scale == 0.0 {
        return Ok(0.0);
    }

    let mut mean = 0.0_f64;
    let mut count = 0usize;

    for value in values {
        count = checked_count_add(count, 1, context)?;
        mean += (value / scale - mean) / count as f64;

        if !mean.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: format!("{context} overflowed"),
            });
        }
    }

    let result = mean * scale;

    if !result.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: format!("{context} overflowed"),
        });
    }

    Ok(result)
}

fn cluster_euclidean_distance<I, J>(a: I, b: J) -> Result<f64>
where
    I: Iterator<Item = f64>,
    J: Iterator<Item = f64>,
{
    let mut distance = 0.0_f64;

    for (left, right) in a.zip(b) {
        let magnitude = ScaledMagnitude::difference(left, right);

        let difference = checked_scaled_product(
            magnitude.scale,
            magnitude.factor,
            "Euclidean distance component",
        )?;

        distance = distance.hypot(difference);

        if !distance.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "Euclidean distance overflowed".to_string(),
            });
        }
    }

    Ok(distance)
}

fn cluster_centroids(
    x: &Array2<f64>,
    groups: &[Vec<usize>],
) -> Result<Vec<Vec<f64>>> {
    let mut centroids = Vec::with_capacity(groups.len());

    for (cluster_index, group) in groups.iter().enumerate() {
        if group.is_empty() {
            return Err(MlError::InvalidParameter {
                name: "labels",
                reason: format!("cluster {cluster_index} contains no samples"),
            });
        }

        let mut centroid = Vec::with_capacity(x.ncols());

        for feature in 0..x.ncols() {
            let mean = clustering_stable_mean(
                group.iter().map(|&row| x[[row, feature]]),
                "cluster centroid",
            )?;

            centroid.push(mean);
        }

        centroids.push(centroid);
    }

    Ok(centroids)
}

fn scaled_nonnegative_sum(a: f64, b: f64) -> ScaledMagnitude {
    if a == 0.0 && b == 0.0 {
        return ScaledMagnitude::zero();
    }

    let scale = a.max(b);

    ScaledMagnitude {
        scale,
        factor: a / scale + b / scale,
    }
}

/// Calculates the mean silhouette coefficient for finite feature and label arrays.
///
/// This requires at least two clusters and fewer clusters than non-noise samples.
pub fn silhouette_score(
    x: &Array2<f64>,
    labels: &Array1<usize>,
) -> Result<f64> {
    let data = validate_internal_clustering_inputs(x, labels)?;

    let groups = &data.groups;
    let n_clusters = groups.len();
    let n_samples = data.sample_count;

    if n_clusters >= n_samples {
        return Err(MlError::InvalidParameter {
            name: "labels",
            reason: "silhouette score requires fewer clusters than non-noise samples"
                .to_string(),
        });
    }

    let mut silhouette_mean = 0.0_f64;
    let mut processed = 0usize;

    for (own_cluster, group) in groups.iter().enumerate() {
        for &sample_index in group {
            processed = checked_count_add(
                processed,
                1,
                "silhouette sample count",
            )?;

            if group.len() == 1 {
                silhouette_mean += (0.0 - silhouette_mean) / processed as f64;
                continue;
            }

            let sample = x.row(sample_index);
            let mut distance_means = vec![0.0_f64; n_clusters];
            let mut distance_counts = vec![0usize; n_clusters];

            for (other_cluster, other_group) in groups.iter().enumerate() {
                for &other_index in other_group {
                    if other_index == sample_index {
                        continue;
                    }

                    let other = x.row(other_index);

                    let distance = cluster_euclidean_distance(
                        sample.iter().copied(),
                        other.iter().copied(),
                    )?;

                    let count = checked_count_add(
                        distance_counts[other_cluster],
                        1,
                        "silhouette distance count",
                    )?;

                    distance_counts[other_cluster] = count;

                    distance_means[other_cluster] +=
                        (distance - distance_means[other_cluster]) / count as f64;

                    if !distance_means[other_cluster].is_finite() {
                        return Err(MlError::NonFiniteValue {
                            context: "silhouette distance mean overflowed".to_string(),
                        });
                    }
                }
            }

            if distance_counts[own_cluster] == 0 {
                return Err(MlError::InvalidParameter {
                    name: "labels",
                    reason: "a non-singleton cluster has no intra-cluster neighbors"
                        .to_string(),
                });
            }

            let a = distance_means[own_cluster];
            let mut b = f64::INFINITY;

            for (cluster_index, &mean_distance) in distance_means.iter().enumerate() {
                if cluster_index != own_cluster
                    && distance_counts[cluster_index] > 0
                    && mean_distance < b
                {
                    b = mean_distance;
                }
            }

            if !b.is_finite() {
                return Err(MlError::InvalidParameter {
                    name: "labels",
                    reason: "silhouette score requires another non-empty cluster"
                        .to_string(),
                });
            }

            let denominator = a.max(b);

            let score = if denominator == 0.0 {
                0.0
            } else {
                (b - a) / denominator
            };

            if !score.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: "silhouette score calculation overflowed".to_string(),
                });
            }

            silhouette_mean += (score - silhouette_mean) / processed as f64;

            if !silhouette_mean.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: "silhouette score accumulation overflowed".to_string(),
                });
            }
        }
    }

    Ok(silhouette_mean)
}

/// Calculates the Davies-Bouldin cluster validity index.
///
/// Each label must identify a non-empty cluster with a distinct centroid.
pub fn davies_bouldin_score(
    x: &Array2<f64>,
    labels: &Array1<usize>,
) -> Result<f64> {
    let data = validate_internal_clustering_inputs(x, labels)?;

    let groups = &data.groups;
    let centroids = cluster_centroids(x, groups)?;

    let n_clusters = groups.len();

    let mut scatters = Vec::with_capacity(n_clusters);

    for (cluster_index, group) in groups.iter().enumerate() {
        let centroid = &centroids[cluster_index];
        let mut mean_distance = 0.0_f64;

        for (position, &sample_index) in group.iter().enumerate() {
            let sample = x.row(sample_index);

            let distance = cluster_euclidean_distance(
                sample.iter().copied(),
                centroid.iter().copied(),
            )?;

            mean_distance +=
                (distance - mean_distance) / (position as f64 + 1.0);

            if !mean_distance.is_finite() {
                return Err(MlError::NonFiniteValue {
                    context: "Davies-Bouldin cluster scatter overflowed".to_string(),
                });
            }
        }

        scatters.push(mean_distance);
    }

    let mut index_mean = 0.0_f64;

    for cluster in 0..n_clusters {
        let mut maximum_ratio = 0.0_f64;

        for other in 0..n_clusters {
            if cluster == other {
                continue;
            }

            let separation = cluster_euclidean_distance(
                centroids[cluster].iter().copied(),
                centroids[other].iter().copied(),
            )?;

            if separation == 0.0 {
                return Err(MlError::Singular {
                    context: "Davies-Bouldin index is undefined when two cluster centroids coincide"
                        .to_string(),
                });
            }

            let numerator = scaled_nonnegative_sum(
                scatters[cluster],
                scatters[other],
            );

            let scaled_ratio = numerator.scale / separation;

            let ratio = checked_scaled_product(
                scaled_ratio,
                numerator.factor,
                "Davies-Bouldin cluster ratio",
            )?;

            maximum_ratio = maximum_ratio.max(ratio);
        }

        index_mean +=
            (maximum_ratio - index_mean) / (cluster as f64 + 1.0);

        if !index_mean.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "Davies-Bouldin index accumulation overflowed".to_string(),
            });
        }
    }

    Ok(index_mean)
}

#[derive(Debug, Clone, Copy)]
struct ScaledSumSquares {
    scale: f64,
    sum_sq: f64,
}

impl ScaledSumSquares {
    fn new() -> Self {
        Self {
            scale: 0.0,
            sum_sq: 0.0,
        }
    }

    fn add(&mut self, magnitude: ScaledMagnitude, weight: f64) -> Result<()> {
        if !weight.is_finite() || weight < 0.0 {
            return Err(MlError::NonFiniteValue {
                context: "sum of squares received an invalid weight".to_string(),
            });
        }

        if magnitude.scale == 0.0 || weight == 0.0 {
            return Ok(());
        }

        if !magnitude.factor.is_finite() || magnitude.factor < 0.0 {
            return Err(MlError::NonFiniteValue {
                context: "sum of squares received an invalid magnitude".to_string(),
            });
        }

        let factor_sq = magnitude.factor * magnitude.factor;

        if !factor_sq.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "sum of squares magnitude overflowed".to_string(),
            });
        }

        if self.scale == 0.0 {
            self.scale = magnitude.scale;
            self.sum_sq = factor_sq * weight;
        } else if magnitude.scale > self.scale {
            let ratio = self.scale / magnitude.scale;

            self.sum_sq =
                self.sum_sq * ratio * ratio + factor_sq * weight;

            self.scale = magnitude.scale;
        } else {
            let ratio = magnitude.scale / self.scale;

            self.sum_sq += ratio * ratio * factor_sq * weight;
        }

        if !self.sum_sq.is_finite() {
            return Err(MlError::NonFiniteValue {
                context: "sum of squares accumulation overflowed".to_string(),
            });
        }

        Ok(())
    }
}

fn scaled_sum_squares_ratio(
    numerator: ScaledSumSquares,
    denominator: ScaledSumSquares,
    numerator_factor: f64,
    denominator_factor: f64,
) -> Result<f64> {
    if numerator.scale == 0.0 || numerator.sum_sq == 0.0 {
        return Ok(0.0);
    }

    if denominator.scale == 0.0 || denominator.sum_sq == 0.0 {
        return Err(MlError::Singular {
            context: "ratio is undefined because the denominator sum of squares is zero"
                .to_string(),
        });
    }

    let log_ratio = 2.0 * (numerator.scale.ln() - denominator.scale.ln())
        + numerator.sum_sq.ln()
        - denominator.sum_sq.ln()
        + numerator_factor.ln()
        - denominator_factor.ln();

    let result = log_ratio.exp();

    if !result.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "scaled sum of squares ratio overflowed".to_string(),
        });
    }

    Ok(result)
}

/// Calculates the Calinski-Harabasz cluster validity index.
///
/// It requires more samples than clusters and non-zero within-cluster dispersion.
pub fn calinski_harabasz_score(
    x: &Array2<f64>,
    labels: &Array1<usize>,
) -> Result<f64> {
    let data = validate_internal_clustering_inputs(x, labels)?;

    let groups = &data.groups;
    let n_clusters = groups.len();
    let n_samples = data.sample_count;

    if n_samples <= n_clusters {
        return Err(MlError::InvalidParameter {
            name: "labels",
            reason: "Calinski-Harabasz score requires more samples than clusters"
                .to_string(),
        });
    }

    let centroids = cluster_centroids(x, groups)?;

    let mut global_centroid = Vec::with_capacity(x.ncols());

    for feature in 0..x.ncols() {
        let mean = clustering_stable_mean(
            groups
                .iter()
                .flat_map(|group| group.iter().copied())
                .map(|row| x[[row, feature]]),
            "global centroid",
        )?;

        global_centroid.push(mean);
    }

    let mut within = ScaledSumSquares::new();

    for (cluster_index, group) in groups.iter().enumerate() {
        let centroid = &centroids[cluster_index];

        for &sample_index in group {
            for feature in 0..x.ncols() {
                let difference = ScaledMagnitude::difference(
                    x[[sample_index, feature]],
                    centroid[feature],
                );

                within.add(difference, 1.0)?;
            }
        }
    }

    let mut between = ScaledSumSquares::new();

    for (cluster_index, group) in groups.iter().enumerate() {
        let centroid = &centroids[cluster_index];
        let weight = group.len() as f64;

        for feature in 0..x.ncols() {
            let difference = ScaledMagnitude::difference(
                centroid[feature],
                global_centroid[feature],
            );

            between.add(difference, weight)?;
        }
    }

    if within.scale == 0.0 || within.sum_sq == 0.0 {
        return Err(MlError::Singular {
            context: "Calinski-Harabasz score is undefined when within-cluster dispersion is zero"
                .to_string(),
        });
    }

    if between.scale == 0.0 || between.sum_sq == 0.0 {
        return Ok(0.0);
    }

    scaled_sum_squares_ratio(
        between,
        within,
        (n_samples - n_clusters) as f64,
        (n_clusters - 1) as f64,
    )
}

fn choose_two_count(count: usize) -> Result<u128> {
    if count < 2 {
        return Ok(0);
    }

    let count = count as u128;

    let (left, right) = if count % 2 == 0 {
        (count / 2, count - 1)
    } else {
        (count, (count - 1) / 2)
    };

    left.checked_mul(right).ok_or_else(|| MlError::NonFiniteValue {
        context: "pair count overflowed".to_string(),
    })
}

fn checked_pair_count_add(total: &mut u128, value: u128) -> Result<()> {
    *total = total.checked_add(value).ok_or_else(|| {
        MlError::NonFiniteValue {
            context: "total pair count overflowed".to_string(),
        }
    })?;

    Ok(())
}

fn increment_map_count<K: Ord>(
    map: &mut BTreeMap<K, usize>,
    key: K,
    context: &str,
) -> Result<()> {
    let count = map.entry(key).or_insert(0);
    checked_increment(count, context)
}

/// Calculates the adjusted Rand index for two equal-length `usize` partitions.
///
/// It requires at least two samples.
pub fn adjusted_rand_score(
    actual: &Array1<usize>,
    predicted: &Array1<usize>,
) -> Result<f64> {
    validate_classification_inputs(actual, predicted)?;

    if actual.len() < 2 {
        return Err(MlError::InvalidParameter {
            name: "labels",
            reason: "adjusted Rand index requires at least two samples".to_string(),
        });
    }

    let mut actual_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut predicted_counts: BTreeMap<usize, usize> = BTreeMap::new();
    let mut contingency: BTreeMap<(usize, usize), usize> = BTreeMap::new();

    for (&actual_label, &predicted_label) in actual.iter().zip(predicted.iter()) {
        increment_map_count(
            &mut actual_counts,
            actual_label,
            "actual cluster count",
        )?;

        increment_map_count(
            &mut predicted_counts,
            predicted_label,
            "predicted cluster count",
        )?;

        increment_map_count(
            &mut contingency,
            (actual_label, predicted_label),
            "contingency matrix count",
        )?;
    }

    let mut actual_pairs = 0u128;

    for &count in actual_counts.values() {
        checked_pair_count_add(
            &mut actual_pairs,
            choose_two_count(count)?,
        )?;
    }

    let mut predicted_pairs = 0u128;

    for &count in predicted_counts.values() {
        checked_pair_count_add(
            &mut predicted_pairs,
            choose_two_count(count)?,
        )?;
    }

    let mut joint_pairs = 0u128;

    for &count in contingency.values() {
        checked_pair_count_add(
            &mut joint_pairs,
            choose_two_count(count)?,
        )?;
    }

    let total_pairs = choose_two_count(actual.len())?;

    if total_pairs == 0 {
        return Err(MlError::InvalidParameter {
            name: "labels",
            reason: "adjusted Rand index requires at least one sample pair".to_string(),
        });
    }

    let total_pairs_f = total_pairs as f64;

    let actual_fraction = actual_pairs as f64 / total_pairs_f;
    let predicted_fraction = predicted_pairs as f64 / total_pairs_f;
    let joint_fraction = joint_pairs as f64 / total_pairs_f;

    let expected_index = actual_fraction * predicted_fraction;
    let maximum_index = 0.5 * (actual_fraction + predicted_fraction);

    let denominator = maximum_index - expected_index;

    if !denominator.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "adjusted Rand index denominator overflowed".to_string(),
        });
    }

    if denominator == 0.0 {
        return Ok(1.0);
    }

    if denominator < 0.0 {
        return Err(MlError::NonFiniteValue {
            context: "adjusted Rand index denominator became negative".to_string(),
        });
    }

    let score = (joint_fraction - expected_index) / denominator;

    if !score.is_finite() {
        return Err(MlError::NonFiniteValue {
            context: "adjusted Rand index calculation overflowed".to_string(),
        });
    }

    Ok(score)
}