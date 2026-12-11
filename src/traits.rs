//! Core traits implemented by L3arn estimators and transformers.
use ndarray::{Array1, Array2};

use crate::error::Result;

/// A stateful estimator that learns parameters from feature and target arrays.
///
/// Call [`Estimator::fit`] before prediction or before reading learned
/// parameters. A successful refit replaces the previous learned state.
pub trait Estimator {
    type Target;

    fn fit(&mut self, x: &Array2<f64>, y: &Array1<Self::Target>) -> Result<()>;
}

/// An estimator or clusterer that maps numeric feature rows to output values.
///
/// Prediction requires a successful fit and the input feature count must match
/// the fitted feature count.
pub trait Predictor {
    type Output;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<Self::Output>>;
}

/// A stateful transformer that learns and applies feature transformations.
///
/// Fit on training data, then call [`Transformer::transform`] for training,
/// validation, or test data. Transforming before fitting is an error.
pub trait Transformer {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()>;

    fn transform(&self, x: &Array2<f64>) -> Result<Array2<f64>>;

    fn fit_transform(&mut self, x: &Array2<f64>) -> Result<Array2<f64>> {
        self.fit(x)?;
        self.transform(x)
    }
}

/// A fitted clusterer that assigns a cluster label to each training row.
///
/// `Clusterer` is distinct from [`Predictor`]. Implementors of `Clusterer`
/// expose training-time labels and do not necessarily support assigning labels
/// to unseen samples. In particular, [`crate::clustering::DBSCAN`] and
/// [`crate::clustering::AgglomerativeClustering`] are transductive: they do not
/// implement `Predictor` and cannot predict unseen samples.
pub trait Clusterer {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()>;

    fn labels(&self) -> Result<&Array1<usize>>;
}