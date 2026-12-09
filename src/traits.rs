use ndarray::{Array1, Array2};

use crate::error::Result;

pub trait Estimator {
    type Target;

    fn fit(&mut self, x: &Array2<f64>, y: &Array1<Self::Target>) -> Result<()>;
}

pub trait Predictor {
    type Output;

    fn predict(&self, x: &Array2<f64>) -> Result<Array1<Self::Output>>;
}

pub trait Transformer {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()>;

    fn transform(&self, x: &Array2<f64>) -> Result<Array2<f64>>;

    fn fit_transform(&mut self, x: &Array2<f64>) -> Result<Array2<f64>> {
        self.fit(x)?;
        self.transform(x)
    }
}

pub trait Clusterer {
    fn fit(&mut self, x: &Array2<f64>) -> Result<()>;

    fn labels(&self) -> Result<&Array1<usize>>;
}