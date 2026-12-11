//! A lightweight classical machine-learning library for dense numerical data.
//!
//! L3arn provides explicit dataset, preprocessing, estimator, metric, and JSON
//! serialization APIs. Features are represented by [`ndarray::Array2<f64>`]
//! matrices and targets may be numeric regression values or `usize` class
//! indices. Fitting a transformer or estimator mutates its learned state; call
//! [`traits::Estimator::fit`] or [`traits::Transformer::fit`] explicitly before
//! transform or prediction methods.
//!
//! The public API is organized by responsibility:
//!
//! - [`data`] loads and holds tabular data.
//! - [`preprocessing`] transforms numeric features and encodes string labels.
//! - [`regression`], [`classification`], and [`clustering`] contain estimators.
//! - [`metrics`] calculates regression, classification, and clustering scores.
//! - [`serialization`] provides JSON round trips for fitted estimators.
//! - [`error`] defines the shared [`error::Result`] and error enum.
//!
//! The library is intentionally dense and classical: sparse matrices, GPU
//! execution, pipelines, automatic hyperparameter search, and probability
//! output APIs are not included.
pub mod error;
pub mod traits;
pub mod data;
pub mod preprocessing;
pub mod regression;
pub mod classification;
pub mod clustering;
pub mod metrics;
pub mod serialization;
mod math;