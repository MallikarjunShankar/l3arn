# L3arn

L3arn is a lightweight classical machine-learning library written in Rust. It provides a small, explicit API for dense numerical datasets, common preprocessing, estimators, clustering, and metrics. The goal is to make the core operations usable directly without requiring a larger framework.

## Installation

L3arn is not currently published to crates.io. To use it before publication, make a local checkout and add its path to your project's `Cargo.toml`:

```toml
[dependencies]
l3arn = { path = "../l3arn" }
```

Replace the path with the location of your checkout. The crate uses Rust 1.85 or newer. A crates.io version may be used after the package is published.

## Supported algorithms

### Regression

- Linear regression
- Polynomial regression
- Ridge regression
- Lasso regression

### Classification

- Logistic regression
- K-nearest neighbors (Euclidean or Manhattan distance; uniform or distance weighting)
- Gaussian naive Bayes
- Multinomial naive Bayes
- Bernoulli naive Bayes

### Clustering

- K-Means
- DBSCAN
- Agglomerative clustering (single, complete, average, and Ward linkage)
- Gaussian mixture models (full and diagonal covariance)

### Metrics

Regression: mean absolute error, mean squared error, root mean squared error, and R-squared.

Classification: confusion matrix, accuracy, precision, recall, F1, and balanced accuracy.

Clustering: silhouette, Davies-Bouldin, Calinski-Harabasz, and adjusted Rand scores.

## Data and preprocessing

Features are represented as dense `ndarray::Array2<f64>` matrices. `Dataset<T>` pairs a feature matrix with a target array, validates sample dimensions, supports seeded train/test splitting, and can select feature columns. `load_csv` reads numeric feature columns and parses the named target column; empty feature cells are represented as `NaN`.

Available preprocessing tools are:

- `StandardScaler` and `MinMaxScaler`
- `SimpleImputer` with mean, median, most-frequent, and constant strategies
- `LabelEncoder` and `OneHotEncoder`
- `PolynomialFeatures`

Transformers are explicit: fit them on training data, then transform the data to which they should be applied.

## Quick start

This example fits a linear model, predicts a new value, and evaluates the prediction:

```rust
use l3arn::metrics::mean_absolute_error;
use l3arn::regression::LinearRegression;
use l3arn::traits::{Estimator, Predictor};
use ndarray::array;

fn main() -> l3arn::error::Result<()> {
    let x = array![[1.0], [2.0], [3.0], [4.0]];
    let y = array![3.0, 5.0, 7.0, 9.0];

    let mut model = LinearRegression::new();
    model.fit(&x, &y)?;

    let predictions = model.predict(&array![[5.0]])?;
    println!("prediction for x=5: {}", predictions[0]);
    println!("training MAE: {}", mean_absolute_error(&y, &model.predict(&x)?)?);
    Ok(())
}
```

## Classification with string labels

Classification estimators accept `usize` class indices. `LabelEncoder` converts
string categories to sorted contiguous indices for fitting and predictions back
to strings for display:

```rust
use l3arn::classification::LogisticRegression;
use l3arn::preprocessing::LabelEncoder;
use l3arn::traits::{Estimator, Predictor};
use ndarray::array;

fn main() -> l3arn::error::Result<()> {
    let labels = array![
        "cat".to_string(),
        "cat".to_string(),
        "dog".to_string(),
        "dog".to_string()
    ];
    let mut encoder = LabelEncoder::new();
    let y = encoder.fit_transform(&labels)?;

    let x = array![[-2.0], [-1.0], [1.0], [2.0]];
    let mut model = LogisticRegression::new();
    model.fit(&x, &y)?;

    let predicted = model.predict(&array![[1.5]])?;
    println!("prediction: {:?}", encoder.inverse_transform(&predicted)?);
    Ok(())
}
```

Runnable examples are in `examples/`. From the repository root, run one with:

```sh
cargo run --example linear_regression
```

Other examples demonstrate logistic-regression classification, K-Means, preprocessing, and model serialization.

For reproducible randomized clustering, provide a seed using the estimator's `with_seed` method. Estimators and transformers report operational failures through `l3arn::error::Result`.

## Model serialization

All 13 estimators support JSON round trips through `ModelSerialization`.
`to_json` and `from_json` convert a model to and from an in-memory JSON string;
opening files, choosing paths, or persisting that string is the caller's
responsibility:

```rust
use l3arn::regression::LinearRegression;
use l3arn::serialization::ModelSerialization;

fn main() -> l3arn::error::Result<()> {
    let model = LinearRegression::new();
    let json = model.to_json()?;
    let restored = LinearRegression::from_json(&json)?;
    println!("{restored:?}");
    Ok(())
}
```

The serialized envelope records a format version and model type. Deserialization checks both, then validates the model state. This API returns JSON strings; applications decide where and how to store them.

## Errors

Operations that can fail return `Result<T, MlError>`. Errors distinguish empty inputs, shape mismatches, invalid parameters, non-finite values, singular or ill-conditioned numerical systems, CSV/I/O failures, and serialization failures. Use `?` to propagate errors or match on `MlError` when the caller needs to handle particular cases.

## Current limitations and non-goals

- Features are dense `f64` arrays; sparse matrices, GPU execution, automatic differentiation, and deep-learning models are not provided.
- CSV feature values must be numeric. Use the encoders for categorical data supplied through the API.
- There are no built-in pipelines, automatic hyperparameter search, or probability-output methods.
- Model serialization is JSON-based and does not provide file management or a compatibility guarantee across arbitrary future format versions.
- The project focuses on classical estimators and explicit fit/transform/predict calls rather than a general-purpose data-science framework.

## License

L3arn is licensed under the MIT License. See [LICENSE](LICENSE) for the full text.
