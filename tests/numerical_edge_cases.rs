use l3arn::classification::{GaussianNB, LogisticRegression, MultinomialNB};
use l3arn::clustering::{
    AgglomerativeClustering, CovarianceType, DBSCAN, GaussianMixture, KMeans, NOISE,
};
use l3arn::error::MlError;
use l3arn::metrics::{
    Average, accuracy, calinski_harabasz_score, davies_bouldin_score, f1_score,
    mean_absolute_error, mean_squared_error, precision, r2_score, recall, silhouette_score,
};
use l3arn::preprocessing::{ImputeStrategy, MinMaxScaler, SimpleImputer, StandardScaler};
use l3arn::regression::{LassoRegression, LinearRegression, RidgeRegression};
use l3arn::traits::{Clusterer, Estimator, Predictor, Transformer};
use ndarray::array;

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

fn assert_relative_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance * expected.abs().max(1.0),
        "expected {expected}, got {actual}"
    );
}

#[test]
fn qr_regression_handles_near_collinearity_and_rejects_rank_deficiency() {
    let x = array![[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
    let y = array![1.0, 3.0, 5.0, 7.0];
    assert!(matches!(
        LinearRegression::new().fit(&x, &y),
        Err(MlError::Singular { .. })
    ));

    let near = array![
        [1.0, 1.0],
        [1.0, 1.00000001],
        [1.0, 1.00000002],
        [1.0, 1.00000003]
    ];
    let near_y = array![2.0, 2.00000001, 2.00000002, 2.00000003];
    let mut model = LinearRegression::new().with_fit_intercept(false);
    model.fit(&near, &near_y).unwrap();
    assert_relative_close(model.coefficients().unwrap()[0], 1.0, 1e-7);
    assert_relative_close(model.coefficients().unwrap()[1], 1.0, 1e-7);
}

#[test]
fn cholesky_regression_handles_constant_features_with_ridge_regularization() {
    let x = array![[4.0, 2.0], [4.0, 2.0], [4.0, 2.0]];
    let y = array![1.0, 2.0, 3.0];
    let mut model = RidgeRegression::new().with_alpha(1.0);
    model.fit(&x, &y).unwrap();

    assert_close(model.coefficients().unwrap()[0], 0.0, 1e-12);
    assert_close(model.coefficients().unwrap()[1], 0.0, 1e-12);
    assert_close(model.intercept().unwrap(), 2.0, 1e-12);
    assert_eq!(model.predict(&x).unwrap(), array![2.0, 2.0, 2.0]);
}

#[test]
fn gaussian_mixture_cholesky_rejects_singular_covariance_and_accepts_regularized_one() {
    let collinear = array![[-1.0, -1.0], [0.0, 0.0], [1.0, 1.0], [2.0, 2.0]];
    let mut singular = GaussianMixture::new()
        .with_n_components(1)
        .with_covariance_type(CovarianceType::Full)
        .with_reg_covar(0.0)
        .with_seed(7);
    assert!(matches!(
        singular.fit(&collinear),
        Err(MlError::Singular { .. })
    ));

    let mut regularized = GaussianMixture::new()
        .with_n_components(1)
        .with_covariance_type(CovarianceType::Full)
        .with_reg_covar(1e-10)
        .with_seed(7);
    regularized.fit(&collinear).unwrap();
    let covariance = &regularized.covariances().unwrap()[0];
    assert!(covariance[[0, 0]] * covariance[[1, 1]] - covariance[[0, 1]].powi(2) > 0.0);
}

#[test]
fn linear_regression_preserves_large_and_small_scale_coefficients() {
    let mut large = LinearRegression::new().with_fit_intercept(false);
    large
        .fit(
            &array![[1e150], [2e150], [3e150]],
            &array![2e150, 4e150, 6e150],
        )
        .unwrap();
    assert_relative_close(large.coefficients().unwrap()[0], 2.0, 1e-12);

    let mut small = LinearRegression::new().with_fit_intercept(false);
    small
        .fit(
            &array![[1e-150], [2e-150], [3e-150]],
            &array![2e-150, 4e-150, 6e-150],
        )
        .unwrap();
    assert_relative_close(small.coefficients().unwrap()[0], 2.0, 1e-12);
}

#[test]
fn regression_handles_constant_features_and_iteration_limits() {
    let x = array![[4.0], [4.0], [4.0]];
    let y = array![1.0, 2.0, 3.0];
    let mut ridge = RidgeRegression::new().with_alpha(0.5);
    ridge.fit(&x, &y).unwrap();
    assert_close(ridge.coefficients().unwrap()[0], 0.0, 1e-12);
    assert_close(ridge.intercept().unwrap(), 2.0, 1e-12);

    let mut lasso = LassoRegression::new().with_max_iter(1).with_alpha(0.0);
    lasso
        .fit(&array![[-1.0], [0.0], [1.0]], &array![-2.0, 0.0, 2.0])
        .unwrap();
    assert_eq!(lasso.n_iter(), Some(1));
    assert!(lasso.predict(&array![[0.5]]).unwrap()[0].is_finite());
}

#[test]
fn classification_handles_extreme_logits_zero_counts_and_degenerate_features() {
    let mut logistic = LogisticRegression::new()
        .with_learning_rate(0.1)
        .with_max_iter(1);
    logistic.fit(&array![[-1.0], [1.0]], &array![0, 1]).unwrap();
    assert_eq!(logistic.n_iter(), Some(1));
    assert_eq!(
        logistic.predict(&array![[-1e150], [1e150]]).unwrap(),
        array![0, 1]
    );

    let counts = array![[0.0, 0.0], [0.0, 0.0], [2.0, 0.0], [1.0, 0.0]];
    let classes = array![1, 1, 2, 2];
    let mut multinomial = MultinomialNB::new();
    multinomial.fit(&counts, &classes).unwrap();
    assert_eq!(multinomial.predict(&array![[0.0, 0.0]]).unwrap(), array![1]);
    assert!(
        MultinomialNB::new()
            .with_alpha(0.0)
            .fit(&counts, &classes)
            .is_err()
    );

    let mut gaussian = GaussianNB::new().with_var_smoothing(0.0);
    assert!(matches!(
        gaussian.fit(&array![[0.0], [0.0], [2.0], [2.0]], &array![0, 0, 1, 1]),
        Err(MlError::Singular { .. })
    ));
}

#[test]
fn classification_extreme_finite_training_values_return_errors_instead_of_panicking() {
    let result = LogisticRegression::new()
        .with_learning_rate(1.0)
        .with_max_iter(5)
        .fit(&array![[-f64::MAX], [f64::MAX]], &array![0, 1]);
    assert!(matches!(result, Err(MlError::NonFiniteValue { .. })));
}

#[test]
fn clustering_handles_duplicate_and_single_sample_datasets() {
    let duplicates = array![[2.0, -1.0], [2.0, -1.0], [2.0, -1.0]];

    let mut kmeans = KMeans::new()
        .with_n_clusters(2)
        .with_seed(11)
        .with_max_iter(1);
    kmeans.fit(&duplicates).unwrap();
    assert_eq!(kmeans.inertia(), Some(0.0));
    assert_eq!(kmeans.n_iter(), Some(1));
    assert!(kmeans.labels().unwrap().iter().all(|&label| label < 2));

    let mut dbscan = DBSCAN::new().with_eps(0.1).with_min_samples(2);
    dbscan.fit(&duplicates).unwrap();
    assert_eq!(dbscan.labels().unwrap(), &array![0, 0, 0]);

    let mut agglomerative = AgglomerativeClustering::new().with_n_clusters(1);
    agglomerative.fit(&array![[3.0]]).unwrap();
    assert_eq!(agglomerative.labels().unwrap(), &array![0]);

    let mut singleton_mixture = GaussianMixture::new()
        .with_n_components(1)
        .with_reg_covar(0.1)
        .with_seed(11)
        .with_max_iter(1);
    singleton_mixture.fit(&array![[3.0, 4.0]]).unwrap();
    assert_eq!(singleton_mixture.n_iter(), Some(1));
}

#[test]
fn metrics_handle_constant_targets_single_classes_and_degenerate_partitions() {
    let actual = array![2.0, 2.0, 2.0];
    let predicted = array![2.0, 3.0, 1.0];
    assert_close(
        mean_absolute_error(&actual, &predicted).unwrap(),
        2.0 / 3.0,
        1e-12,
    );
    assert_close(
        mean_squared_error(&actual, &predicted).unwrap(),
        2.0 / 3.0,
        1e-12,
    );
    assert!(matches!(
        r2_score(&actual, &predicted),
        Err(MlError::Singular { .. })
    ));

    let labels = array![7, 7, 7];
    assert_eq!(accuracy(&labels, &labels).unwrap(), 1.0);
    assert_eq!(precision(&labels, &labels, Average::Macro).unwrap(), 1.0);
    assert_eq!(recall(&labels, &labels, Average::Weighted).unwrap(), 1.0);
    assert_eq!(f1_score(&labels, &labels, Average::Micro).unwrap(), 1.0);
    assert!(precision(&labels, &labels, Average::Binary { positive_label: 7 }).is_err());

    let x = array![[0.0], [0.1], [1.0], [1.1]];
    assert!(silhouette_score(&x, &array![0, 0, 0, 0]).is_err());
    assert!(
        davies_bouldin_score(&array![[0.0], [0.0], [0.0], [0.0]], &array![0, 0, 1, 1]).is_err()
    );
    assert!(calinski_harabasz_score(&x, &array![0, 1, 2, 3]).is_err());
    assert!(
        calinski_harabasz_score(&array![[0.0], [0.0], [1.0], [1.0]], &array![0, 0, 1, 1]).is_err()
    );
}

#[test]
fn metrics_reject_unrepresentable_extreme_errors_without_panicking() {
    let result = mean_absolute_error(&array![f64::MAX], &array![-f64::MAX]);
    assert!(matches!(result, Err(MlError::NonFiniteValue { .. })));
    let squared = mean_squared_error(&array![f64::MAX], &array![-f64::MAX]);
    assert!(matches!(squared, Err(MlError::NonFiniteValue { .. })));
}

#[test]
fn preprocessing_handles_constant_columns_extremes_and_missing_values() {
    let extremes = array![[-f64::MAX], [f64::MAX]];
    let mut standard = StandardScaler::new();
    let transformed = standard.fit_transform(&extremes).unwrap();
    assert_eq!(transformed, array![[-1.0], [1.0]]);
    assert_eq!(standard.inverse_transform(&transformed).unwrap(), extremes);

    let mut minmax = MinMaxScaler::new();
    assert!(matches!(
        minmax.fit(&extremes),
        Err(MlError::NonFiniteValue { .. })
    ));

    let values = array![[-f64::MAX], [f64::NAN], [f64::MAX]];
    for strategy in [ImputeStrategy::Mean, ImputeStrategy::Median] {
        let mut imputer = SimpleImputer::new().with_strategy(strategy);
        let transformed = imputer.fit_transform(&values).unwrap();
        assert_close(transformed[[1, 0]], 0.0, 0.0);
    }

    let mut all_missing = SimpleImputer::new().with_strategy(ImputeStrategy::Mean);
    assert!(matches!(
        all_missing.fit(&array![[f64::NAN], [f64::NAN]]),
        Err(MlError::EmptyInput { .. })
    ));
}

#[test]
fn clustering_noise_is_preserved_in_labels_but_excluded_from_internal_scores() {
    let x = array![[0.0], [0.2], [10.0], [10.2], [1e100]];
    let labels = array![0, 0, 1, 1, NOISE];
    assert_close(silhouette_score(&x, &labels).unwrap(), 0.979998, 3e-6);
}
