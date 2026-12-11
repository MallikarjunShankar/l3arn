use l3arn::classification::{
    BernoulliNB, GaussianNB, KNNClassifier, LogisticRegression, MultinomialNB,
};
use l3arn::clustering::{
    AgglomerativeClustering, CovarianceType, DBSCAN, GaussianMixture, KMeans, Linkage, NOISE,
};
use l3arn::regression::{LassoRegression, LinearRegression, PolynomialRegression, RidgeRegression};
use l3arn::serialization::ModelSerialization;
use l3arn::traits::{Clusterer, Estimator, Predictor};
use ndarray::array;

macro_rules! assert_unfitted_round_trip {
    ($model:expr, $model_type:ty) => {{
        let json = $model.to_json().unwrap();
        <$model_type>::from_json(&json).unwrap();
    }};
}

fn assert_predictions_close(actual: &ndarray::Array1<f64>, expected: &ndarray::Array1<f64>) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() <= 1e-12, "{actual} != {expected}");
    }
}

#[test]
fn all_thirteen_estimators_round_trip_unfitted_state() {
    assert_unfitted_round_trip!(LinearRegression::new(), LinearRegression);
    assert_unfitted_round_trip!(PolynomialRegression::new(), PolynomialRegression);
    assert_unfitted_round_trip!(RidgeRegression::new(), RidgeRegression);
    assert_unfitted_round_trip!(LassoRegression::new(), LassoRegression);
    assert_unfitted_round_trip!(LogisticRegression::new(), LogisticRegression);
    assert_unfitted_round_trip!(KNNClassifier::new(), KNNClassifier);
    assert_unfitted_round_trip!(GaussianNB::new(), GaussianNB);
    assert_unfitted_round_trip!(MultinomialNB::new(), MultinomialNB);
    assert_unfitted_round_trip!(BernoulliNB::new(), BernoulliNB);
    assert_unfitted_round_trip!(KMeans::new(), KMeans);
    assert_unfitted_round_trip!(DBSCAN::new(), DBSCAN);
    assert_unfitted_round_trip!(AgglomerativeClustering::new(), AgglomerativeClustering);
    assert_unfitted_round_trip!(GaussianMixture::new(), GaussianMixture);
}

#[test]
fn fitted_predictive_estimators_preserve_predictions_after_round_trip() {
    let regression_x = array![[-1.0], [0.0], [1.0], [2.0]];
    let regression_y = array![-1.0, 1.0, 3.0, 5.0];
    let regression_query = array![[-0.5], [1.5]];

    let mut linear = LinearRegression::new();
    linear.fit(&regression_x, &regression_y).unwrap();
    let restored = LinearRegression::from_json(&linear.to_json().unwrap()).unwrap();
    assert_predictions_close(
        &linear.predict(&regression_query).unwrap(),
        &restored.predict(&regression_query).unwrap(),
    );

    let mut polynomial = PolynomialRegression::new().with_degree(2);
    polynomial.fit(&regression_x, &regression_y).unwrap();
    let restored = PolynomialRegression::from_json(&polynomial.to_json().unwrap()).unwrap();
    assert_predictions_close(
        &polynomial.predict(&regression_query).unwrap(),
        &restored.predict(&regression_query).unwrap(),
    );

    let mut ridge = RidgeRegression::new().with_alpha(0.5);
    ridge.fit(&regression_x, &regression_y).unwrap();
    let restored = RidgeRegression::from_json(&ridge.to_json().unwrap()).unwrap();
    assert_predictions_close(
        &ridge.predict(&regression_query).unwrap(),
        &restored.predict(&regression_query).unwrap(),
    );

    let mut lasso = LassoRegression::new().with_alpha(0.0);
    lasso.fit(&regression_x, &regression_y).unwrap();
    let restored = LassoRegression::from_json(&lasso.to_json().unwrap()).unwrap();
    assert_predictions_close(
        &lasso.predict(&regression_query).unwrap(),
        &restored.predict(&regression_query).unwrap(),
    );

    let classification_x = array![[-2.0], [-1.0], [1.0], [2.0]];
    let classification_y = array![8, 8, 3, 3];
    let classification_query = array![[-1.5], [1.5]];

    let mut logistic = LogisticRegression::new()
        .with_learning_rate(0.1)
        .with_max_iter(500)
        .with_tol(1e-8);
    logistic.fit(&classification_x, &classification_y).unwrap();
    let restored = LogisticRegression::from_json(&logistic.to_json().unwrap()).unwrap();
    assert_eq!(
        logistic.predict(&classification_query).unwrap(),
        restored.predict(&classification_query).unwrap()
    );

    let mut knn = KNNClassifier::new().with_k(1);
    knn.fit(&classification_x, &classification_y).unwrap();
    let restored = KNNClassifier::from_json(&knn.to_json().unwrap()).unwrap();
    assert_eq!(
        knn.predict(&classification_query).unwrap(),
        restored.predict(&classification_query).unwrap()
    );

    let mut gaussian_nb = GaussianNB::new();
    gaussian_nb
        .fit(&classification_x, &classification_y)
        .unwrap();
    let restored = GaussianNB::from_json(&gaussian_nb.to_json().unwrap()).unwrap();
    assert_eq!(
        gaussian_nb.predict(&classification_query).unwrap(),
        restored.predict(&classification_query).unwrap()
    );

    let count_x = array![[3.0, 0.0], [2.0, 0.0], [0.0, 3.0], [0.0, 2.0]];
    let mut multinomial_nb = MultinomialNB::new();
    multinomial_nb.fit(&count_x, &classification_y).unwrap();
    let restored = MultinomialNB::from_json(&multinomial_nb.to_json().unwrap()).unwrap();
    assert_eq!(
        multinomial_nb.predict(&count_x).unwrap(),
        restored.predict(&count_x).unwrap()
    );

    let mut bernoulli_nb = BernoulliNB::new();
    bernoulli_nb.fit(&count_x, &classification_y).unwrap();
    let restored = BernoulliNB::from_json(&bernoulli_nb.to_json().unwrap()).unwrap();
    assert_eq!(
        bernoulli_nb.predict(&count_x).unwrap(),
        restored.predict(&count_x).unwrap()
    );

    let cluster_x = array![[-10.0], [-9.0], [9.0], [10.0]];
    let mut kmeans = KMeans::new().with_n_clusters(2).with_seed(5);
    kmeans.fit(&cluster_x).unwrap();
    let restored = KMeans::from_json(&kmeans.to_json().unwrap()).unwrap();
    assert_eq!(
        kmeans.predict(&array![[-9.5], [9.5]]).unwrap(),
        restored.predict(&array![[-9.5], [9.5]]).unwrap()
    );

    let mut dbscan = DBSCAN::new().with_eps(1.1).with_min_samples(2);
    dbscan.fit(&cluster_x).unwrap();
    let restored = DBSCAN::from_json(&dbscan.to_json().unwrap()).unwrap();
    assert_eq!(dbscan.labels().unwrap(), restored.labels().unwrap());

    let mut agglomerative = AgglomerativeClustering::new()
        .with_n_clusters(2)
        .with_linkage(Linkage::Complete);
    agglomerative.fit(&cluster_x).unwrap();
    let restored = AgglomerativeClustering::from_json(&agglomerative.to_json().unwrap()).unwrap();
    assert_eq!(agglomerative.labels().unwrap(), restored.labels().unwrap());

    let mut mixture = GaussianMixture::new()
        .with_n_components(2)
        .with_covariance_type(CovarianceType::Diag)
        .with_reg_covar(1e-3)
        .with_seed(5);
    mixture.fit(&cluster_x).unwrap();
    let restored = GaussianMixture::from_json(&mixture.to_json().unwrap()).unwrap();
    assert_eq!(
        mixture.predict(&array![[-9.5], [9.5]]).unwrap(),
        restored.predict(&array![[-9.5], [9.5]]).unwrap()
    );
    assert_eq!(mixture.labels().unwrap(), restored.labels().unwrap());
}

#[test]
fn full_covariance_gaussian_mixture_round_trip_preserves_predictions() {
    let x = array![
        [-6.0, -6.0],
        [-5.0, -4.0],
        [-4.0, -5.0],
        [4.0, 5.0],
        [5.0, 6.0],
        [6.0, 4.0]
    ];
    let query = array![[-5.0, -5.0], [5.0, 5.0]];
    let mut model = GaussianMixture::new()
        .with_n_components(2)
        .with_covariance_type(CovarianceType::Full)
        .with_reg_covar(0.05)
        .with_max_iter(100)
        .with_seed(31);
    model.fit(&x).unwrap();

    let covariances = model.covariances().unwrap();
    assert_eq!(covariances.len(), 2);
    for covariance in covariances {
        assert_eq!(covariance.dim(), (2, 2));
        assert_eq!(covariance[[0, 1]], covariance[[1, 0]]);
        assert!(covariance[[0, 0]] > 0.0);
        assert!(
            covariance[[0, 0]] * covariance[[1, 1]] - covariance[[0, 1]] * covariance[[1, 0]] > 0.0
        );
    }
    assert!((model.weights().unwrap().sum() - 1.0).abs() <= 1e-12);

    let expected_predictions = model.predict(&query).unwrap();
    let restored = GaussianMixture::from_json(&model.to_json().unwrap()).unwrap();
    assert_eq!(restored.predict(&query).unwrap(), expected_predictions);
}

#[test]
fn dbscan_round_trip_preserves_cluster_and_noise_labels() {
    let x = array![[0.0], [0.1], [5.0], [5.1], [20.0]];
    let mut model = DBSCAN::new().with_eps(0.2).with_min_samples(2);
    model.fit(&x).unwrap();

    let expected = model.labels().unwrap().clone();
    assert_eq!(expected[4], NOISE);
    let restored = DBSCAN::from_json(&model.to_json().unwrap()).unwrap();
    assert_eq!(restored.labels().unwrap(), &expected);
    assert_eq!(restored.labels().unwrap()[4], NOISE);
}

#[test]
fn deserialization_rejects_malformed_json_wrong_type_and_unknown_version() {
    assert!(LinearRegression::from_json("{").is_err());

    let json = LinearRegression::new().to_json().unwrap();
    let mut wrong_type: serde_json::Value = serde_json::from_str(&json).unwrap();
    wrong_type["model_type"] = serde_json::json!("RidgeRegression");
    assert!(LinearRegression::from_json(&wrong_type.to_string()).is_err());

    let mut wrong_version: serde_json::Value = serde_json::from_str(&json).unwrap();
    wrong_version["format_version"] = serde_json::json!(42);
    assert!(LinearRegression::from_json(&wrong_version.to_string()).is_err());
}

#[test]
fn deserialization_rejects_malformed_learned_state() {
    let mut json: serde_json::Value =
        serde_json::from_str(&LinearRegression::new().to_json().unwrap()).unwrap();
    json["model"]["coefficients"] = serde_json::json!([]);
    json["model"]["intercept"] = serde_json::json!(0.0);
    assert!(LinearRegression::from_json(&json.to_string()).is_err());

    let mut cluster_json: serde_json::Value =
        serde_json::from_str(&KMeans::new().to_json().unwrap()).unwrap();
    cluster_json["model"]["n_clusters"] = serde_json::json!(0);
    assert!(KMeans::from_json(&cluster_json.to_string()).is_err());
}
