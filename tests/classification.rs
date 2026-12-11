use l3arn::classification::{
    BernoulliNB, DistanceMetric, GaussianNB, KNNClassifier, KnnWeights, LogisticRegression,
    MultinomialNB,
};
use l3arn::traits::{Estimator, Predictor};
use ndarray::array;

#[test]
fn logistic_regression_learns_sorted_noncontiguous_class_labels() {
    let x = array![[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]];
    let y = array![12, 12, 12, 5, 5, 5];
    let mut model = LogisticRegression::new()
        .with_learning_rate(0.1)
        .with_max_iter(2000)
        .with_tol(1e-8);

    assert!(model.predict(&x).is_err());
    model.fit(&x, &y).unwrap();
    assert_eq!(model.classes().unwrap(), &[5, 12]);
    assert_eq!(model.predict(&x).unwrap(), array![12, 12, 12, 5, 5, 5]);
    assert!(model.n_iter().unwrap() > 0);
    assert_eq!(model.coefficients().unwrap().nrows(), 2);
}

#[test]
fn logistic_regression_predicts_three_classes_with_sorted_identifiers() {
    let x = array![
        [-3.0, 0.0],
        [-2.0, 0.0],
        [3.0, 0.0],
        [2.0, 0.0],
        [0.0, 3.0],
        [0.0, 2.0]
    ];
    let y = array![40, 40, 10, 10, 25, 25];
    let mut model = LogisticRegression::new()
        .with_learning_rate(0.1)
        .with_max_iter(3000)
        .with_tol(1e-8);

    model.fit(&x, &y).unwrap();
    assert_eq!(model.classes().unwrap(), &[10, 25, 40]);
    assert_eq!(model.predict(&x).unwrap(), y);
}

#[test]
fn knn_predicts_with_distance_weighting_and_noncontiguous_classes() {
    let x = array![[0.0], [1.0], [9.0], [10.0]];
    let y = array![3, 3, 8, 8];
    let query = array![[0.2], [9.8]];
    let mut model = KNNClassifier::new()
        .with_k(1)
        .with_metric(DistanceMetric::Manhattan)
        .with_weights(KnnWeights::Distance);

    model.fit(&x, &y).unwrap();
    assert_eq!(model.classes().unwrap(), &[3, 8]);
    assert_eq!(model.predict(&query).unwrap(), array![3, 8]);
}

#[test]
fn knn_distance_weighting_can_outvote_a_uniform_majority() {
    let x = array![[0.1], [-0.8], [1.0]];
    let y = array![2, 9, 9];
    let query = array![[0.0]];

    let mut uniform = KNNClassifier::new().with_k(3);
    uniform.fit(&x, &y).unwrap();
    assert_eq!(uniform.predict(&query).unwrap(), array![9]);

    let mut distance_weighted = KNNClassifier::new()
        .with_k(3)
        .with_weights(KnnWeights::Distance);
    distance_weighted.fit(&x, &y).unwrap();
    assert_eq!(distance_weighted.predict(&query).unwrap(), array![2]);
}

#[test]
fn gaussian_nb_uses_gaussian_likelihoods_for_sorted_class_ids() {
    let x = array![[-2.2], [-1.8], [-2.0], [2.0], [1.8], [2.2]];
    let y = array![9, 9, 9, 4, 4, 4];
    let mut model = GaussianNB::new();
    model.fit(&x, &y).unwrap();

    assert_eq!(model.classes().unwrap(), &[4, 9]);
    assert_eq!(model.predict(&array![[-2.1], [2.1]]).unwrap(), array![9, 4]);
    assert_eq!(model.priors().unwrap(), &array![0.5, 0.5]);
    assert!(model.variances().unwrap().iter().all(|value| *value > 0.0));
}

#[test]
fn multinomial_nb_predicts_from_nonnegative_counts() {
    let x = array![[3.0, 0.0], [2.0, 0.0], [0.0, 3.0], [0.0, 2.0]];
    let y = array![7, 7, 2, 2];
    let mut model = MultinomialNB::new();
    model.fit(&x, &y).unwrap();

    assert_eq!(model.classes().unwrap(), &[2, 7]);
    assert_eq!(
        model.predict(&array![[4.0, 0.0], [0.0, 4.0]]).unwrap(),
        array![7, 2]
    );
    assert_eq!(model.priors().unwrap(), &array![0.5, 0.5]);
}

#[test]
fn bernoulli_nb_binarizes_inputs_and_predicts_classes() {
    let x = array![[1.0, 0.0], [0.8, 0.1], [0.0, 1.0], [0.1, 0.9]];
    let y = array![3, 3, 6, 6];
    let mut model = BernoulliNB::new().with_binarize(0.5);
    model.fit(&x, &y).unwrap();

    assert_eq!(
        model.predict(&array![[0.9, 0.0], [0.0, 0.9]]).unwrap(),
        array![3, 6]
    );
    assert_eq!(model.classes().unwrap(), &[3, 6]);
    assert_eq!(model.feature_log_prob().unwrap().dim(), (2, 2));
    assert_eq!(model.feature_log_prob_neg().unwrap().dim(), (2, 2));
}

#[test]
fn classifiers_reject_invalid_training_and_prediction_inputs() {
    let x = array![[0.0], [1.0]];
    let y = array![0, 1];

    assert!(LogisticRegression::new().fit(&x, &array![0]).is_err());
    assert!(
        LogisticRegression::new()
            .with_max_iter(0)
            .fit(&x, &y)
            .is_err()
    );
    assert!(LogisticRegression::new().fit(&x, &array![1, 1]).is_err());

    assert!(KNNClassifier::new().with_k(0).fit(&x, &y).is_err());
    assert!(KNNClassifier::new().with_k(3).fit(&x, &y).is_err());
    assert!(
        KNNClassifier::new()
            .fit(&array![[f64::NAN], [1.0]], &y)
            .is_err()
    );

    assert!(GaussianNB::new().fit(&x, &array![1, 1]).is_err());
    assert!(
        GaussianNB::new()
            .fit(&array![[f64::INFINITY], [1.0]], &y)
            .is_err()
    );
    assert!(
        MultinomialNB::new()
            .fit(&array![[-1.0], [1.0]], &y)
            .is_err()
    );
    assert!(BernoulliNB::new().with_alpha(-1.0).fit(&x, &y).is_err());

    let mut fitted = KNNClassifier::new().with_k(1);
    fitted.fit(&x, &y).unwrap();
    assert!(fitted.predict(&array![[1.0, 2.0]]).is_err());
    assert!(fitted.predict(&array![[f64::NAN]]).is_err());
}
