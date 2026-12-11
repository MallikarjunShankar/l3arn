use l3arn::preprocessing::{
    ImputeStrategy, LabelEncoder, MinMaxScaler, OneHotEncoder, PolynomialFeatures, SimpleImputer,
    StandardScaler, UnknownCategoryHandling,
};
use l3arn::traits::Transformer;
use ndarray::{Array2, array};

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn standard_scaler_centers_scales_and_round_trips() {
    let x = array![[1.0, 10.0], [3.0, 10.0], [5.0, 10.0]];
    let mut scaler = StandardScaler::new();
    let transformed = scaler.fit_transform(&x).unwrap();

    assert_eq!(scaler.mean().unwrap(), &array![3.0, 10.0]);
    assert_close(scaler.scale().unwrap()[0], (8.0_f64 / 3.0).sqrt(), 1e-12);
    assert_eq!(scaler.scale().unwrap()[1], 1.0);
    assert_close(transformed[[0, 0]], -1.224744871391589, 1e-12);
    assert_eq!(transformed.column(1).to_owned(), array![0.0, 0.0, 0.0]);

    let restored = scaler.inverse_transform(&transformed).unwrap();
    for (actual, expected) in restored.iter().zip(x.iter()) {
        assert_close(*actual, *expected, 1e-12);
    }
}

#[test]
fn minmax_scaler_handles_constant_columns_and_round_trips() {
    let x = array![[2.0, 7.0], [4.0, 7.0], [6.0, 7.0]];
    let mut scaler = MinMaxScaler::new();
    let transformed = scaler.fit_transform(&x).unwrap();

    assert_eq!(scaler.data_min().unwrap(), &array![2.0, 7.0]);
    assert_eq!(scaler.data_range().unwrap(), &array![4.0, 1.0]);
    assert_eq!(transformed, array![[0.0, 0.0], [0.5, 0.0], [1.0, 0.0]]);
    assert_eq!(scaler.inverse_transform(&transformed).unwrap(), x);
}

#[test]
fn scalers_reject_use_before_fit_and_invalid_inputs() {
    let input = array![[1.0, 2.0]];
    assert!(StandardScaler::new().transform(&input).is_err());
    assert!(StandardScaler::new().inverse_transform(&input).is_err());
    assert!(MinMaxScaler::new().transform(&input).is_err());
    assert!(MinMaxScaler::new().inverse_transform(&input).is_err());

    let mut scaler = StandardScaler::new();
    assert!(scaler.fit(&Array2::zeros((0, 1))).is_err());
    assert!(scaler.fit(&array![[f64::NAN]]).is_err());
    scaler.fit(&array![[1.0, 2.0]]).unwrap();
    assert!(scaler.transform(&array![[1.0]]).is_err());
    assert!(scaler.transform(&array![[f64::INFINITY, 2.0]]).is_err());
}

#[test]
fn simple_imputer_supports_each_strategy() {
    let x = array![[1.0, 2.0, 1.0], [f64::NAN, f64::NAN, 3.0], [3.0, 4.0, 3.0]];

    let strategies = [
        (ImputeStrategy::Mean, [2.0, 3.0, 7.0 / 3.0]),
        (ImputeStrategy::Median, [2.0, 3.0, 3.0]),
        (ImputeStrategy::MostFrequent, [1.0, 2.0, 3.0]),
        (ImputeStrategy::Constant, [-5.0, -5.0, -5.0]),
    ];

    for (strategy, expected) in strategies {
        let mut imputer = SimpleImputer::new()
            .with_strategy(strategy)
            .with_fill_value(-5.0);
        let transformed = imputer.fit_transform(&x).unwrap();
        for (feature, expected_value) in expected.iter().enumerate() {
            assert_close(
                imputer.statistics().unwrap()[feature],
                *expected_value,
                1e-12,
            );
        }
        assert_close(transformed[[1, 0]], expected[0], 1e-12);
        assert_close(transformed[[1, 1]], expected[1], 1e-12);
        assert_eq!(transformed[[1, 2]], 3.0);
    }
}

#[test]
fn imputer_rejects_unfitted_infinite_and_all_missing_columns() {
    assert!(SimpleImputer::new().transform(&array![[f64::NAN]]).is_err());

    let mut imputer = SimpleImputer::new();
    assert!(imputer.fit(&array![[f64::NAN], [f64::NAN]]).is_err());
    assert!(imputer.fit(&array![[f64::INFINITY]]).is_err());
    assert!(
        SimpleImputer::new()
            .with_strategy(ImputeStrategy::Constant)
            .with_fill_value(f64::NAN)
            .fit(&array![[1.0]])
            .is_err()
    );

    imputer.fit(&array![[1.0, 2.0]]).unwrap();
    assert!(imputer.transform(&array![[1.0]]).is_err());
    assert!(imputer.transform(&array![[f64::INFINITY, 2.0]]).is_err());
}

#[test]
fn label_encoder_sorts_categories_and_inverts() {
    let labels = array![
        "pear".to_string(),
        "apple".to_string(),
        "pear".to_string(),
        "plum".to_string()
    ];
    let mut encoder = LabelEncoder::new();
    let encoded = encoder.fit_transform(&labels).unwrap();

    assert_eq!(
        encoder.classes().unwrap(),
        &["apple".to_string(), "pear".to_string(), "plum".to_string()]
    );
    assert_eq!(encoded, array![1, 0, 1, 2]);
    assert_eq!(encoder.inverse_transform(&encoded).unwrap(), labels);
    assert!(encoder.transform(&array!["unknown".to_string()]).is_err());
    assert!(encoder.inverse_transform(&array![3]).is_err());
}

#[test]
fn one_hot_encoder_round_trips_and_handles_unknown_categories() {
    let values = array![
        ["blue".to_string(), "small".to_string()],
        ["red".to_string(), "large".to_string()],
        ["blue".to_string(), "large".to_string()]
    ];
    let mut encoder = OneHotEncoder::new();
    let encoded = encoder.fit_transform(&values).unwrap();

    assert_eq!(
        encoded,
        array![
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0, 0.0]
        ]
    );
    assert_eq!(encoder.inverse_transform(&encoded).unwrap(), values);
    assert!(
        encoder
            .transform(&array![["green".to_string(), "small".to_string()]])
            .is_err()
    );

    let ignoring = OneHotEncoder::new().with_handle_unknown(UnknownCategoryHandling::Ignore);
    let mut ignoring = ignoring;
    ignoring.fit(&values).unwrap();
    assert_eq!(
        ignoring
            .transform(&array![["green".to_string(), "small".to_string()]])
            .unwrap(),
        array![[0.0, 0.0, 0.0, 1.0]]
    );
    assert!(
        ignoring
            .inverse_transform(&array![[0.0, 0.0, 0.0, 1.0]])
            .is_err()
    );
}

#[test]
fn one_hot_encoder_rejects_invalid_shapes_and_non_binary_inverse_data() {
    let values = array![["a".to_string()], ["b".to_string()]];
    let mut encoder = OneHotEncoder::new();
    assert!(encoder.transform(&values).is_err());
    encoder.fit(&values).unwrap();
    assert!(
        encoder
            .transform(&array![["a".to_string(), "b".to_string()]])
            .is_err()
    );
    assert!(encoder.inverse_transform(&array![[0.5, 0.5]]).is_err());
    assert!(encoder.inverse_transform(&array![[1.0, 1.0]]).is_err());
    assert!(encoder.inverse_transform(&array![[0.0, 0.0]]).is_err());
}

#[test]
fn polynomial_features_emit_known_terms_in_order() {
    let x = array![[2.0, 3.0], [-1.0, 4.0]];
    let mut transformer = PolynomialFeatures::new().with_degree(2);
    let expanded = transformer.fit_transform(&x).unwrap();

    assert_eq!(transformer.n_input_features(), Some(2));
    assert_eq!(
        expanded,
        array![[2.0, 3.0, 4.0, 6.0, 9.0], [-1.0, 4.0, 1.0, -4.0, 16.0]]
    );

    let mut with_bias = PolynomialFeatures::new()
        .with_degree(2)
        .with_include_bias(true);
    assert_eq!(
        with_bias.fit_transform(&x).unwrap(),
        array![
            [1.0, 2.0, 3.0, 4.0, 6.0, 9.0],
            [1.0, -1.0, 4.0, 1.0, -4.0, 16.0]
        ]
    );
}

#[test]
fn polynomial_features_validate_fit_and_transform_inputs() {
    let mut zero_degree = PolynomialFeatures::new().with_degree(0);
    assert!(zero_degree.fit(&array![[1.0]]).is_err());
    assert!(PolynomialFeatures::new().transform(&array![[1.0]]).is_err());

    let mut transformer = PolynomialFeatures::new();
    transformer.fit(&array![[1.0, 2.0]]).unwrap();
    assert!(transformer.transform(&array![[1.0]]).is_err());
    assert!(transformer.transform(&array![[f64::NAN, 2.0]]).is_err());
}
