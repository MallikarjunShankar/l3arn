use l3arn::regression::{LassoRegression, LinearRegression, PolynomialRegression, RidgeRegression};
use l3arn::traits::{Estimator, Predictor};
use ndarray::array;

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn linear_regression_recovers_coefficients_and_predicts() {
    let x = array![[0.0], [1.0], [2.0], [3.0]];
    let y = array![1.0, 3.0, 5.0, 7.0];
    let mut model = LinearRegression::new();
    assert!(model.predict(&x).is_err());
    model.fit(&x, &y).unwrap();

    assert_close(model.coefficients().unwrap()[0], 2.0, 1e-12);
    assert_close(model.intercept().unwrap(), 1.0, 1e-12);
    assert_eq!(
        model.predict(&array![[4.0], [-1.0]]).unwrap(),
        array![9.0, -1.0]
    );
}

#[test]
fn linear_regression_without_intercept_recovers_origin_model() {
    let x = array![[1.0], [2.0], [3.0]];
    let y = array![2.0, 4.0, 6.0];
    let mut model = LinearRegression::new().with_fit_intercept(false);
    model.fit(&x, &y).unwrap();

    assert_close(model.coefficients().unwrap()[0], 2.0, 1e-12);
    assert_eq!(model.intercept(), Some(0.0));
}

#[test]
fn polynomial_regression_fits_quadratic_data() {
    let x = array![[-2.0], [-1.0], [0.0], [1.0], [2.0]];
    let y = x.column(0).mapv(|v| v * v + 2.0 * v + 3.0);
    let mut model = PolynomialRegression::new().with_degree(2);
    model.fit(&x, &y).unwrap();

    assert_close(model.coefficients().unwrap()[0], 2.0, 1e-10);
    assert_close(model.coefficients().unwrap()[1], 1.0, 1e-10);
    assert_close(model.intercept().unwrap(), 3.0, 1e-10);
    assert_close(model.predict(&array![[3.0]]).unwrap()[0], 18.0, 1e-10);
}

#[test]
fn ridge_regression_shrinks_coefficients_and_zero_alpha_matches_ols() {
    let x = array![[-1.0], [0.0], [1.0]];
    let y = array![-2.0, 0.0, 2.0];

    let mut ridge = RidgeRegression::new().with_alpha(2.0);
    ridge.fit(&x, &y).unwrap();
    assert_close(ridge.coefficients().unwrap()[0], 1.0, 1e-12);
    assert_close(ridge.intercept().unwrap(), 0.0, 1e-12);

    let mut ridge_zero = RidgeRegression::new().with_alpha(0.0);
    ridge_zero.fit(&x, &y).unwrap();
    assert_close(ridge_zero.coefficients().unwrap()[0], 2.0, 1e-12);
}

#[test]
fn lasso_regression_recovers_zero_and_regularized_solutions() {
    let x = array![[-1.0], [0.0], [1.0]];
    let y = array![-2.0, 0.0, 2.0];

    let mut unregularized = LassoRegression::new().with_alpha(0.0);
    unregularized.fit(&x, &y).unwrap();
    assert_close(unregularized.coefficients().unwrap()[0], 2.0, 1e-10);
    assert!(unregularized.n_iter().unwrap() > 0);

    let mut regularized = LassoRegression::new().with_alpha(1.0);
    regularized.fit(&x, &y).unwrap();
    assert_close(regularized.coefficients().unwrap()[0], 0.5, 1e-10);
    assert_close(regularized.intercept().unwrap(), 0.0, 1e-12);
}

#[test]
fn regression_estimators_reject_invalid_shapes_nonfinite_data_and_parameters() {
    let x = array![[1.0], [2.0]];
    let y = array![1.0, 2.0];

    let mut linear = LinearRegression::new();
    assert!(linear.fit(&x, &array![1.0]).is_err());
    assert!(linear.fit(&array![[f64::NAN], [2.0]], &y).is_err());
    linear.fit(&x, &y).unwrap();
    assert!(linear.predict(&array![[1.0, 2.0]]).is_err());
    assert!(linear.predict(&array![[f64::INFINITY]]).is_err());

    assert!(
        PolynomialRegression::new()
            .with_degree(0)
            .fit(&x, &y)
            .is_err()
    );
    assert!(RidgeRegression::new().with_alpha(-1.0).fit(&x, &y).is_err());
    assert!(LassoRegression::new().with_max_iter(0).fit(&x, &y).is_err());
    assert!(LassoRegression::new().with_tol(0.0).fit(&x, &y).is_err());
}
