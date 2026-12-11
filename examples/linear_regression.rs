use l3arn::regression::LinearRegression;
use l3arn::traits::{Estimator, Predictor};
use ndarray::array;

fn main() -> l3arn::error::Result<()> {
    let x = array![[1.0], [2.0], [3.0], [4.0]];
    let y = array![3.0, 5.0, 7.0, 9.0];

    let mut model = LinearRegression::new();
    model.fit(&x, &y)?;

    let predictions = model.predict(&array![[5.0], [6.0]])?;
    println!("coefficient: {:?}", model.coefficients().unwrap());
    println!("intercept: {:?}", model.intercept().unwrap());
    println!("predictions: {predictions:?}");
    Ok(())
}
