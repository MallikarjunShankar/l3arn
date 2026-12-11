use l3arn::regression::LinearRegression;
use l3arn::serialization::ModelSerialization;
use l3arn::traits::{Estimator, Predictor};
use ndarray::array;

fn main() -> l3arn::error::Result<()> {
    let x = array![[1.0], [2.0], [3.0], [4.0]];
    let y = array![3.0, 5.0, 7.0, 9.0];
    let mut model = LinearRegression::new();
    model.fit(&x, &y)?;

    let json = model.to_json()?;
    let restored = LinearRegression::from_json(&json)?;
    let predictions = restored.predict(&array![[5.0]])?;
    println!("serialized model: {json}");
    println!("prediction after loading: {}", predictions[0]);
    Ok(())
}
