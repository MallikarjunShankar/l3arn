use l3arn::classification::LogisticRegression;
use l3arn::traits::{Estimator, Predictor};
use ndarray::array;

fn main() -> l3arn::error::Result<()> {
    let x = array![[-3.0], [-2.0], [-1.0], [1.0], [2.0], [3.0]];
    let y = array![0, 0, 0, 1, 1, 1];

    let mut model = LogisticRegression::new()
        .with_learning_rate(0.1)
        .with_max_iter(2000);
    model.fit(&x, &y)?;

    let predictions = model.predict(&array![[-2.5], [2.5]])?;
    println!("classes: {:?}", model.classes().unwrap());
    println!("predictions: {predictions:?}");
    Ok(())
}
