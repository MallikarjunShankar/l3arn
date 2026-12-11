use l3arn::preprocessing::StandardScaler;
use l3arn::traits::Transformer;
use ndarray::array;

fn main() -> l3arn::error::Result<()> {
    let x = array![[1.0, 10.0], [3.0, 20.0], [5.0, 30.0]];
    let mut scaler = StandardScaler::new();

    let scaled = scaler.fit_transform(&x)?;
    let restored = scaler.inverse_transform(&scaled)?;
    println!("scaled features:\n{scaled:?}");
    println!("restored features:\n{restored:?}");
    Ok(())
}
