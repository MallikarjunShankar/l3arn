use l3arn::clustering::KMeans;
use l3arn::traits::Clusterer;
use ndarray::array;

fn main() -> l3arn::error::Result<()> {
    let x = array![[0.0], [0.2], [9.8], [10.0]];
    let mut model = KMeans::new().with_n_clusters(2).with_seed(42);

    model.fit(&x)?;
    println!("cluster labels: {:?}", model.labels()?);
    println!("centroids: {:?}", model.centroids().unwrap());
    println!("inertia: {:?}", model.inertia().unwrap());
    Ok(())
}
