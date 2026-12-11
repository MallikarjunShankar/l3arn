use l3arn::clustering::{
    AgglomerativeClustering, CovarianceType, DBSCAN, GaussianMixture, KMeans, Linkage, NOISE,
};
use l3arn::metrics::{
    Average, accuracy, adjusted_rand_score, balanced_accuracy, calinski_harabasz_score,
    confusion_matrix, davies_bouldin_score, f1_score, mean_absolute_error, mean_squared_error,
    precision, r2_score, recall, root_mean_squared_error, silhouette_score,
};
use l3arn::traits::{Clusterer, Predictor};
use ndarray::array;

fn same_partition(left: &[usize], right: &[usize]) -> bool {
    left.len() == right.len()
        && (0..left.len())
            .all(|i| (0..left.len()).all(|j| (left[i] == left[j]) == (right[i] == right[j])))
}

fn assert_close(actual: f64, expected: f64, tolerance: f64) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn kmeans_finds_two_groups_and_is_seed_reproducible() {
    let x = array![[-10.0], [-9.0], [9.0], [10.0]];
    let mut first = KMeans::new()
        .with_n_clusters(2)
        .with_n_init(3)
        .with_seed(19);
    let mut second = KMeans::new()
        .with_n_clusters(2)
        .with_n_init(3)
        .with_seed(19);
    first.fit(&x).unwrap();
    second.fit(&x).unwrap();

    assert!(same_partition(
        first.labels().unwrap().as_slice().unwrap(),
        &[0, 0, 1, 1]
    ));
    assert_eq!(first.centroids().unwrap(), second.centroids().unwrap());
    assert_eq!(first.labels().unwrap(), second.labels().unwrap());
    assert_close(first.inertia().unwrap(), 1.0, 1e-12);
    let predictions = first.predict(&array![[-9.5], [9.5]]).unwrap();
    assert_ne!(predictions[0], predictions[1]);
}

#[test]
fn dbscan_marks_outliers_as_noise_and_finds_dense_components() {
    let x = array![[0.0], [0.1], [5.0], [5.1], [20.0]];
    let mut model = DBSCAN::new().with_eps(0.2).with_min_samples(2);
    model.fit(&x).unwrap();
    let labels = model.labels().unwrap();

    assert_eq!(labels[0], labels[1]);
    assert_eq!(labels[2], labels[3]);
    assert_ne!(labels[0], labels[2]);
    assert_eq!(labels[4], NOISE);
}

#[test]
fn agglomerative_clustering_recovers_groups_for_multiple_linkages() {
    let x = array![[-10.0], [-9.0], [9.0], [10.0]];
    for linkage in [
        Linkage::Single,
        Linkage::Complete,
        Linkage::Average,
        Linkage::Ward,
    ] {
        let mut model = AgglomerativeClustering::new()
            .with_n_clusters(2)
            .with_linkage(linkage);
        model.fit(&x).unwrap();
        assert!(same_partition(
            model.labels().unwrap().as_slice().unwrap(),
            &[0, 0, 1, 1]
        ));
    }
}

#[test]
fn gaussian_mixture_fits_and_predicts_seeded_components() {
    let x = array![[-10.2], [-9.8], [-10.0], [9.8], [10.2], [10.0]];
    let mut first = GaussianMixture::new()
        .with_n_components(2)
        .with_covariance_type(CovarianceType::Diag)
        .with_reg_covar(1e-3)
        .with_max_iter(100)
        .with_seed(23);
    let mut second = GaussianMixture::new()
        .with_n_components(2)
        .with_covariance_type(CovarianceType::Diag)
        .with_reg_covar(1e-3)
        .with_max_iter(100)
        .with_seed(23);
    first.fit(&x).unwrap();
    second.fit(&x).unwrap();

    assert!(same_partition(
        first.labels().unwrap().as_slice().unwrap(),
        &[0, 0, 0, 1, 1, 1]
    ));
    assert_eq!(first.labels().unwrap(), second.labels().unwrap());
    assert_eq!(first.means().unwrap(), second.means().unwrap());
    assert_close(first.weights().unwrap().sum(), 1.0, 1e-12);
    assert_eq!(
        first.predict(&array![[-10.0], [10.0]]).unwrap(),
        array![first.labels().unwrap()[0], first.labels().unwrap()[3]]
    );
}

#[test]
fn clustering_rejects_bad_parameters_and_nonfinite_data() {
    let x = array![[0.0], [1.0]];
    assert!(KMeans::new().with_n_clusters(0).fit(&x).is_err());
    assert!(KMeans::new().with_n_clusters(3).fit(&x).is_err());
    assert!(DBSCAN::new().with_eps(0.0).fit(&x).is_err());
    assert!(DBSCAN::new().with_min_samples(0).fit(&x).is_err());
    assert!(
        AgglomerativeClustering::new()
            .with_n_clusters(0)
            .fit(&x)
            .is_err()
    );
    assert!(GaussianMixture::new().with_n_components(0).fit(&x).is_err());
    assert!(KMeans::new().fit(&array![[f64::NAN], [1.0]]).is_err());
}

#[test]
fn regression_metrics_match_known_values() {
    let actual = array![1.0, 2.0, 3.0];
    let predicted = array![1.0, 4.0, 2.0];
    assert_close(
        mean_absolute_error(&actual, &predicted).unwrap(),
        1.0,
        1e-12,
    );
    assert_close(
        mean_squared_error(&actual, &predicted).unwrap(),
        5.0 / 3.0,
        1e-12,
    );
    assert_close(
        root_mean_squared_error(&actual, &predicted).unwrap(),
        (5.0_f64 / 3.0).sqrt(),
        1e-12,
    );
    assert_close(r2_score(&actual, &predicted).unwrap(), -1.5, 1e-12);
}

#[test]
fn classification_metrics_match_known_confusion_counts() {
    let actual = array![1, 1, 2, 2];
    let predicted = array![1, 2, 2, 2];
    let (matrix, classes) = confusion_matrix(&actual, &predicted).unwrap();

    assert_eq!(classes, vec![1, 2]);
    assert_eq!(matrix, array![[1, 1], [0, 2]]);
    assert_close(accuracy(&actual, &predicted).unwrap(), 0.75, 1e-12);
    assert_close(
        precision(&actual, &predicted, Average::Binary { positive_label: 2 }).unwrap(),
        2.0 / 3.0,
        1e-12,
    );
    assert_close(
        recall(&actual, &predicted, Average::Binary { positive_label: 2 }).unwrap(),
        1.0,
        1e-12,
    );
    assert_close(
        f1_score(&actual, &predicted, Average::Binary { positive_label: 2 }).unwrap(),
        0.8,
        1e-12,
    );
    assert_close(
        precision(&actual, &predicted, Average::Macro).unwrap(),
        5.0 / 6.0,
        1e-12,
    );
    assert_close(balanced_accuracy(&actual, &predicted).unwrap(), 0.75, 1e-12);
    assert_close(
        precision(&actual, &predicted, Average::Micro).unwrap(),
        0.75,
        1e-12,
    );
    assert_close(
        recall(&actual, &predicted, Average::Weighted).unwrap(),
        0.75,
        1e-12,
    );
}

#[test]
fn clustering_metrics_match_well_separated_partition_answers() {
    let x = array![[0.0], [0.2], [10.0], [10.2]];
    let labels = array![0, 0, 1, 1];

    assert_close(silhouette_score(&x, &labels).unwrap(), 0.979998, 3e-6);
    assert_close(davies_bouldin_score(&x, &labels).unwrap(), 0.02, 1e-12);
    assert_close(calinski_harabasz_score(&x, &labels).unwrap(), 5000.0, 1e-9);
    assert_close(
        adjusted_rand_score(&labels, &array![7, 7, 3, 3]).unwrap(),
        1.0,
        1e-12,
    );
}

#[test]
fn internal_clustering_metrics_exclude_noise_but_ari_counts_it_as_a_label() {
    let x_with_noise = array![[0.0], [0.2], [10.0], [10.2], [1_000_000.0]];
    let labels_with_noise = array![0, 0, 1, 1, NOISE];
    let x_without_noise = array![[0.0], [0.2], [10.0], [10.2]];
    let labels_without_noise = array![0, 0, 1, 1];

    assert_close(
        silhouette_score(&x_with_noise, &labels_with_noise).unwrap(),
        0.979998,
        3e-6,
    );
    assert_close(
        silhouette_score(&x_without_noise, &labels_without_noise).unwrap(),
        0.979998,
        3e-6,
    );
    assert_close(
        davies_bouldin_score(&x_with_noise, &labels_with_noise).unwrap(),
        0.02,
        1e-12,
    );
    assert_close(
        davies_bouldin_score(&x_without_noise, &labels_without_noise).unwrap(),
        0.02,
        1e-12,
    );
    assert_close(
        calinski_harabasz_score(&x_with_noise, &labels_with_noise).unwrap(),
        5000.0,
        1e-9,
    );
    assert_close(
        calinski_harabasz_score(&x_without_noise, &labels_without_noise).unwrap(),
        5000.0,
        1e-9,
    );

    let actual = array![0, 0, NOISE, 1, 1];
    let predicted = array![3, 3, 3, 4, 4];
    assert_close(
        adjusted_rand_score(&actual, &predicted).unwrap(),
        6.0 / 11.0,
        1e-12,
    );
    assert_eq!(
        adjusted_rand_score(&array![0, 0, 1, 1], &array![3, 3, 4, 4]).unwrap(),
        1.0
    );
}

#[test]
fn metrics_reject_empty_mismatched_nonfinite_and_undefined_inputs() {
    assert!(mean_absolute_error(&array![], &array![]).is_err());
    assert!(mean_squared_error(&array![1.0], &array![]).is_err());
    assert!(r2_score(&array![1.0], &array![1.0, 2.0]).is_err());
    assert!(mean_absolute_error(&array![f64::NAN], &array![1.0]).is_err());
    assert!(accuracy(&array![], &array![]).is_err());
    assert!(accuracy(&array![1, 2], &array![1]).is_err());
    assert!(
        precision(
            &array![1, 2, 3],
            &array![1, 2, 3],
            Average::Binary { positive_label: 1 }
        )
        .is_err()
    );

    assert!(silhouette_score(&array![[0.0], [1.0]], &array![0, 1]).is_err());
    assert!(davies_bouldin_score(&array![[0.0], [1.0]], &array![0, 0]).is_err());
    assert!(calinski_harabasz_score(&array![[0.0], [1.0]], &array![0, 1]).is_err());
    assert!(adjusted_rand_score(&array![0], &array![0]).is_err());
}
