use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use l3arn::data::{Dataset, load_csv};
use ndarray::{Array1, Array2, array};

static NEXT_FILE: AtomicUsize = AtomicUsize::new(0);

fn write_csv(contents: &str) -> PathBuf {
    let id = NEXT_FILE.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!("l3arn-core-{}-{id}.csv", std::process::id()));
    fs::write(&path, contents).unwrap();
    path
}

#[test]
fn dataset_constructs_and_exposes_parts() {
    let dataset = Dataset::new(array![[1.0, 2.0], [3.0, 4.0]], array![10, 20]).unwrap();

    assert_eq!(dataset.n_samples(), 2);
    assert_eq!(dataset.n_features(), 2);
    assert_eq!(dataset.x(), &array![[1.0, 2.0], [3.0, 4.0]]);
    assert_eq!(dataset.y(), &array![10, 20]);

    let (x, y) = dataset.into_parts();
    assert_eq!(x, array![[1.0, 2.0], [3.0, 4.0]]);
    assert_eq!(y, array![10, 20]);
}

#[test]
fn dataset_rejects_empty_shapes_and_mismatched_targets() {
    assert!(Dataset::new(Array2::<f64>::zeros((0, 2)), Array1::<usize>::zeros(0)).is_err());
    assert!(Dataset::new(Array2::<f64>::zeros((2, 0)), array![1, 2]).is_err());
    assert!(Dataset::new(array![[1.0], [2.0]], array![1]).is_err());
}

#[test]
fn split_is_reproducible_and_preserves_every_sample() {
    let x = Array2::from_shape_fn((7, 2), |(row, col)| (row * 10 + col) as f64);
    let y = array![0, 1, 2, 3, 4, 5, 6];
    let dataset = Dataset::new(x, y).unwrap();

    let (train_a, test_a) = dataset.train_test_split(0.3, true, Some(41)).unwrap();
    let (train_b, test_b) = dataset.train_test_split(0.3, true, Some(41)).unwrap();
    assert_eq!(train_a.x(), train_b.x());
    assert_eq!(train_a.y(), train_b.y());
    assert_eq!(test_a.x(), test_b.x());
    assert_eq!(test_a.y(), test_b.y());
    assert_eq!(train_a.n_samples(), 4);
    assert_eq!(test_a.n_samples(), 3);

    let mut all_targets: Vec<_> = train_a
        .y()
        .iter()
        .chain(test_a.y().iter())
        .copied()
        .collect();
    all_targets.sort_unstable();
    assert_eq!(all_targets, (0..7).collect::<Vec<_>>());

    let (ordered_train, ordered_test) = dataset.train_test_split(0.3, false, None).unwrap();
    assert_eq!(ordered_train.y(), &array![0, 1, 2, 3]);
    assert_eq!(ordered_test.y(), &array![4, 5, 6]);
}

#[test]
fn split_rejects_invalid_fractions_and_single_sample_datasets() {
    let dataset = Dataset::new(array![[1.0], [2.0]], array![0, 1]).unwrap();
    for fraction in [0.0, 1.0, -0.1, f64::NAN, f64::INFINITY] {
        assert!(dataset.train_test_split(fraction, false, None).is_err());
    }

    let single = Dataset::new(array![[1.0]], array![0]).unwrap();
    assert!(single.train_test_split(0.5, false, None).is_err());
}

#[test]
fn feature_selection_preserves_targets_and_validates_indices() {
    let dataset = Dataset::new(array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], array![7, 8]).unwrap();
    let selected = dataset.select_features(&[2, 0]).unwrap();
    assert_eq!(selected.x(), &array![[3.0, 1.0], [6.0, 4.0]]);
    assert_eq!(selected.y(), &array![7, 8]);

    assert!(dataset.select_features(&[]).is_err());
    assert!(dataset.select_features(&[3]).is_err());
    assert!(dataset.select_features(&[1, 1]).is_err());
}

#[test]
fn csv_loader_reads_target_features_and_missing_feature_values() {
    let path = write_csv("left,target,right\n1,10,2.5\n,20,4\n3,30,\n");
    let (dataset, names) = load_csv::<i32>(&path, "target").unwrap();
    fs::remove_file(path).unwrap();

    assert_eq!(names, vec!["left".to_string(), "right".to_string()]);
    assert_eq!(dataset.x().nrows(), 3);
    assert_eq!(dataset.y(), &array![10, 20, 30]);
    assert_eq!(dataset.x()[[0, 0]], 1.0);
    assert!(dataset.x()[[1, 0]].is_nan());
    assert_eq!(dataset.x()[[1, 1]], 4.0);
    assert!(dataset.x()[[2, 1]].is_nan());
}

#[test]
fn csv_loader_reports_invalid_target_feature_and_missing_target_column() {
    let cases = [
        ("feature,target\n1,nope\n", "target"),
        ("feature,target\nbad,1\n", "target"),
        ("feature,other\n1,2\n", "target"),
        ("feature,target\n1,\n", "target"),
    ];
    for (contents, target) in cases {
        let path = write_csv(contents);
        assert!(load_csv::<i32>(&path, target).is_err(), "{contents}");
        fs::remove_file(path).unwrap();
    }
}

#[test]
fn csv_loader_rejects_records_with_wrong_field_counts() {
    let path = write_csv("a,b,target\n1,2,3\n4,5\n");
    assert!(load_csv::<i32>(&path, "target").is_err());
    fs::remove_file(path).unwrap();
}
