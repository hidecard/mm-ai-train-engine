//! Cross-validation tests: fold assignments must cover every sample
//! exactly once, stratify classification folds, and be deterministic;
//! scores must be honest (high accuracy on separable data, regression
//! MAE well under a mean baseline); bad configs and impossible
//! stratifications must be clear errors, not silent skew.

use mm_ai_train_engine::cv::{
    cross_validate, fold_assignments, CvConfig, CvMetric, MAX_CV_WORK, MAX_FOLDS,
};
use mm_ai_train_engine::data::Dataset;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::tune::{MAX_BATCH_SIZE, MAX_EPOCHS, MAX_HIDDEN};

/// Three well-separated Gaussian blobs, 60 rows per class.
fn separable_classification() -> Dataset {
    let centers = [(-2.0, -2.0), (2.0, -1.0), (0.0, 2.5)];
    let mut rng = Rng::new(2026);
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for (class, &(cx, cy)) in centers.iter().enumerate() {
        for _ in 0..60 {
            inputs.push(vec![rng.normal_with(cx, 0.6), rng.normal_with(cy, 0.6)]);
            labels.push(class);
        }
    }
    Dataset::classification(inputs, labels).unwrap()
}

/// y = 2*x0 - 3*x1 + 1 with small noise.
fn linear_regression() -> Dataset {
    let mut rng = Rng::new(7);
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    for _ in 0..200 {
        let x0 = rng.uniform(-2.0, 2.0);
        let x1 = rng.uniform(-2.0, 2.0);
        inputs.push(vec![x0, x1]);
        targets.push(vec![2.0 * x0 - 3.0 * x1 + 1.0 + rng.normal_with(0.0, 0.05)]);
    }
    Dataset::regression(inputs, targets).unwrap()
}

fn fold_sizes(assignments: &[usize], folds: usize) -> Vec<usize> {
    (0..folds)
        .map(|f| assignments.iter().filter(|&&a| a == f).count())
        .collect()
}

#[test]
fn assignments_cover_every_sample_exactly_once() {
    for dataset in [separable_classification(), linear_regression()] {
        let assignments = fold_assignments(&dataset, 5, 42, true).unwrap();
        assert_eq!(assignments.len(), dataset.len());
        assert!(assignments.iter().all(|&a| a < 5));

        // Validation folds are disjoint and their union is every row:
        // each sample is held out in exactly one fold.
        let sizes = fold_sizes(&assignments, 5);
        assert_eq!(sizes.iter().sum::<usize>(), dataset.len());
        assert!(sizes.iter().all(|&s| s > 0), "sizes {sizes:?}");
        let mut seen = vec![0usize; dataset.len()];
        for fold in 0..5 {
            for (row, &a) in assignments.iter().enumerate() {
                if a == fold {
                    seen[row] += 1;
                }
            }
        }
        assert!(seen.iter().all(|&c| c == 1), "each row validated once");

        // Fold sizes differ by at most one (both kinds).
        let (min, max) = (*sizes.iter().min().unwrap(), *sizes.iter().max().unwrap());
        assert!(max - min <= 1, "sizes {sizes:?}");
    }
}

#[test]
fn classification_assignments_are_stratified() {
    // Imbalanced classes that divide evenly: exact per-fold counts.
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for (class, count) in [(0usize, 30usize), (1, 20), (2, 10)] {
        for i in 0..count {
            inputs.push(vec![class as f32, i as f32]);
            labels.push(class);
        }
    }
    let dataset = Dataset::classification(inputs, labels).unwrap();
    for shuffle in [true, false] {
        let assignments = fold_assignments(&dataset, 5, 42, shuffle).unwrap();
        for fold in 0..5 {
            for (class, want) in [(0usize, 6usize), (1, 4), (2, 2)] {
                let got = assignments
                    .iter()
                    .zip(dataset.labels())
                    .filter(|(&a, &l)| a == fold && l == class)
                    .count();
                assert_eq!(got, want, "fold {fold} class {class} shuffle {shuffle}");
            }
        }
    }

    // Uneven class sizes: per-class fold counts and total fold sizes
    // each differ by at most one (remainders must not pile onto the
    // first folds).
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for class in 0..3usize {
        for i in 0..7 {
            inputs.push(vec![class as f32, i as f32]);
            labels.push(class);
        }
    }
    let dataset = Dataset::classification(inputs, labels).unwrap();
    let assignments = fold_assignments(&dataset, 5, 42, true).unwrap();
    let sizes = fold_sizes(&assignments, 5);
    assert!(
        sizes.iter().max().unwrap() - sizes.iter().min().unwrap() <= 1,
        "sizes {sizes:?}"
    );
    for class in 0..3usize {
        let counts: Vec<usize> = (0..5)
            .map(|fold| {
                assignments
                    .iter()
                    .zip(dataset.labels())
                    .filter(|(&a, &l)| a == fold && l == class)
                    .count()
            })
            .collect();
        assert_eq!(counts.iter().sum::<usize>(), 7);
        assert!(
            counts.iter().max().unwrap() - counts.iter().min().unwrap() <= 1,
            "class {class} counts {counts:?}"
        );
        assert!(
            counts.iter().all(|&c| c >= 1),
            "every fold sees class {class}"
        );
    }
}

#[test]
fn regression_assignments_shuffled_or_contiguous() {
    let dataset = linear_regression(); // 200 rows

    // Unshuffled: contiguous blocks in original order.
    let assignments = fold_assignments(&dataset, 5, 42, false).unwrap();
    assert_eq!(fold_sizes(&assignments, 5), vec![40, 40, 40, 40, 40]);
    for (row, &a) in assignments.iter().enumerate() {
        assert_eq!(a, row / 40, "row {row}");
    }
    // Uneven length: first folds one larger.
    let small = Dataset::regression(
        (0..11).map(|i| vec![i as f32]).collect(),
        (0..11).map(|i| vec![i as f32]).collect(),
    )
    .unwrap();
    let assignments = fold_assignments(&small, 5, 42, false).unwrap();
    assert_eq!(fold_sizes(&assignments, 5), vec![3, 2, 2, 2, 2]);

    // Shuffled: deterministic per seed, different across seeds, and
    // not the contiguous assignment.
    let a = fold_assignments(&dataset, 5, 42, true).unwrap();
    let b = fold_assignments(&dataset, 5, 42, true).unwrap();
    assert_eq!(a, b);
    let c = fold_assignments(&dataset, 5, 43, true).unwrap();
    assert_ne!(a, c);
    assert_ne!(a, fold_assignments(&dataset, 5, 42, false).unwrap());
}

#[test]
fn separable_classification_cv_accuracy_is_high() {
    let dataset = separable_classification(); // 180 rows, 3 classes
    let config = CvConfig {
        folds: 5,
        hidden: 16,
        lr: 0.01,
        epochs: 60,
        batch_size: 16,
        seed: 42,
        shuffle: true,
    };
    let result = cross_validate(&dataset, &config).unwrap();

    assert_eq!(result.metric, CvMetric::ClassificationAccuracy);
    assert!(result.is_classification());
    assert_eq!(result.folds.len(), 5);
    assert_eq!(result.assignments.len(), dataset.len());
    assert_eq!(
        result.assignments,
        fold_assignments(&dataset, 5, 42, true).unwrap(),
        "result assignments are the ones that were run"
    );
    let mut val_total = 0;
    for (i, fold) in result.folds.iter().enumerate() {
        assert_eq!(fold.fold, i);
        assert_eq!(fold.train_len + fold.val_len, dataset.len());
        assert_eq!(fold.val_len, 36, "stratified: 12 of each class");
        val_total += fold.val_len;
        let acc = fold.accuracy.expect("classification accuracy");
        assert!((0.0..=1.0).contains(&acc), "{fold:?}");
        assert!(fold.mae.is_none() && fold.rmse.is_none());
        assert!(fold.loss.is_finite() && fold.loss >= 0.0, "{fold:?}");
        assert!(fold.train_loss.is_finite(), "{fold:?}");
    }
    assert_eq!(val_total, dataset.len(), "every sample validated once");

    assert!(
        result.primary_mean >= 0.9,
        "mean CV accuracy {} (folds: {:?})",
        result.primary_mean,
        result.folds
    );
    assert_eq!(result.mean_accuracy, Some(result.primary_mean));
    assert_eq!(result.std_accuracy, Some(result.primary_std));
    assert!(result.primary_std >= 0.0 && result.primary_std <= 0.5);
    assert!(result.mean_mae.is_none() && result.mean_rmse.is_none());
    assert!(result.mean_loss.is_finite() && result.std_loss >= 0.0);
}

#[test]
fn regression_cv_mae_beats_mean_baseline() {
    let dataset = linear_regression();
    // Baseline: always predict the global target mean.
    let mean = dataset.targets().iter().flatten().sum::<f32>() as f64 / dataset.len() as f64;
    let baseline_mae = dataset
        .targets()
        .iter()
        .flatten()
        .map(|&y| (y as f64 - mean).abs())
        .sum::<f64>()
        / dataset.len() as f64;

    let config = CvConfig {
        folds: 5,
        hidden: 16,
        lr: 0.01,
        epochs: 80,
        batch_size: 16,
        seed: 5,
        shuffle: true,
    };
    let result = cross_validate(&dataset, &config).unwrap();

    assert_eq!(result.metric, CvMetric::RegressionRmse);
    assert!(!result.is_classification());
    assert_eq!(result.folds.len(), 5);
    for fold in &result.folds {
        assert_eq!(fold.train_len + fold.val_len, dataset.len());
        assert_eq!(fold.val_len, 40);
        assert!(fold.accuracy.is_none());
        let mae = fold.mae.expect("regression mae");
        let rmse = fold.rmse.expect("regression rmse");
        assert!(mae.is_finite() && mae >= 0.0, "{fold:?}");
        assert!(rmse >= mae, "rmse >= mae always: {fold:?}");
        // Validation loss is MSE, i.e. rmse^2.
        assert!((fold.loss - rmse * rmse).abs() < 1e-9, "{fold:?}");
    }

    let mean_mae = result.mean_mae.expect("mean mae");
    assert!(
        mean_mae < 0.35 * baseline_mae,
        "CV MAE {mean_mae} vs mean-baseline MAE {baseline_mae}"
    );
    assert!(mean_mae < 1.0, "CV MAE {mean_mae}");
    assert_eq!(result.mean_rmse, Some(result.primary_mean));
    assert_eq!(result.std_rmse, Some(result.primary_std));
    assert!(result.mean_accuracy.is_none() && result.std_accuracy.is_none());
    assert!(result.primary_std >= 0.0);
}

#[test]
fn cross_validate_is_deterministic_for_same_seed() {
    let dataset = separable_classification();
    let config = CvConfig {
        folds: 3,
        hidden: 8,
        epochs: 20,
        batch_size: 16,
        seed: 1234,
        ..CvConfig::default()
    };
    let a = cross_validate(&dataset, &config).unwrap();
    let b = cross_validate(&dataset, &config).unwrap();
    assert_eq!(a, b, "same seed must reproduce every fold exactly");

    // Unshuffled regression CV also runs and is deterministic.
    let reg = linear_regression();
    let config = CvConfig {
        folds: 4,
        hidden: 8,
        epochs: 20,
        batch_size: 16,
        seed: 9,
        shuffle: false,
        ..CvConfig::default()
    };
    let a = cross_validate(&reg, &config).unwrap();
    let b = cross_validate(&reg, &config).unwrap();
    assert_eq!(a, b);
    assert_eq!(fold_sizes(&a.assignments, 4), vec![50, 50, 50, 50]);
}

#[test]
fn multi_target_regression_cv() {
    // Two targets; MAE/RMSE aggregate over all target values.
    let mut rng = Rng::new(11);
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    for _ in 0..120 {
        let x = rng.uniform(-1.0, 1.0);
        inputs.push(vec![x]);
        targets.push(vec![2.0 * x + 1.0, -x]);
    }
    let dataset = Dataset::regression(inputs, targets).unwrap();
    let config = CvConfig {
        folds: 3,
        hidden: 8,
        epochs: 60,
        batch_size: 16,
        seed: 3,
        ..CvConfig::default()
    };
    let result = cross_validate(&dataset, &config).unwrap();
    assert_eq!(result.folds.len(), 3);
    let mean_mae = result.mean_mae.unwrap();
    assert!(mean_mae < 0.3, "multi-target CV MAE {mean_mae}");
}

#[test]
fn invalid_configs_are_clear_errors() {
    let dataset = separable_classification();
    let base = CvConfig::default();
    assert_eq!(base.folds, 5);
    base.validate().unwrap();

    for (config, needle) in [
        (CvConfig { folds: 0, ..base }, "folds"),
        (CvConfig { folds: 1, ..base }, "folds"),
        (
            CvConfig {
                folds: MAX_FOLDS + 1,
                ..base
            },
            "folds",
        ),
        (CvConfig { hidden: 0, ..base }, "hidden"),
        (
            CvConfig {
                hidden: MAX_HIDDEN + 1,
                ..base
            },
            "hidden",
        ),
        (CvConfig { lr: 0.0, ..base }, "learning rate"),
        (CvConfig { lr: -0.1, ..base }, "learning rate"),
        (
            CvConfig {
                lr: f32::NAN,
                ..base
            },
            "learning rate",
        ),
        (CvConfig { lr: 2.0, ..base }, "learning rate"),
        (CvConfig { epochs: 0, ..base }, "epochs"),
        (
            CvConfig {
                epochs: MAX_EPOCHS + 1,
                ..base
            },
            "epochs",
        ),
        (
            CvConfig {
                batch_size: 0,
                ..base
            },
            "batch_size",
        ),
        (
            CvConfig {
                batch_size: MAX_BATCH_SIZE + 1,
                ..base
            },
            "batch_size",
        ),
    ] {
        let err = config.validate().unwrap_err().to_string();
        assert!(err.contains(needle), "{err}");
        assert!(cross_validate(&dataset, &config).is_err(), "{config:?}");
    }
}

#[test]
fn impossible_datasets_are_clear_errors() {
    // More folds than samples.
    let small = Dataset::regression(
        (0..4).map(|i| vec![i as f32]).collect(),
        (0..4).map(|i| vec![i as f32]).collect(),
    )
    .unwrap();
    let err = fold_assignments(&small, 5, 42, true)
        .unwrap_err()
        .to_string();
    assert!(err.contains("folds") && err.contains("samples"), "{err}");
    assert!(cross_validate(&small, &CvConfig::default()).is_err());

    // A class with fewer rows than folds cannot stratify.
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for i in 0..20 {
        inputs.push(vec![0.0, i as f32]);
        labels.push(0usize);
    }
    for i in 0..3 {
        inputs.push(vec![1.0, i as f32]);
        labels.push(1usize);
    }
    let dataset = Dataset::classification(inputs, labels).unwrap();
    let err = fold_assignments(&dataset, 5, 42, true)
        .unwrap_err()
        .to_string();
    assert!(err.contains("class 1") && err.contains("3"), "{err}");
    assert!(cross_validate(&dataset, &CvConfig::default()).is_err());
    // ...but 3 folds works for that dataset.
    assert!(fold_assignments(&dataset, 3, 42, true).is_ok());

    // Single class, and a gap in the label ids.
    let one_class =
        Dataset::classification((0..10).map(|i| vec![i as f32]).collect(), vec![0usize; 10])
            .unwrap();
    let err = fold_assignments(&one_class, 2, 42, true)
        .unwrap_err()
        .to_string();
    assert!(err.contains("at least 2 classes"), "{err}");
    let gap = Dataset::classification(
        (0..20).map(|i| vec![i as f32]).collect(),
        (0..20).map(|i| if i < 10 { 0 } else { 2 }).collect(),
    )
    .unwrap();
    let err = fold_assignments(&gap, 2, 42, true).unwrap_err().to_string();
    assert!(err.contains("class 1") && err.contains("no rows"), "{err}");

    // Non-finite values are rejected before any training.
    let nan_inputs =
        Dataset::regression(vec![vec![f32::NAN], vec![1.0]], vec![vec![0.0], vec![1.0]]).unwrap();
    let config = CvConfig {
        folds: 2,
        epochs: 1,
        ..CvConfig::default()
    };
    let err = cross_validate(&nan_inputs, &config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("non-finite"), "{err}");
}

#[test]
fn work_budget_is_enforced_before_training() {
    // 500 rows x 5 folds x 10,000 epochs = 25M > MAX_CV_WORK.
    let dataset = Dataset::regression(
        (0..500).map(|i| vec![i as f32 / 500.0]).collect(),
        (0..500).map(|i| vec![i as f32 / 250.0]).collect(),
    )
    .unwrap();
    assert!(5 * MAX_EPOCHS as u64 * 500 > MAX_CV_WORK);
    let config = CvConfig {
        folds: 5,
        epochs: MAX_EPOCHS,
        ..CvConfig::default()
    };
    let err = cross_validate(&dataset, &config).unwrap_err().to_string();
    assert!(err.contains("work budget"), "{err}");
    assert!(err.contains(&MAX_CV_WORK.to_string()), "{err}");
}
