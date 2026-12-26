//! Hyperparameter search tests: grid/random tuning must find good
//! parameters, be deterministic for a given seed, enforce its caps,
//! and work for both classification (accuracy) and regression (RMSE).

use mm_ai_train_engine::data::Dataset;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::tune::{
    split_dataset, train_best, tune_mlp, SearchKind, TuneConfig, TuneMetric, MAX_HIDDEN, MAX_TRIALS,
};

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

#[test]
fn grid_search_finds_good_params_on_separable_data() {
    let dataset = separable_classification();
    let config = TuneConfig {
        search: SearchKind::Grid,
        lrs: vec![0.001, 0.01, 0.05],
        hidden_sizes: vec![8, 16],
        epochs_list: vec![30, 60],
        seed: 42,
        val_fraction: 0.25,
        ..TuneConfig::default()
    };
    let result = tune_mlp(&dataset, &config).unwrap();

    // Full cartesian product, every trial recorded in order.
    assert_eq!(result.trials.len(), 3 * 2 * 2);
    for (i, trial) in result.trials.iter().enumerate() {
        assert_eq!(trial.index, i);
        assert!((0.0..=1.0).contains(&trial.val_metric), "{trial:?}");
    }
    assert_eq!(result.metric, TuneMetric::ClassificationAccuracy);
    assert_eq!(result.train_size + result.val_size, dataset.len());
    assert_eq!(result.val_size, 45); // stratified: 15 of each class

    // Best is the maximum-accuracy trial and it is genuinely good.
    let max_acc = result
        .trials
        .iter()
        .map(|t| t.val_metric)
        .fold(f64::NEG_INFINITY, f64::max);
    assert_eq!(result.best_val_metric(), max_acc);
    assert!(
        result.best_val_metric() >= 0.9,
        "best val accuracy {} (trials: {:?})",
        result.best_val_metric(),
        result.trials
    );

    // train_best retrains the winner on all rows into a usable Mlp.
    let model = train_best(&dataset, &config, &result).unwrap();
    assert_eq!(model.sizes(), vec![2, result.best_params().hidden, 3]);
    let flat: Vec<f32> = dataset.inputs().iter().flatten().copied().collect();
    let acc = mm_ai_train_engine::train::accuracy(&model, &flat, dataset.labels()).unwrap();
    assert!(acc >= 0.9, "train_best full-data accuracy {acc}");
}

#[test]
fn random_search_is_deterministic_for_same_seed() {
    let dataset = separable_classification();
    let config = TuneConfig {
        search: SearchKind::Random,
        trials: 8,
        hidden_sizes: vec![8, 16, 32],
        epochs_list: vec![20, 40],
        log_uniform_lr: true,
        lr_range: Some((0.001, 0.1)),
        seed: 1234,
        val_fraction: 0.25,
        ..TuneConfig::default()
    };
    let a = tune_mlp(&dataset, &config).unwrap();
    let b = tune_mlp(&dataset, &config).unwrap();
    assert_eq!(a.trials.len(), 8);
    assert_eq!(a, b, "same seed must reproduce every trial exactly");
    assert_eq!(a.best_params(), b.best_params());

    // Log-uniform draws stay inside the requested range.
    for trial in &a.trials {
        assert!(
            (0.001..=0.1).contains(&trial.params.lr),
            "sampled lr {} outside lr_range",
            trial.params.lr
        );
        assert!(config.hidden_sizes.contains(&trial.params.hidden));
        assert!(config.epochs_list.contains(&trial.params.epochs));
    }
    assert!(a.best_val_metric() >= 0.85, "best {}", a.best_val_metric());

    // A different seed samples a different search.
    let other = TuneConfig {
        seed: 999,
        ..config.clone()
    };
    let c = tune_mlp(&dataset, &other).unwrap();
    assert_ne!(
        a.trials.iter().map(|t| t.params).collect::<Vec<_>>(),
        c.trials.iter().map(|t| t.params).collect::<Vec<_>>()
    );
}

#[test]
fn caps_and_bad_configs_are_clear_errors() {
    let dataset = separable_classification();
    let base = TuneConfig::default();

    // Random trials above the cap.
    let cfg = TuneConfig {
        search: SearchKind::Random,
        trials: MAX_TRIALS + 1,
        ..base.clone()
    };
    let err = tune_mlp(&dataset, &cfg).unwrap_err().to_string();
    assert!(err.contains(&MAX_TRIALS.to_string()), "{err}");

    // Zero random trials.
    let cfg = TuneConfig {
        search: SearchKind::Random,
        trials: 0,
        ..base.clone()
    };
    assert!(tune_mlp(&dataset, &cfg).is_err());

    // Grid product above the cap (15 x 15 = 225 > 200).
    let cfg = TuneConfig {
        search: SearchKind::Grid,
        lrs: (1..=15).map(|i| i as f32 * 0.001).collect(),
        hidden_sizes: (1..=15).map(|i| i * 4).collect(),
        epochs_list: vec![10],
        ..base.clone()
    };
    let err = tune_mlp(&dataset, &cfg).unwrap_err().to_string();
    assert!(err.contains("grid"), "{err}");

    // Hidden size above the cap, and zero.
    for hidden in [MAX_HIDDEN + 1, 0] {
        let cfg = TuneConfig {
            hidden_sizes: vec![hidden],
            ..base.clone()
        };
        let err = tune_mlp(&dataset, &cfg).unwrap_err().to_string();
        assert!(err.contains("hidden"), "{err}");
    }

    // Bad learning rates / epochs / empty lists / val_fraction.
    for cfg in [
        TuneConfig {
            lrs: vec![0.0],
            ..base.clone()
        },
        TuneConfig {
            lrs: vec![f32::NAN],
            ..base.clone()
        },
        TuneConfig {
            lrs: vec![2.0],
            ..base.clone()
        },
        TuneConfig {
            epochs_list: vec![0],
            ..base.clone()
        },
        TuneConfig {
            lrs: vec![],
            ..base.clone()
        },
        TuneConfig {
            val_fraction: 0.0,
            ..base.clone()
        },
        TuneConfig {
            val_fraction: 1.0,
            ..base.clone()
        },
        TuneConfig {
            batch_size: 0,
            ..base.clone()
        },
        // Log-uniform with a single lr and no range cannot span.
        TuneConfig {
            search: SearchKind::Random,
            trials: 4,
            lrs: vec![0.01],
            log_uniform_lr: true,
            lr_range: None,
            ..base.clone()
        },
        // Inverted lr_range.
        TuneConfig {
            search: SearchKind::Random,
            trials: 4,
            log_uniform_lr: true,
            lr_range: Some((0.1, 0.001)),
            ..base.clone()
        },
    ] {
        assert!(tune_mlp(&dataset, &cfg).is_err(), "config {cfg:?}");
    }
}

#[test]
fn regression_search_minimizes_val_rmse() {
    let dataset = linear_regression();
    let config = TuneConfig {
        search: SearchKind::Grid,
        lrs: vec![0.005, 0.02],
        hidden_sizes: vec![8, 16],
        epochs_list: vec![60],
        seed: 5,
        val_fraction: 0.2,
        ..TuneConfig::default()
    };
    let result = tune_mlp(&dataset, &config).unwrap();
    assert_eq!(result.metric, TuneMetric::RegressionRmse);
    assert_eq!(result.trials.len(), 4);
    assert_eq!(result.train_size + result.val_size, dataset.len());

    // Best is the minimum-RMSE trial and it fits the linear target.
    let min_rmse = result
        .trials
        .iter()
        .map(|t| t.val_metric)
        .fold(f64::INFINITY, f64::min);
    assert_eq!(result.best_val_metric(), min_rmse);
    assert!(
        result.best_val_metric() < 0.5,
        "best val RMSE {} (trials: {:?})",
        result.best_val_metric(),
        result.trials
    );

    let model = train_best(&dataset, &config, &result).unwrap();
    assert_eq!(model.sizes(), vec![2, result.best_params().hidden, 1]);
    // 2*1 - 3*0.5 + 1 = 1.5
    let pred = model.predict(&[1.0, 0.5], 1).unwrap();
    assert!((pred[0] - 1.5).abs() < 0.5, "prediction {pred:?}");
}

#[test]
fn split_is_stratified_and_deterministic() {
    let dataset = separable_classification();
    let (train_a, val_a) = split_dataset(&dataset, 0.25, 42).unwrap();
    let (train_b, val_b) = split_dataset(&dataset, 0.25, 42).unwrap();
    assert_eq!(train_a.inputs(), train_b.inputs());
    assert_eq!(val_a.inputs(), val_b.inputs());
    assert_eq!(train_a.len() + val_a.len(), dataset.len());

    // Every class is represented on both sides in proportion.
    for class in 0..3 {
        let in_val = val_a.labels().iter().filter(|&&l| l == class).count();
        let in_train = train_a.labels().iter().filter(|&&l| l == class).count();
        assert_eq!(in_val, 15, "class {class} val count");
        assert_eq!(in_train, 45, "class {class} train count");
    }

    // Regression split: sizes only, still deterministic and complete.
    let reg = linear_regression();
    let (train, val) = split_dataset(&reg, 0.2, 5).unwrap();
    assert_eq!(val.len(), 40);
    assert_eq!(train.len(), 160);
    assert!(split_dataset(&reg, 0.0, 5).is_err());
    assert!(split_dataset(&reg, 1.5, 5).is_err());
}
