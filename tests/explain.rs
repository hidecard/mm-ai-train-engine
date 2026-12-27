//! Permutation-importance tests: on synthetic data where exactly one
//! feature drives the label/target, that feature must rank first with
//! a large importance while noise/constant features score ~0; runs
//! must be deterministic per seed; caps and shape mismatches must be
//! clear errors.
//!

use mm_ai_train_engine::checkpoint::ModelFile;
use mm_ai_train_engine::data::{DataLoader, Dataset};
use mm_ai_train_engine::ensemble::EnsembleModel;
use mm_ai_train_engine::explain::{
    permutation_importance_ensemble, permutation_importance_mlp, permutation_importance_model_file,
    permutation_importance_with_predictor, ExplainConfig, ExplainMetric, MAX_EXPLAIN_WORK,
    MAX_REPEATS,
};
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::optim::AdamW;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::train::train_epoch_classification;

/// Label is `x0 > 0`; `x1`/`x2` are independent noise.
fn signal_classification(rows: usize, seed: u64) -> Dataset {
    let mut rng = Rng::new(seed);
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for _ in 0..rows {
        // Keep |x0| away from the boundary so a trained model can be
        // near-perfect and the baseline is not the limiting factor.
        let magnitude = rng.uniform(0.4, 2.0);
        let x0 = if rng.next_f32() < 0.5 {
            -magnitude
        } else {
            magnitude
        };
        inputs.push(vec![x0, rng.uniform(-2.0, 2.0), rng.uniform(-2.0, 2.0)]);
        labels.push(usize::from(x0 > 0.0));
    }
    Dataset::classification(inputs, labels).unwrap()
}

/// `y = 3*x0 + small noise`; `x1` is noise, `x2` is constant.
fn signal_regression(rows: usize, seed: u64) -> Dataset {
    let mut rng = Rng::new(seed);
    let mut inputs = Vec::new();
    let mut targets = Vec::new();
    for _ in 0..rows {
        let x0 = rng.uniform(-2.0, 2.0);
        inputs.push(vec![x0, rng.uniform(-2.0, 2.0), 1.5]);
        targets.push(vec![3.0 * x0 + rng.normal_with(0.0, 0.05)]);
    }
    Dataset::regression(inputs, targets).unwrap()
}

/// Hand-weighted `[in, out]` MLP: `weights[i]` is feature i's row of
/// the `[in, out]` weight matrix, biases zero.
fn linear_mlp(weights: &[&[f32]]) -> Mlp {
    let input_dim = weights.len();
    let output_dim = weights[0].len();
    let mut model = Mlp::new(&[input_dim, output_dim], Activation::Relu, &mut Rng::new(0)).unwrap();
    let params = model.params_mut();
    assert_eq!(params[0].shape, vec![input_dim, output_dim]);
    for (i, row) in weights.iter().enumerate() {
        params[0].data[i * output_dim..(i + 1) * output_dim].copy_from_slice(row);
    }
    params[1].data.iter_mut().for_each(|b| *b = 0.0);
    model
}

/// Classification ModelFile whose logits are `[-2*s, 2*s]` for the
/// standardized first feature `s`; second feature is ignored.
fn signal_model_file(mean: Vec<f32>, std: Vec<f32>) -> ModelFile {
    let mlp = linear_mlp(&[&[-2.0, 2.0], &[0.0, 0.0]]);
    ModelFile {
        sizes: vec![2, 2],
        activation: Activation::Relu,
        classification: true,
        feature_names: vec!["signal".to_string(), "noise".to_string()],
        label_name: "label".to_string(),
        class_names: vec!["neg".to_string(), "pos".to_string()],
        output_names: Vec::new(),
        mean,
        std,
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.0,
        final_accuracy: Some(1.0),
        params: mlp.params().to_vec(),
    }
}

#[test]
fn trained_mlp_ranks_the_signal_feature_first() {
    let dataset = signal_classification(300, 11);
    let mut loader = DataLoader::new(dataset.clone(), 32, true, 42).unwrap();
    let mut model = Mlp::new(&[3, 16, 2], Activation::Relu, &mut Rng::new(42)).unwrap();
    let mut optimizer = AdamW::new(0.05);
    for _ in 0..150 {
        train_epoch_classification(&mut model, &mut loader, &mut optimizer).unwrap();
    }

    let config = ExplainConfig::default().with_feature_names(vec![
        "signal".to_string(),
        "noise_a".to_string(),
        "noise_b".to_string(),
    ]);
    let result = permutation_importance_mlp(&model, &dataset, &config).unwrap();

    assert_eq!(result.metric, ExplainMetric::Accuracy);
    assert!(result.is_classification());
    assert_eq!(result.rows, 300);
    assert_eq!(result.repeats, config.repeats);
    assert!(result.baseline > 0.95, "baseline {}", result.baseline);

    // Sorted descending, signal on top with a large drop, noise ~0.
    assert_eq!(result.features.len(), 3);
    assert!(result
        .features
        .windows(2)
        .all(|pair| pair[0].importance >= pair[1].importance));
    let top = result.top().unwrap();
    assert_eq!(top.index, 0);
    assert_eq!(top.name, "signal");
    assert!(top.importance > 0.25, "importance {}", top.importance);
    assert!(top.share > 0.8, "share {}", top.share);
    assert_eq!(top.permuted_metrics.len(), config.repeats);
    assert!(top.permuted_metric_mean < result.baseline - 0.25);
    for feature in &result.features[1..] {
        assert!(
            feature.importance.abs() < 0.05,
            "{} importance {}",
            feature.name,
            feature.importance
        );
    }
    let share_sum: f64 = result.features.iter().map(|f| f.share).sum();
    assert!((share_sum - 1.0).abs() < 1e-9, "share sum {share_sum}");
}

#[test]
fn regression_importance_is_rmse_gain_and_ignored_features_are_exactly_zero() {
    let dataset = signal_regression(400, 7);
    // y_hat = 3*x0 exactly: x1 (noise) and x2 (constant) cannot matter.
    let model = linear_mlp(&[&[3.0], &[0.0], &[0.0]]);
    let result = permutation_importance_mlp(&model, &dataset, &ExplainConfig::default()).unwrap();

    assert_eq!(result.metric, ExplainMetric::Rmse);
    assert!(!result.is_classification());
    assert!(result.baseline < 0.1, "baseline rmse {}", result.baseline);

    let top = result.top().unwrap();
    assert_eq!(top.index, 0);
    assert_eq!(top.name, "feature_0");
    assert!(top.importance > 2.0, "importance {}", top.importance);
    assert_eq!(top.share, 1.0);
    assert!(top.std > 0.0, "shuffle spread should be visible");
    for feature in &result.features[1..] {
        assert_eq!(feature.importance, 0.0, "feature {}", feature.index);
        assert_eq!(feature.std, 0.0);
        assert_eq!(feature.share, 0.0);
        // Mean of identical permuted metrics, up to summation rounding.
        assert!((feature.permuted_metric_mean - result.baseline).abs() < 1e-12);
    }
    // Ties at exactly 0 keep column order.
    assert_eq!(result.features[1].index, 1);
    assert_eq!(result.features[2].index, 2);
}

#[test]
fn same_seed_is_deterministic_and_seed_changes_shuffles() {
    let dataset = signal_regression(200, 3);
    let model = linear_mlp(&[&[3.0], &[0.0], &[0.0]]);
    let config = ExplainConfig::default().with_repeats(5).with_seed(99);
    let first = permutation_importance_mlp(&model, &dataset, &config).unwrap();
    let second = permutation_importance_mlp(&model, &dataset, &config).unwrap();
    assert_eq!(first, second);

    let other =
        permutation_importance_mlp(&model, &dataset, &config.clone().with_seed(100)).unwrap();
    assert_eq!(first.baseline, other.baseline);
    assert_ne!(
        first.features[0].permuted_metrics, other.features[0].permuted_metrics,
        "a different seed must shuffle differently"
    );
    assert_eq!(other.features[0].index, 0);
}

#[test]
fn model_file_applies_standardization_and_uses_stored_names() {
    // Raw signal = 10 + 2*s with label s > 0; the model standardizes
    // it back to s. Without standardization the raw column (always
    // positive-ish around 10) would not separate the classes.
    let mut rng = Rng::new(5);
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for _ in 0..200 {
        let magnitude = rng.uniform(0.4, 2.0);
        let s = if rng.next_f32() < 0.5 {
            -magnitude
        } else {
            magnitude
        };
        inputs.push(vec![10.0 + 2.0 * s, rng.uniform(-1.0, 1.0)]);
        labels.push(usize::from(s > 0.0));
    }
    let dataset = Dataset::classification(inputs, labels).unwrap();
    let model = signal_model_file(vec![10.0, 0.0], vec![2.0, 1.0]);

    let result =
        permutation_importance_model_file(&model, &dataset, &ExplainConfig::default()).unwrap();
    assert_eq!(result.baseline, 1.0);
    let top = result.top().unwrap();
    assert_eq!(top.name, "signal");
    assert!(top.importance > 0.3, "importance {}", top.importance);
    assert_eq!(result.features[1].name, "noise");
    assert_eq!(result.features[1].importance, 0.0);

    // Config names override the stored ones.
    let renamed = permutation_importance_model_file(
        &model,
        &dataset,
        &ExplainConfig::default().with_feature_names(vec!["a".to_string(), "b".to_string()]),
    )
    .unwrap();
    assert_eq!(renamed.top().unwrap().name, "a");
}

#[test]
fn ensemble_importance_uses_averaged_predictions() {
    let member = signal_model_file(vec![0.0, 0.0], vec![1.0, 1.0]);
    let ensemble = EnsembleModel::new(vec![member.clone(), member]).unwrap();

    let mut rng = Rng::new(9);
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for _ in 0..200 {
        let magnitude = rng.uniform(0.4, 2.0);
        let x0 = if rng.next_f32() < 0.5 {
            -magnitude
        } else {
            magnitude
        };
        inputs.push(vec![x0, rng.uniform(-1.0, 1.0)]);
        labels.push(usize::from(x0 > 0.0));
    }
    let dataset = Dataset::classification(inputs, labels).unwrap();
    let result =
        permutation_importance_ensemble(&ensemble, &dataset, &ExplainConfig::default()).unwrap();
    assert_eq!(result.baseline, 1.0);
    let top = result.top().unwrap();
    assert_eq!(top.index, 0);
    assert_eq!(top.name, "signal");
    assert!(top.importance > 0.3, "importance {}", top.importance);
    assert_eq!(result.features[1].importance, 0.0);
}

#[test]
fn generic_predictor_and_json_output() {
    let dataset = signal_regression(120, 21);
    let config = ExplainConfig::default()
        .with_repeats(4)
        .with_feature_names(vec![
            "sig\"nal".to_string(),
            "noise".to_string(),
            "const".to_string(),
        ]);
    let result = permutation_importance_with_predictor(
        |rows: &[Vec<f32>]| Ok(rows.iter().map(|row| vec![3.0 * row[0]]).collect()),
        &dataset,
        &config,
    )
    .unwrap();
    assert_eq!(result.top().unwrap().index, 0);

    let json = result.to_json();
    assert!(
        json.starts_with("{\"metric\":\"rmse\",\"higher_is_better\":false"),
        "{json}"
    );
    assert!(json.contains("\"baseline\":"), "{json}");
    assert!(json.contains("\"rows\":120"), "{json}");
    assert!(json.contains("\"repeats\":4"), "{json}");
    // The quote in the feature name must be escaped, not break the JSON.
    assert!(json.contains("\"name\":\"sig\\\"nal\""), "{json}");
    assert!(json.contains("\"permuted_metrics\":["), "{json}");
    assert!(!json.contains("NaN") && !json.contains("inf"), "{json}");
}

#[test]
fn no_positive_importance_means_zero_shares() {
    // A predictor that ignores every feature: all importances 0,
    // shares 0 (not NaN from 0/0), order falls back to column index.
    let dataset = signal_regression(50, 1);
    let result = permutation_importance_with_predictor(
        |rows: &[Vec<f32>]| Ok(rows.iter().map(|_| vec![0.0]).collect()),
        &dataset,
        &ExplainConfig::default(),
    )
    .unwrap();
    assert!(result.features.iter().all(|f| f.importance == 0.0));
    assert!(result.features.iter().all(|f| f.share == 0.0));
    assert_eq!(
        result.features.iter().map(|f| f.index).collect::<Vec<_>>(),
        vec![0, 1, 2]
    );
}

#[test]
fn invalid_inputs_are_clear_errors() {
    let dataset = signal_regression(50, 1);
    let model = linear_mlp(&[&[3.0], &[0.0], &[0.0]]);

    // Repeats outside 1..=MAX_REPEATS.
    for repeats in [0, MAX_REPEATS + 1] {
        let err = permutation_importance_mlp(
            &model,
            &dataset,
            &ExplainConfig::default().with_repeats(repeats),
        )
        .unwrap_err()
        .to_string();
        assert!(err.contains("repeats"), "{err}");
    }

    // Feature-name count mismatch.
    let err = permutation_importance_mlp(
        &model,
        &dataset,
        &ExplainConfig::default().with_feature_names(vec!["only".to_string()]),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("feature names"), "{err}");

    // Model/dataset width mismatch.
    let narrow = linear_mlp(&[&[3.0], &[0.0]]);
    let err = permutation_importance_mlp(&narrow, &dataset, &ExplainConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("expects 2 features"), "{err}");

    // Single row cannot be permuted.
    let one_row = Dataset::regression(vec![vec![1.0, 2.0, 3.0]], vec![vec![3.0]]).unwrap();
    let err = permutation_importance_mlp(&model, &one_row, &ExplainConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("at least 2 rows"), "{err}");

    // Non-finite input.
    let nan_dataset = Dataset::regression(
        vec![vec![f32::NAN, 0.0, 0.0], vec![1.0, 0.0, 0.0]],
        vec![vec![0.0], vec![3.0]],
    )
    .unwrap();
    let err = permutation_importance_mlp(&model, &nan_dataset, &ExplainConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("not finite"), "{err}");

    // Classification label beyond the model's class count.
    let bad_labels = Dataset::classification(
        vec![vec![1.0, 0.0], vec![-1.0, 0.0], vec![2.0, 0.0]],
        vec![1, 0, 2],
    )
    .unwrap();
    let classifier = linear_mlp(&[&[-2.0, 2.0], &[0.0, 0.0]]);
    let err = permutation_importance_mlp(&classifier, &bad_labels, &ExplainConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("label 2 out of range for 2 classes"), "{err}");

    // Single-output model on a classification dataset.
    let binary_labels =
        Dataset::classification(vec![vec![1.0, 0.0, 0.0], vec![-1.0, 0.0, 0.0]], vec![1, 0])
            .unwrap();
    let err = permutation_importance_mlp(&model, &binary_labels, &ExplainConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("at least 2 outputs"), "{err}");

    // Regression target width mismatch.
    let two_targets = Dataset::regression(
        vec![vec![1.0, 0.0, 0.0], vec![2.0, 0.0, 0.0]],
        vec![vec![3.0, 0.0], vec![6.0, 0.0]],
    )
    .unwrap();
    let err = permutation_importance_mlp(&model, &two_targets, &ExplainConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("target columns"), "{err}");

    // Model-file task mismatch.
    let file = signal_model_file(vec![0.0, 0.0], vec![1.0, 1.0]);
    let regression = Dataset::regression(
        vec![vec![1.0, 0.0], vec![-1.0, 0.0]],
        vec![vec![1.0], vec![0.0]],
    )
    .unwrap();
    let err = permutation_importance_model_file(&file, &regression, &ExplainConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("classification model"), "{err}");
}

#[test]
fn predictor_contract_violations_are_errors() {
    let dataset = signal_regression(20, 2);

    // Wrong row count.
    let err = permutation_importance_with_predictor(
        |_rows: &[Vec<f32>]| Ok(vec![vec![0.0]]),
        &dataset,
        &ExplainConfig::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("returned 1 rows"), "{err}");

    // Non-finite predictions (diverged model).
    let err = permutation_importance_with_predictor(
        |rows: &[Vec<f32>]| Ok(rows.iter().map(|_| vec![f32::INFINITY]).collect()),
        &dataset,
        &ExplainConfig::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("not finite"), "{err}");

    // Width changes between baseline and permuted passes.
    let mut calls = 0usize;
    let err = permutation_importance_with_predictor(
        |rows: &[Vec<f32>]| {
            calls += 1;
            let width = if calls == 1 { 1 } else { 2 };
            Ok(rows.iter().map(|_| vec![0.0; width]).collect())
        },
        &dataset,
        &ExplainConfig::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("width 2"), "{err}");
}

#[test]
fn work_cap_rejects_unbounded_runs_with_actionable_error() {
    // 20,000 rows x 10 features x 100 repeats = 20M permuted
    // row-predictions plus the baseline: over MAX_EXPLAIN_WORK.
    let rows = 20_000usize;
    let inputs: Vec<Vec<f32>> = (0..rows).map(|i| vec![i as f32; 10]).collect();
    let targets: Vec<Vec<f32>> = (0..rows).map(|_| vec![0.0]).collect();
    let dataset = Dataset::regression(inputs, targets).unwrap();
    let err = permutation_importance_with_predictor(
        |rows: &[Vec<f32>]| Ok(rows.iter().map(|_| vec![0.0]).collect()),
        &dataset,
        &ExplainConfig::default().with_repeats(MAX_REPEATS),
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains(&MAX_EXPLAIN_WORK.to_string()), "{err}");
    assert!(err.contains("at most 99 repeats"), "{err}");
}
