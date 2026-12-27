//! Evaluate tests: known-answer classification/regression metrics,
//! ROC AUC extremes and ties, PSI drift, CSV/model dispatch
//! (MLP file, GGUF/JSON bytes, ensemble bundle, path), class remap
//! by name, single-class honesty (AUC n/a, no NaN), malformed-input
//! errors, and an end-to-end trained-model evaluation.

use mm_ai_train_engine::checkpoint::{model_to_json_string, save_model_any, ModelFile};
use mm_ai_train_engine::data::{DataLoader, Dataset};
use mm_ai_train_engine::ensemble::{ensemble_gguf_bytes, EnsembleModel};
use mm_ai_train_engine::evaluate::{
    classification_metrics, confusion_matrix, evaluate_ensemble, evaluate_model_bytes,
    evaluate_model_file, evaluate_model_path, evaluate_with_predictor, feature_drift,
    population_stability_index, regression_metrics, roc_auc, DriftLevel, EvaluateConfig,
    EvaluateTask,
};
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::optim::AdamW;
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::train::train_epoch_classification;

fn approx(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "expected {expected}, got {actual}"
    );
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

/// Hand-weighted `[in, out]` MLP (same helper shape as explain tests).
fn linear_mlp(weights: &[&[f32]]) -> Mlp {
    let input_dim = weights.len();
    let output_dim = weights[0].len();
    let mut model = Mlp::new(&[input_dim, output_dim], Activation::Relu, &mut Rng::new(0)).unwrap();
    let params = model.params_mut();
    for (i, row) in weights.iter().enumerate() {
        params[0].data[i * output_dim..(i + 1) * output_dim].copy_from_slice(row);
    }
    params[1].data.iter_mut().for_each(|b| *b = 0.0);
    model
}

/// Classification ModelFile: logits `[-2*s, 2*s]` for standardized
/// first feature `s`; second feature ignored. Classes neg/pos.
fn signal_model_file() -> ModelFile {
    let mlp = linear_mlp(&[&[-2.0, 2.0], &[0.0, 0.0]]);
    ModelFile {
        sizes: vec![2, 2],
        activation: Activation::Relu,
        classification: true,
        feature_names: names(&["signal", "noise"]),
        label_name: "label".to_string(),
        class_names: names(&["neg", "pos"]),
        output_names: Vec::new(),
        mean: vec![0.0, 0.0],
        std: vec![1.0, 1.0],
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.0,
        final_accuracy: Some(1.0),
        params: mlp.params().to_vec(),
    }
}

/// Regression ModelFile: network output `1.5 * x`, un-standardized
/// with target mean 10 / std 2, so display prediction is `3x + 10`.
fn regression_model_file() -> ModelFile {
    let mlp = linear_mlp(&[&[1.5]]);
    ModelFile {
        sizes: vec![1, 1],
        activation: Activation::Relu,
        classification: false,
        feature_names: names(&["x"]),
        label_name: String::new(),
        class_names: Vec::new(),
        output_names: names(&["y"]),
        mean: vec![0.0],
        std: vec![1.0],
        target_mean: vec![10.0],
        target_std: vec![2.0],
        final_loss: 0.0,
        final_accuracy: None,
        params: mlp.params().to_vec(),
    }
}

// ------------------------------------------------------- pure metrics

#[test]
fn known_answer_confusion_precision_recall_f1() {
    // confusion rows (true): [2,1,1] / [0,1,1] / [0,0,1]
    let labels = vec![0, 0, 0, 0, 1, 1, 2];
    let predicted = vec![0, 0, 1, 2, 1, 2, 2];
    assert_eq!(
        confusion_matrix(&labels, &predicted, 3).unwrap(),
        vec![vec![2, 1, 1], vec![0, 1, 1], vec![0, 0, 1]]
    );
    let metrics =
        classification_metrics(&labels, &predicted, None, &names(&["a", "b", "c"])).unwrap();
    approx(metrics.accuracy, 4.0 / 7.0);
    // class a: P=1, R=1/2, F1=2/3; b: P=R=F1=1/2; c: P=1/3, R=1, F1=1/2
    approx(metrics.per_class[0].precision, 1.0);
    approx(metrics.per_class[0].recall, 0.5);
    approx(metrics.per_class[0].f1, 2.0 / 3.0);
    approx(metrics.per_class[1].precision, 0.5);
    approx(metrics.per_class[1].recall, 0.5);
    approx(metrics.per_class[1].f1, 0.5);
    approx(metrics.per_class[2].precision, 1.0 / 3.0);
    approx(metrics.per_class[2].recall, 1.0);
    approx(metrics.per_class[2].f1, 0.5);
    assert_eq!(metrics.per_class[0].support, 4);
    assert_eq!(metrics.per_class[2].predicted, 3);
    approx(metrics.macro_avg.precision, (1.0 + 0.5 + 1.0 / 3.0) / 3.0);
    approx(metrics.macro_avg.recall, (0.5 + 0.5 + 1.0) / 3.0);
    approx(metrics.macro_avg.f1, (2.0 / 3.0 + 0.5 + 0.5) / 3.0);
    approx(
        metrics.weighted_avg.precision,
        (4.0 + 1.0 + 1.0 / 3.0) / 7.0,
    );
    approx(metrics.weighted_avg.recall, 4.0 / 7.0);
    approx(
        metrics.weighted_avg.f1,
        (4.0 * (2.0 / 3.0) + 2.0 * 0.5 + 0.5) / 7.0,
    );
    approx(metrics.confusion_row_normalized[0][0], 0.5);
    approx(metrics.confusion_row_normalized[0][1], 0.25);
    approx(metrics.confusion_row_normalized[2][2], 1.0);
    // No probabilities: log loss and AUC honestly absent.
    assert_eq!(metrics.log_loss, None);
    assert_eq!(metrics.roc_auc_macro_ovr, None);
    assert_eq!(metrics.roc_auc_classes_defined, 0);
}

#[test]
fn roc_auc_perfect_reversed_ties_and_undefined() {
    assert_eq!(
        roc_auc(&[0.1, 0.4, 0.6, 0.9], &[false, false, true, true]).unwrap(),
        Some(1.0)
    );
    assert_eq!(
        roc_auc(&[0.6, 0.9, 0.1, 0.4], &[false, false, true, true]).unwrap(),
        Some(0.0)
    );
    // Every score tied: AUC is exactly chance.
    assert_eq!(
        roc_auc(&[0.5, 0.5, 0.5, 0.5], &[false, false, true, true]).unwrap(),
        Some(0.5)
    );
    // Partial ties: positives {0.5, 0.9}, negatives {0.5, 0.1}
    // pair scores 1/2 + 1 + 1 + 1 = 3.5/4.
    approx(
        roc_auc(&[0.5, 0.1, 0.5, 0.9], &[false, false, true, true])
            .unwrap()
            .unwrap(),
        0.875,
    );
    // Single-sided: undefined, not NaN.
    assert_eq!(roc_auc(&[0.1, 0.9], &[true, true]).unwrap(), None);
    assert_eq!(roc_auc(&[0.1, 0.9], &[false, false]).unwrap(), None);
    assert!(roc_auc(&[f64::INFINITY], &[true]).is_err());
}

#[test]
fn multiclass_ovr_auc_and_log_loss_known_answers() {
    // Perfect probabilities for 3 classes.
    let labels = vec![0, 1, 2, 0, 1, 2];
    let predicted = labels.clone();
    let probs = vec![
        vec![0.9, 0.05, 0.05],
        vec![0.05, 0.9, 0.05],
        vec![0.05, 0.05, 0.9],
        vec![0.8, 0.1, 0.1],
        vec![0.1, 0.8, 0.1],
        vec![0.1, 0.1, 0.8],
    ];
    let metrics =
        classification_metrics(&labels, &predicted, Some(&probs), &names(&["a", "b", "c"]))
            .unwrap();
    approx(metrics.accuracy, 1.0);
    assert_eq!(metrics.roc_auc_per_class, vec![Some(1.0); 3]);
    assert_eq!(metrics.roc_auc_macro_ovr, Some(1.0));
    assert_eq!(metrics.roc_auc_classes_defined, 3);
    approx(
        metrics.log_loss.unwrap(),
        -(3.0 * 0.9f64.ln() + 3.0 * 0.8f64.ln()) / 6.0,
    );

    // Binary log loss known answer.
    let metrics = classification_metrics(
        &[0, 1],
        &[0, 1],
        Some(&[vec![0.9, 0.1], vec![0.2, 0.8]]),
        &names(&["neg", "pos"]),
    )
    .unwrap();
    approx(
        metrics.log_loss.unwrap(),
        -(0.9f64.ln() + 0.8f64.ln()) / 2.0,
    );
    assert_eq!(metrics.roc_auc_macro_ovr, Some(1.0));

    // A class absent from the data: its AUC is None, macro averages
    // the defined classes only, per-class recall is 0 (support 0).
    let metrics = classification_metrics(
        &[0, 0, 1, 1],
        &[0, 0, 1, 1],
        Some(&[
            vec![0.9, 0.05, 0.05],
            vec![0.8, 0.1, 0.1],
            vec![0.1, 0.8, 0.1],
            vec![0.05, 0.9, 0.05],
        ]),
        &names(&["a", "b", "c"]),
    )
    .unwrap();
    assert_eq!(metrics.roc_auc_per_class[2], None);
    assert_eq!(metrics.roc_auc_classes_defined, 2);
    assert_eq!(metrics.roc_auc_macro_ovr, Some(1.0));
    assert_eq!(metrics.per_class[2].support, 0);
    approx(metrics.per_class[2].recall, 0.0);
    assert_eq!(metrics.confusion_row_normalized[2], vec![0.0, 0.0, 0.0]);
}

#[test]
fn regression_metrics_known_answers_and_constant_target() {
    let metrics = regression_metrics(
        &[vec![1.0], vec![2.0], vec![3.0]],
        &[vec![1.0], vec![2.0], vec![5.0]],
        &names(&["y"]),
    )
    .unwrap();
    approx(metrics.mae, 2.0 / 3.0);
    approx(metrics.rmse, (4.0f64 / 3.0).sqrt());
    approx(metrics.r2.unwrap(), -1.0);
    approx(metrics.outputs[0].mean_actual, 2.0);

    // Perfect multi-output: R² = 1 per output and pooled.
    let actual = vec![vec![1.0, 10.0], vec![2.0, 20.0], vec![4.0, 40.0]];
    let metrics = regression_metrics(&actual, &actual, &names(&["a", "b"])).unwrap();
    approx(metrics.mae, 0.0);
    approx(metrics.r2.unwrap(), 1.0);
    assert!(metrics.outputs.iter().all(|o| o.r2 == Some(1.0)));

    // Constant target: R² undefined -> None, MAE/RMSE still real.
    let metrics =
        regression_metrics(&[vec![5.0], vec![5.0]], &[vec![5.0], vec![6.0]], &[]).unwrap();
    assert_eq!(metrics.r2, None);
    assert_eq!(metrics.outputs[0].r2, None);
    assert_eq!(metrics.outputs[0].name, "output");
    approx(metrics.mae, 0.5);

    assert!(regression_metrics(&[vec![f64::NAN]], &[vec![1.0]], &[]).is_err());
    assert!(regression_metrics(&[vec![1.0]], &[vec![1.0, 2.0]], &[]).is_err());
}

#[test]
fn psi_and_feature_drift_known_behaviour() {
    let reference: Vec<f64> = (0..1000).map(|i| (i % 100) as f64 / 10.0).collect();
    approx(
        population_stability_index(&reference, &reference, 10).unwrap(),
        0.0,
    );
    let shifted: Vec<f64> = reference.iter().map(|v| v + 3.0).collect();
    let psi = population_stability_index(&reference, &shifted, 10).unwrap();
    assert!(psi > 0.25, "shifted PSI {psi} should be significant-band");

    // Feature drift: column 0 shifted, column 1 identical.
    let reference_rows: Vec<Vec<f32>> =
        (0..200).map(|i| vec![(i % 50) as f32 / 5.0, 1.0]).collect();
    let eval_rows: Vec<Vec<f32>> = reference_rows
        .iter()
        .map(|row| vec![row[0] + 4.0, 1.0])
        .collect();
    let drift = feature_drift(
        &reference_rows,
        &eval_rows,
        &names(&["shifted", "constant"]),
        10,
    )
    .unwrap();
    // Sorted by PSI descending: shifted first.
    assert_eq!(drift[0].name, "shifted");
    assert_eq!(drift[0].level, DriftLevel::Significant);
    approx(drift[0].mean_shift, 4.0);
    assert!(drift[0].mean_shift_std_units.unwrap() > 1.0);
    assert_eq!(drift[1].name, "constant");
    approx(drift[1].psi, 0.0);
    assert_eq!(drift[1].level, DriftLevel::Stable);
    assert_eq!(drift[1].mean_shift_std_units, Some(0.0));
}

// -------------------------------------------------------- CSV + model

#[test]
fn csv_classification_remaps_classes_by_name_and_reports() {
    // CSV lists pos first; model order is neg, pos. Extra column and
    // reordered feature columns must not matter.
    let csv = "noise,label,signal,extra\n\
               0.1,pos,2.0,x\n\
               0.2,neg,-2.0,y\n\
               0.3,pos,1.0,z\n\
               0.4,neg,0.5,w\n";
    let report =
        evaluate_model_file(&signal_model_file(), csv, &EvaluateConfig::default()).unwrap();
    assert_eq!(report.task, EvaluateTask::Classification);
    assert_eq!(report.rows, 4);
    assert_eq!(report.label_column, "label");
    assert_eq!(report.feature_names, names(&["signal", "noise"]));
    let metrics = report.classification.as_ref().unwrap();
    // Predictions: pos, neg, pos, pos -> 3/4 correct.
    approx(metrics.accuracy, 0.75);
    assert_eq!(metrics.confusion, vec![vec![1, 1], vec![0, 2]]);
    assert!(metrics.log_loss.unwrap() > 0.0);
    // Scores rank pos above neg except the 0.5-signal neg row sits
    // between: pos scores {2,1} vs neg {-2,0.5} -> AUC 1.0.
    assert_eq!(metrics.roc_auc_macro_ovr, Some(1.0));
    let text = report.to_text();
    assert!(text.contains("accuracy: 0.7500"), "{text}");
    assert!(text.contains("confusion matrix"), "{text}");
    assert!(text.contains("neg"), "{text}");
    let json = report.to_json();
    assert!(json.contains("\"task\":\"classification\""), "{json}");
    assert!(json.contains("\"accuracy\":0.75"), "{json}");
    assert!(!json.contains("NaN"), "{json}");
}

#[test]
fn single_class_eval_reports_auc_na_without_nan() {
    let csv = "signal,noise,label\n1.0,0.0,pos\n2.0,0.0,pos\n-1.0,0.0,pos\n";
    let report =
        evaluate_model_file(&signal_model_file(), csv, &EvaluateConfig::default()).unwrap();
    let metrics = report.classification.as_ref().unwrap();
    approx(metrics.accuracy, 2.0 / 3.0);
    assert_eq!(metrics.roc_auc_macro_ovr, None);
    assert_eq!(metrics.roc_auc_per_class, vec![None, None]);
    assert!(metrics.log_loss.unwrap().is_finite());
    assert!(
        report.notes.iter().any(|n| n.contains("single class")),
        "{:?}",
        report.notes
    );
    let text = report.to_text();
    assert!(text.contains("ROC AUC (macro one-vs-rest): n/a"), "{text}");
    let json = report.to_json();
    assert!(json.contains("\"roc_auc_macro_ovr\":null"), "{json}");
    assert!(!json.contains("NaN") && !text.contains("NaN"));
}

#[test]
fn csv_regression_uses_output_name_and_unstandardizes() {
    // Model predicts display y = 2*(1.5*x) + 10 = 3x + 10.
    let csv = "x,y\n0,10\n1,13\n2,20\n";
    let report =
        evaluate_model_file(&regression_model_file(), csv, &EvaluateConfig::default()).unwrap();
    assert_eq!(report.task, EvaluateTask::Regression);
    assert_eq!(report.label_column, "y");
    let metrics = report.regression.as_ref().unwrap();
    // Errors 0, 0, -4.
    approx(metrics.mae, 4.0 / 3.0);
    approx(metrics.rmse, (16.0f64 / 3.0).sqrt());
    assert!(report.to_text().contains("overall (pooled)"));
    assert!(report.to_json().contains("\"task\":\"regression\""));
}

#[test]
fn drift_included_when_reference_provided() {
    let mut eval_csv = String::from("signal,noise,label\n");
    let mut reference_csv = String::from("signal,noise\n");
    for i in 0..100 {
        let signal = (i % 20) as f32 / 10.0 - 1.0;
        eval_csv.push_str(&format!(
            "{},0.0,{}\n",
            signal + 3.0,
            if signal > 0.0 { "pos" } else { "neg" }
        ));
        reference_csv.push_str(&format!("{signal},0.0\n"));
    }
    let config = EvaluateConfig::default().with_reference_csv(reference_csv);
    let report = evaluate_model_file(&signal_model_file(), &eval_csv, &config).unwrap();
    let drift = report.drift.as_ref().unwrap();
    assert_eq!(drift.reference_rows, 100);
    assert_eq!(drift.eval_rows, 100);
    assert_eq!(drift.features[0].name, "signal");
    assert_eq!(drift.features[0].level, DriftLevel::Significant);
    approx(drift.features[0].mean_shift, 3.0);
    assert!(drift.max_psi > 0.25);
    assert!(
        report.notes.iter().any(|n| n.contains("heuristic")),
        "{:?}",
        report.notes
    );
    assert!(report.to_text().contains("feature drift vs reference"));
    assert!(report.to_json().contains("\"psi_thresholds\""));

    // Reference missing a feature column is a clear error.
    let config = EvaluateConfig::default().with_reference_csv("signal\n1.0\n2.0\n");
    let err = evaluate_model_file(&signal_model_file(), &eval_csv, &config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("noise"), "{err}");
}

#[test]
fn malformed_csv_and_mismatches_are_clear_errors() {
    let model = signal_model_file();
    let cases: &[(&str, &str)] = &[
        ("", "header"),
        ("signal,noise,label\n", "at least one data row"),
        ("signal,noise\n1,2\n", "label"),   // missing label column
        ("signal,label\n1,pos\n", "noise"), // missing feature
        ("signal,noise,label\n1,2\n", "expected 3 fields"), // ragged
        ("signal,noise,label\nabc,2,pos\n", "not a number"),
        ("signal,noise,label\nNaN,2,pos\n", "not finite"),
        ("signal,noise,label\n1,2,cat\n", "not a model class"),
        ("signal,noise,label\n1,2,\n", "empty value"),
        ("signal,signal,label\n1,2,pos\n", "duplicate"),
        ("signal,noise,label\n\"1,2,pos\n", "unterminated"),
    ];
    for (csv, needle) in cases {
        let err = evaluate_model_file(&model, csv, &EvaluateConfig::default())
            .unwrap_err()
            .to_string();
        assert!(
            err.contains(needle),
            "csv {csv:?}: error {err:?} lacks {needle:?}"
        );
    }
    // Explicit --label naming a column that does not exist.
    let config = EvaluateConfig::default().with_label("target");
    let err = evaluate_model_file(&model, "signal,noise,label\n1,2,pos\n", &config)
        .unwrap_err()
        .to_string();
    assert!(err.contains("target"), "{err}");
    // Bad config.
    let config = EvaluateConfig::default().with_psi_bins(100);
    assert!(evaluate_model_file(&model, "signal,noise,label\n1,2,pos\n", &config).is_err());
}

#[test]
fn model_bytes_dispatch_json_gguf_ensemble_and_binary_error() {
    let csv = "signal,noise,label\n2,0,pos\n-2,0,neg\n";
    // JSON bytes.
    let json = model_to_json_string(&signal_model_file()).unwrap();
    let report = evaluate_model_bytes(json.as_bytes(), csv, &EvaluateConfig::default()).unwrap();
    approx(report.classification.unwrap().accuracy, 1.0);
    assert_eq!(report.model, "mlp (JSON)");

    // Ensemble GGUF bundle bytes (two identical members).
    let ensemble = EnsembleModel::new(vec![signal_model_file(), signal_model_file()]).unwrap();
    let bytes = ensemble_gguf_bytes(&ensemble).unwrap();
    let report = evaluate_model_bytes(&bytes, csv, &EvaluateConfig::default()).unwrap();
    approx(report.classification.unwrap().accuracy, 1.0);
    assert!(report.model.contains("ensemble"), "{}", report.model);
    // Same ensemble through the typed entry point.
    let report = evaluate_ensemble(&ensemble, csv, &EvaluateConfig::default()).unwrap();
    approx(report.classification.unwrap().accuracy, 1.0);

    // Binary MMT1 bytes: honest error, path API is the route.
    let err = evaluate_model_bytes(b"MMT1....", csv, &EvaluateConfig::default())
        .unwrap_err()
        .to_string();
    assert!(err.contains("evaluate_model_path"), "{err}");
    assert!(evaluate_model_bytes(b"garbage", csv, &EvaluateConfig::default()).is_err());
}

#[test]
fn model_path_dispatch_binary_json_gguf_and_ensemble() {
    let csv = "signal,noise,label\n2,0,pos\n-2,0,neg\n1,0,pos\n";
    let dir = std::env::temp_dir().join(format!("mmte-evaluate-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    for file_name in ["model.bin", "model.json", "model.gguf"] {
        let path = dir.join(file_name);
        save_model_any(&path, &signal_model_file()).unwrap();
        let report = evaluate_model_path(&path, csv, &EvaluateConfig::default()).unwrap();
        approx(report.classification.unwrap().accuracy, 1.0);
        assert!(report.model.contains(file_name), "{}", report.model);
    }
    // Ensemble bundle via path.
    let ensemble = EnsembleModel::new(vec![signal_model_file(), signal_model_file()]).unwrap();
    let path = dir.join("ensemble.gguf");
    std::fs::write(&path, ensemble_gguf_bytes(&ensemble).unwrap()).unwrap();
    let report = evaluate_model_path(&path, csv, &EvaluateConfig::default()).unwrap();
    approx(report.classification.unwrap().accuracy, 1.0);
    assert!(report.model.contains("ensemble"), "{}", report.model);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn predictor_entry_point_logits_and_probabilities() {
    let dataset = Dataset::classification(
        vec![vec![-1.0], vec![1.0], vec![2.0], vec![-2.0]],
        vec![0, 1, 1, 0],
    )
    .unwrap();
    // Logits.
    let report = evaluate_with_predictor(
        |rows: &[Vec<f32>]| Ok(rows.iter().map(|r| vec![-r[0], r[0]]).collect()),
        &dataset,
        &names(&["neg", "pos"]),
        &names(&["x"]),
        &EvaluateConfig::default(),
    )
    .unwrap();
    approx(report.classification.unwrap().accuracy, 1.0);

    // Probabilities with the flag; without it they would be
    // softmaxed (still ranked the same, but log loss differs).
    let config = EvaluateConfig::default().with_scores_are_probabilities(true);
    let report = evaluate_with_predictor(
        |rows: &[Vec<f32>]| {
            Ok(rows
                .iter()
                .map(|r| {
                    if r[0] > 0.0 {
                        vec![0.1, 0.9]
                    } else {
                        vec![0.9, 0.1]
                    }
                })
                .collect())
        },
        &dataset,
        &names(&["neg", "pos"]),
        &names(&["x"]),
        &config,
    )
    .unwrap();
    let metrics = report.classification.unwrap();
    // Probabilities arrive as f32, so allow f32 rounding here.
    assert!((metrics.log_loss.unwrap() + 0.9f64.ln()).abs() < 1e-6);

    // Negative "probabilities" are an error under the flag.
    let err = evaluate_with_predictor(
        |rows: &[Vec<f32>]| Ok(rows.iter().map(|_| vec![-0.5, 1.5]).collect()),
        &dataset,
        &names(&["neg", "pos"]),
        &names(&["x"]),
        &config,
    )
    .unwrap_err()
    .to_string();
    assert!(err.contains("negative"), "{err}");

    // Non-finite predictor output is an error, never a NaN metric.
    assert!(evaluate_with_predictor(
        |rows: &[Vec<f32>]| Ok(rows.iter().map(|_| vec![f32::NAN, 0.0]).collect()),
        &dataset,
        &names(&["neg", "pos"]),
        &names(&["x"]),
        &EvaluateConfig::default(),
    )
    .is_err());
}

#[test]
fn trained_tiny_model_evaluates_end_to_end() {
    // Train on signal + noise, evaluate on fresh rows via CSV.
    let make = |rows: usize, seed: u64| {
        let mut rng = Rng::new(seed);
        let mut inputs = Vec::new();
        let mut labels = Vec::new();
        for _ in 0..rows {
            let magnitude = rng.uniform(0.4, 2.0);
            let signal = if rng.next_f32() < 0.5 {
                -magnitude
            } else {
                magnitude
            };
            inputs.push(vec![signal, rng.uniform(-2.0, 2.0)]);
            labels.push(usize::from(signal > 0.0));
        }
        (inputs, labels)
    };
    let (inputs, labels) = make(300, 11);
    let dataset = Dataset::classification(inputs, labels).unwrap();
    let mut loader = DataLoader::new(dataset, 32, true, 42).unwrap();
    let mut model = Mlp::new(&[2, 16, 2], Activation::Relu, &mut Rng::new(42)).unwrap();
    let mut optimizer = AdamW::new(0.05);
    for _ in 0..150 {
        train_epoch_classification(&mut model, &mut loader, &mut optimizer).unwrap();
    }
    let model_file = ModelFile {
        sizes: vec![2, 16, 2],
        activation: Activation::Relu,
        classification: true,
        feature_names: names(&["signal", "noise"]),
        label_name: "label".to_string(),
        class_names: names(&["neg", "pos"]),
        output_names: Vec::new(),
        mean: vec![0.0, 0.0],
        std: vec![1.0, 1.0],
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.0,
        final_accuracy: None,
        params: model.params().to_vec(),
    };
    let (eval_inputs, eval_labels) = make(200, 99);
    let mut csv = String::from("signal,noise,label\n");
    for (row, &label) in eval_inputs.iter().zip(&eval_labels) {
        csv.push_str(&format!(
            "{},{},{}\n",
            row[0],
            row[1],
            if label == 1 { "pos" } else { "neg" }
        ));
    }
    let report = evaluate_model_file(&model_file, &csv, &EvaluateConfig::default()).unwrap();
    let metrics = report.classification.unwrap();
    assert!(metrics.accuracy > 0.9, "accuracy {}", metrics.accuracy);
    assert!(
        metrics.roc_auc_macro_ovr.unwrap() > 0.9,
        "AUC {:?}",
        metrics.roc_auc_macro_ovr
    );
    assert!(metrics.log_loss.unwrap() < 0.5);
}
