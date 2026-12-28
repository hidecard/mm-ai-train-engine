//! Calibration / Brier / PR-AUC tests for evaluate: known-answer
//! multiclass and binary Brier scores, average precision with tied
//! scores grouped at one threshold (and its prevalence baseline),
//! equal-width calibration bins + ECE (empty bins `None`, never
//! NaN), top-label vs per-class one-vs-rest calibration, absent /
//! single-class honesty, config bin count, and text/JSON rendering.

use mm_ai_train_engine::data::Dataset;
use mm_ai_train_engine::evaluate::{
    average_precision, brier_score, brier_score_binary, calibration_report, classification_metrics,
    classification_metrics_with_calibration_bins, evaluate_with_predictor, EvaluateConfig,
    DEFAULT_CALIBRATION_BINS,
};

fn approx(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() < 1e-9,
        "expected {expected}, got {actual}"
    );
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

// ---------------------------------------------------------------- Brier

#[test]
fn brier_multiclass_and_binary_known_answers() {
    // Rows: (0.9,0.1) true 0 -> 0.01+0.01; (0.2,0.8) true 1 ->
    // 0.04+0.04. Multiclass mean = 0.05; binary (positive = class
    // 1) = (0.01 + 0.04)/2 = 0.025, exactly half.
    let labels = [0, 1];
    let probs = [vec![0.9, 0.1], vec![0.2, 0.8]];
    approx(brier_score(&labels, &probs).unwrap(), 0.05);
    approx(
        brier_score_binary(&[0.1, 0.8], &[false, true]).unwrap(),
        0.025,
    );

    let metrics =
        classification_metrics(&labels, &[0, 1], Some(&probs), &names(&["neg", "pos"])).unwrap();
    approx(metrics.brier_score.unwrap(), 0.05);
    approx(metrics.brier_score_binary.unwrap(), 0.025);

    // Perfect confident: 0. Confidently wrong binary: multiclass 2
    // (top of its 0..=2 range), binary 1.
    approx(
        brier_score(&[0, 1], &[vec![1.0, 0.0], vec![0.0, 1.0]]).unwrap(),
        0.0,
    );
    approx(
        brier_score(&[0, 1], &[vec![0.0, 1.0], vec![1.0, 0.0]]).unwrap(),
        2.0,
    );
    approx(
        brier_score_binary(&[1.0, 0.0], &[false, true]).unwrap(),
        1.0,
    );

    // Uniform over 3 classes: (2/3)^2 + 2*(1/3)^2 = 2/3 per row,
    // and no binary Brier for a non-binary model.
    let uniform = [vec![1.0 / 3.0; 3], vec![1.0 / 3.0; 3]];
    approx(brier_score(&[0, 2], &uniform).unwrap(), 2.0 / 3.0);
    let metrics =
        classification_metrics(&[0, 2], &[0, 2], Some(&uniform), &names(&["a", "b", "c"])).unwrap();
    approx(metrics.brier_score.unwrap(), 2.0 / 3.0);
    assert_eq!(metrics.brier_score_binary, None);

    // Probability rows are renormalized, like log loss / AUC.
    approx(
        brier_score(&labels, &[vec![1.8, 0.2], vec![0.4, 1.6]]).unwrap(),
        0.05,
    );
    // Errors, not NaN.
    assert!(brier_score(&[], &[]).is_err());
    assert!(brier_score(&[2], &[vec![0.5, 0.5]]).is_err());
    assert!(brier_score_binary(&[1.5], &[true]).is_err());
    assert!(brier_score_binary(&[f64::NAN], &[true]).is_err());
    assert!(brier_score_binary(&[], &[]).is_err());
}

// ------------------------------------------------------- PR AUC / AP

#[test]
fn average_precision_known_answers_and_ties() {
    // Perfect ranking, and the sklearn documentation example:
    // thresholds 0.8 (P=1, R=1/2), 0.4 (P=1/2, R=1/2),
    // 0.35 (P=2/3, R=1) -> AP = 1/2 + (1/2)(2/3) = 5/6.
    approx(
        average_precision(&[0.1, 0.4, 0.6, 0.9], &[false, false, true, true])
            .unwrap()
            .unwrap(),
        1.0,
    );
    approx(
        average_precision(&[0.1, 0.4, 0.35, 0.8], &[false, false, true, true])
            .unwrap()
            .unwrap(),
        5.0 / 6.0,
    );
    // Reversed ranking: P/R steps (1/3 at R=1/2), (1/2 at R=1)
    // -> AP = 1/6 + 1/4 = 5/12.
    approx(
        average_precision(&[0.9, 0.8, 0.2, 0.1], &[false, false, true, true])
            .unwrap()
            .unwrap(),
        5.0 / 12.0,
    );
    // Tied scores enter together at one threshold: at 0.5 both
    // positives and the tied negative count, so P = 2/3 at R = 1
    // and AP = 2/3 regardless of tied order (order-dependent
    // tie-breaking could claim up to 5/6).
    for positive in [[true, false, true, false], [false, true, true, false]] {
        approx(
            average_precision(&[0.5, 0.5, 0.5, 0.1], &positive)
                .unwrap()
                .unwrap(),
            2.0 / 3.0,
        );
    }
    // Partial tie after a clean hit: 0.9 (P=1, R=1/2), then the
    // 0.5 group (P=2/3, R=1) -> AP = 1/2 + (1/2)(2/3) = 5/6.
    approx(
        average_precision(&[0.9, 0.5, 0.5], &[true, true, false])
            .unwrap()
            .unwrap(),
        5.0 / 6.0,
    );
    // All scores tied: AP is the prevalence (chance baseline),
    // not 0.5.
    approx(
        average_precision(&[0.5, 0.5, 0.5, 0.5], &[true, false, false, false])
            .unwrap()
            .unwrap(),
        0.25,
    );
    // Undefined without positives; 1 by construction with only
    // positives; errors on bad input.
    assert_eq!(
        average_precision(&[0.1, 0.9], &[false, false]).unwrap(),
        None
    );
    assert_eq!(
        average_precision(&[0.1, 0.9], &[true, true]).unwrap(),
        Some(1.0)
    );
    assert!(average_precision(&[f64::INFINITY], &[true]).is_err());
    assert!(average_precision(&[0.1], &[true, false]).is_err());
}

#[test]
fn pr_auc_macro_ovr_and_absent_class() {
    // Perfect 3-class probabilities: every OvR AP is 1.
    let labels = vec![0, 1, 2, 0, 1, 2];
    let probs = vec![
        vec![0.9, 0.05, 0.05],
        vec![0.05, 0.9, 0.05],
        vec![0.05, 0.05, 0.9],
        vec![0.8, 0.1, 0.1],
        vec![0.1, 0.8, 0.1],
        vec![0.1, 0.1, 0.8],
    ];
    let metrics =
        classification_metrics(&labels, &labels, Some(&probs), &names(&["a", "b", "c"])).unwrap();
    assert_eq!(metrics.pr_auc_per_class, vec![Some(1.0); 3]);
    assert_eq!(metrics.pr_auc_macro_ovr, Some(1.0));
    assert_eq!(metrics.pr_auc_classes_defined, 3);

    // Class c absent: its PR AUC is None (no positives), macro
    // averages the defined classes only — same convention as ROC.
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
    assert_eq!(metrics.pr_auc_per_class[2], None);
    assert_eq!(metrics.pr_auc_classes_defined, 2);
    assert_eq!(metrics.pr_auc_macro_ovr, Some(1.0));
}

// ---------------------------------------------------------- calibration

#[test]
fn calibration_bins_ece_and_empty_bins() {
    // One example in each of bins 0, 1, 8, 9; gaps 0.05/0.15/
    // 0.15/0.05, each weighted 1/4 -> ECE 0.10, max gap 0.15.
    let report =
        calibration_report(&[0.05, 0.15, 0.85, 0.95], &[false, false, true, true], 10).unwrap();
    assert_eq!(report.bins.len(), 10);
    assert_eq!(report.samples, 4);
    approx(report.ece, 0.10);
    approx(report.maximum_calibration_error, 0.15);
    approx(report.bins[0].mean_predicted.unwrap(), 0.05);
    approx(report.bins[0].observed_frequency.unwrap(), 0.0);
    approx(report.bins[9].observed_frequency.unwrap(), 1.0);
    approx(report.bins[9].lower, 0.9);
    approx(report.bins[9].upper, 1.0);
    // Empty bin: count 0, mean/observed None — never NaN.
    assert_eq!(report.bins[5].count, 0);
    assert_eq!(report.bins[5].mean_predicted, None);
    assert_eq!(report.bins[5].observed_frequency, None);

    // Perfectly calibrated at 0.5 (2 of 4 positive): ECE 0.
    let report = calibration_report(&[0.5; 4], &[true, true, false, false], 10).unwrap();
    approx(report.ece, 0.0);
    assert_eq!(report.bins[5].count, 4);

    // Overconfident: p=0.9 but only half positive -> ECE 0.4.
    let mut positive = vec![true; 5];
    positive.extend(vec![false; 5]);
    let report = calibration_report(&[0.9; 10], &positive, 10).unwrap();
    approx(report.ece, 0.4);
    approx(report.maximum_calibration_error, 0.4);

    // Bin edges: 0.0 in bin 0, 0.1 opens bin 1 ([0.1, 0.2)),
    // 1.0 in the last bin.
    let report = calibration_report(&[0.0, 0.1, 1.0], &[false, false, true], 10).unwrap();
    assert_eq!(report.bins[0].count, 1);
    assert_eq!(report.bins[1].count, 1);
    assert_eq!(report.bins[9].count, 1);

    // Custom bin count and validation.
    let report = calibration_report(&[0.25, 0.75], &[false, true], 2).unwrap();
    assert_eq!(report.bins.len(), 2);
    approx(report.ece, 0.25);
    assert!(calibration_report(&[0.5], &[true], 1).is_err());
    assert!(calibration_report(&[0.5], &[true], 51).is_err());
    assert!(calibration_report(&[1.01], &[true], 10).is_err());
    assert!(calibration_report(&[-0.1], &[true], 10).is_err());
    assert!(calibration_report(&[], &[], 10).is_err());
    assert!(calibration_report(&[0.5], &[true, false], 10).is_err());
}

#[test]
fn top_label_and_per_class_calibration() {
    // Predicted classes 0,1,0 with confidences 0.9/0.6/0.8 and
    // correctness T/T/F: bin gaps 0.1/0.4/0.8, ECE = 1.3/3.
    let labels = [0, 1, 1];
    let probs = [vec![0.9, 0.1], vec![0.4, 0.6], vec![0.8, 0.2]];
    let metrics =
        classification_metrics(&labels, &[0, 1, 0], Some(&probs), &names(&["neg", "pos"])).unwrap();
    let calibration = metrics.calibration.as_ref().unwrap();
    assert_eq!(calibration.bins.len(), DEFAULT_CALIBRATION_BINS);
    assert_eq!(calibration.samples, 3);
    approx(calibration.ece, 1.3 / 3.0);
    approx(calibration.maximum_calibration_error, 0.8);
    assert_eq!(calibration.bins[9].count, 1);
    approx(calibration.bins[8].observed_frequency.unwrap(), 0.0);

    // Per-class OvR: positive class scores 0.1/0.6/0.2 against
    // F/T/T -> gaps 0.1/0.4/0.8, same ECE by construction here.
    assert_eq!(metrics.calibration_per_class.len(), 2);
    let positive_calibration = metrics.calibration_per_class[1].as_ref().unwrap();
    approx(positive_calibration.ece, 1.3 / 3.0);
    assert_eq!(positive_calibration.bins[2].count, 1);
    approx(
        positive_calibration.bins[2].observed_frequency.unwrap(),
        1.0,
    );

    // Chosen bin count flows through the with-bins entry point.
    let metrics = classification_metrics_with_calibration_bins(
        &labels,
        &[0, 1, 0],
        Some(&probs),
        &names(&["neg", "pos"]),
        5,
    )
    .unwrap();
    assert_eq!(metrics.calibration.unwrap().bins.len(), 5);
    assert!(classification_metrics_with_calibration_bins(
        &labels,
        &[0, 1, 0],
        Some(&probs),
        &names(&["neg", "pos"]),
        1,
    )
    .is_err());
}

#[test]
fn no_probabilities_means_no_probability_metrics() {
    let metrics =
        classification_metrics(&[0, 1, 1], &[0, 1, 0], None, &names(&["neg", "pos"])).unwrap();
    assert_eq!(metrics.brier_score, None);
    assert_eq!(metrics.brier_score_binary, None);
    assert_eq!(metrics.pr_auc_per_class, vec![None, None]);
    assert_eq!(metrics.pr_auc_macro_ovr, None);
    assert_eq!(metrics.pr_auc_classes_defined, 0);
    assert_eq!(metrics.calibration, None);
    assert_eq!(metrics.calibration_per_class, vec![None, None]);
}

// ------------------------------------------- report rendering / config

#[test]
fn report_text_json_and_config_bins() {
    let dataset = Dataset::classification(
        vec![vec![-1.0], vec![-2.0], vec![1.0], vec![2.0]],
        vec![0, 0, 1, 1],
    )
    .unwrap();
    let config = EvaluateConfig::default().with_calibration_bins(5);
    let report = evaluate_with_predictor(
        |rows: &[Vec<f32>]| Ok(rows.iter().map(|r| vec![-r[0], r[0]]).collect()),
        &dataset,
        &names(&["neg", "pos"]),
        &names(&["x"]),
        &config,
    )
    .unwrap();
    let metrics = report.classification.as_ref().unwrap();
    assert_eq!(metrics.calibration.as_ref().unwrap().bins.len(), 5);
    assert_eq!(metrics.pr_auc_macro_ovr, Some(1.0));
    assert!(metrics.brier_score.unwrap() > 0.0);
    approx(
        metrics.brier_score.unwrap(),
        2.0 * metrics.brier_score_binary.unwrap(),
    );
    // Small eval set: the calibration caveat is in the notes.
    assert!(
        report
            .notes
            .iter()
            .any(|note| note.contains("calibration ECE/bins are based on only 4 rows")),
        "{:?}",
        report.notes
    );

    let text = report.to_text();
    for needle in [
        "Brier score (multiclass",
        "Brier score (binary, positive class \"pos\"",
        "PR AUC (average precision, macro one-vs-rest, 2/2 classes defined",
        "calibration ECE (top-label, 5 equal-width bins",
        "calibration ECE (positive class \"pos\", one-vs-rest)",
        "calibration bins (top-label",
        "mean predicted",
        "observed frequency",
        "pr_auc",
        "calib_ece",
    ] {
        assert!(text.contains(needle), "missing {needle:?} in:\n{text}");
    }
    assert!(!text.contains("NaN"), "{text}");

    let json = report.to_json();
    for needle in [
        "\"brier_score\":",
        "\"brier_score_binary\":",
        "\"pr_auc_macro_ovr\":1",
        "\"pr_auc_classes_defined\":2",
        "\"pr_auc_per_class\":[1,1]",
        "\"calibration\":{\"basis\":\"top-label:",
        "\"ece\":",
        "\"maximum_calibration_error\":",
        "\"mean_predicted\":null",
        "\"observed_frequency\":null",
        "\"calibration_per_class\":[{",
    ] {
        assert!(json.contains(needle), "missing {needle:?} in {json}");
    }
    assert!(!json.contains("NaN"), "{json}");

    // Invalid bin counts are config errors naming the field.
    let err = EvaluateConfig::default()
        .with_calibration_bins(1)
        .validate()
        .unwrap_err()
        .to_string();
    assert!(err.contains("calibration_bins"), "{err}");
    assert!(EvaluateConfig::default()
        .with_calibration_bins(51)
        .validate()
        .is_err());
}

#[test]
fn single_class_pr_auc_and_calibration_are_flagged() {
    // Only class 1 present: ROC AUC n/a, PR AUC 1 by construction
    // for class 1 / n/a for class 0, Brier and calibration still
    // compute — and the notes say not to read skill into it.
    let dataset =
        Dataset::classification(vec![vec![1.0], vec![2.0], vec![3.0]], vec![1, 1, 1]).unwrap();
    let report = evaluate_with_predictor(
        |rows: &[Vec<f32>]| Ok(rows.iter().map(|r| vec![-r[0], r[0]]).collect()),
        &dataset,
        &names(&["neg", "pos"]),
        &names(&["x"]),
        &EvaluateConfig::default(),
    )
    .unwrap();
    let metrics = report.classification.as_ref().unwrap();
    assert_eq!(metrics.roc_auc_macro_ovr, None);
    assert_eq!(metrics.pr_auc_per_class, vec![None, Some(1.0)]);
    assert_eq!(metrics.pr_auc_macro_ovr, Some(1.0));
    assert_eq!(metrics.pr_auc_classes_defined, 1);
    assert!(metrics.brier_score.unwrap().is_finite());
    assert!(metrics.calibration.is_some());
    assert!(
        report
            .notes
            .iter()
            .any(|note| note.contains("PR AUC (average precision) is 1 by construction")),
        "{:?}",
        report.notes
    );
    let json = report.to_json();
    assert!(json.contains("\"pr_auc_per_class\":[null,1]"), "{json}");
    assert!(!json.contains("NaN"), "{json}");
    assert!(!report.to_text().contains("NaN"));
}
