//! Window-MLP forecasting: shapes, honest naive comparison, edge cases.

use mm_ai_train_engine::forecast::{
    mae, make_windows, naive_last_value, parse_series_csv, rmse, split_train_val, val_window_count,
    ForecastModel,
};

fn sine_series(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (i as f32 * std::f32::consts::TAU / 24.0).sin() * 10.0 + 50.0)
        .collect()
}

#[test]
fn windows_shape_and_content() {
    let series: Vec<f32> = (0..10).map(|i| i as f32).collect();
    let (inputs, targets) = make_windows(&series, 3, 2);
    assert_eq!(inputs.len(), 6);
    assert_eq!(targets.len(), 6);
    assert!(inputs.iter().all(|r| r.len() == 3));
    assert!(targets.iter().all(|r| r.len() == 2));
    assert_eq!(inputs[0], vec![0.0, 1.0, 2.0]);
    assert_eq!(targets[0], vec![3.0, 4.0]);
    assert_eq!(inputs[5], vec![5.0, 6.0, 7.0]);
    assert_eq!(targets[5], vec![8.0, 9.0]);
    // Too short / degenerate sizes yield empty, not a panic.
    assert_eq!(make_windows(&series[..4], 3, 2), (vec![], vec![]));
    assert_eq!(make_windows(&series, 0, 2), (vec![], vec![]));
    assert_eq!(make_windows(&series, 3, 0), (vec![], vec![]));
}

#[test]
fn split_is_last_twenty_percent_in_time_order() {
    assert_eq!(val_window_count(100), 20);
    assert_eq!(val_window_count(5), 1);
    assert_eq!(val_window_count(1), 0);
    let inputs: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32]).collect();
    let targets: Vec<Vec<f32>> = (0..10).map(|i| vec![i as f32 + 100.0]).collect();
    let (train_x, train_y, val_x, val_y) = split_train_val(inputs, targets);
    assert_eq!(train_x.len(), 8);
    assert_eq!(val_x, vec![vec![8.0], vec![9.0]]);
    assert_eq!(train_y[7], vec![107.0]);
    assert_eq!(val_y, vec![vec![108.0], vec![109.0]]);
}

#[test]
fn metrics_and_naive_baseline() {
    let targets = vec![vec![1.0, 3.0], vec![5.0, 5.0]];
    let preds = vec![vec![2.0, 3.0], vec![3.0, 5.0]];
    assert!((mae(&preds, &targets).unwrap() - 0.75).abs() < 1e-6);
    assert!((rmse(&preds, &targets).unwrap() - 1.25f32.sqrt()).abs() < 1e-6);
    assert!(mae(&preds, &targets[..1]).is_err());
    assert_eq!(
        naive_last_value(&[vec![1.0, 7.0], vec![2.0]], 3),
        vec![vec![7.0, 7.0, 7.0], vec![2.0, 2.0, 2.0]]
    );
}

#[test]
fn sine_forecast_beats_naive_on_validation() {
    let series = sine_series(480);
    let (model, report) = ForecastModel::train(&series, 24, 6, &[64, 32], 300, 0.01, 42).unwrap();
    assert_eq!(model.window(), 24);
    assert_eq!(model.horizon(), 6);
    assert_eq!(model.sizes(), vec![24, 64, 32, 6]);
    assert!(
        report.val_mae < report.naive_val_mae,
        "val MAE {} must beat naive {} (report {report:?})",
        report.val_mae,
        report.naive_val_mae
    );
    assert!(report.val_rmse < report.naive_val_rmse, "{report:?}");
    assert!(report.train_mae.is_finite() && report.final_loss.is_finite());
    // Mean/std come from the training portion (~50 / ~7 for this series).
    assert!((model.mean() - 50.0).abs() < 2.0, "mean {}", model.mean());
    assert!(
        model.std() > 5.0 && model.std() < 9.0,
        "std {}",
        model.std()
    );

    let forecast = model.predict(&series).unwrap();
    assert_eq!(forecast.len(), 6);
    assert!(forecast.iter().all(|v| v.is_finite()));
    // Extra history is ignored; exactly `window` values also works.
    assert_eq!(
        model.predict(&series[series.len() - 24..]).unwrap(),
        forecast
    );
    assert!(model.predict(&series[..10]).is_err());
}

#[test]
fn constant_series_forecasts_the_constant() {
    let series = vec![5.0f32; 200];
    let (model, report) = ForecastModel::train(&series, 12, 4, &[16], 100, 0.01, 7).unwrap();
    assert!(model.std() >= 1e-6);
    assert_eq!(report.naive_val_mae, 0.0);
    let forecast = model.predict(&series).unwrap();
    assert_eq!(forecast.len(), 4);
    for v in forecast {
        assert!((v - 5.0).abs() < 0.1, "constant forecast {v}");
    }
}

#[test]
fn too_short_and_non_finite_are_errors() {
    // window 24 + horizon 6 needs at least 34 values.
    let short = sine_series(33);
    assert!(ForecastModel::train(&short, 24, 6, &[16], 10, 0.01, 1).is_err());
    assert!(ForecastModel::train(&[], 4, 2, &[16], 10, 0.01, 1).is_err());

    let mut with_nan = sine_series(200);
    with_nan[50] = f32::NAN;
    assert!(ForecastModel::train(&with_nan, 12, 4, &[16], 10, 0.01, 1).is_err());
    let mut with_inf = sine_series(200);
    with_inf[0] = f32::INFINITY;
    assert!(ForecastModel::train(&with_inf, 12, 4, &[16], 10, 0.01, 1).is_err());

    let series = sine_series(200);
    assert!(ForecastModel::train(&series, 0, 4, &[16], 10, 0.01, 1).is_err());
    assert!(ForecastModel::train(&series, 513, 4, &[16], 10, 0.01, 1).is_err());
    assert!(ForecastModel::train(&series, 12, 129, &[16], 10, 0.01, 1).is_err());
    assert!(ForecastModel::train(&series, 12, 4, &[0], 10, 0.01, 1).is_err());
    assert!(ForecastModel::train(&series, 12, 4, &[16], 0, 0.01, 1).is_err());
    assert!(ForecastModel::train(&series, 12, 4, &[16], 10, 0.0, 1).is_err());
    assert!(ForecastModel::train(&series, 12, 4, &[16], 10, f32::NAN, 1).is_err());
}

#[test]
fn training_is_deterministic_for_a_seed() {
    let series = sine_series(240);
    let (a, report_a) = ForecastModel::train(&series, 24, 6, &[32], 60, 0.01, 99).unwrap();
    let (b, report_b) = ForecastModel::train(&series, 24, 6, &[32], 60, 0.01, 99).unwrap();
    assert_eq!(report_a, report_b);
    assert_eq!(a.predict(&series).unwrap(), b.predict(&series).unwrap());
    for (pa, pb) in a.params().iter().zip(b.params()) {
        assert_eq!(pa.data, pb.data);
    }
}

#[test]
fn predict_rejects_non_finite_recent() {
    let series = sine_series(200);
    let (model, _) = ForecastModel::train(&series, 12, 3, &[16], 20, 0.01, 3).unwrap();
    let mut recent = series[series.len() - 12..].to_vec();
    recent[5] = f32::NAN;
    assert!(model.predict(&recent).is_err());
    assert_eq!(model.predict(&series).unwrap().len(), 3);
}

#[test]
fn parse_series_csv_variants() {
    assert_eq!(
        parse_series_csv("value\n1.5\n2.5\n3\n", None).unwrap(),
        vec![1.5, 2.5, 3.0]
    );
    assert_eq!(
        parse_series_csv("1.5\n2.5\n3\n", None).unwrap(),
        vec![1.5, 2.5, 3.0]
    );
    assert_eq!(
        parse_series_csv("date,sales\n2026-01-01,10\n2026-01-02,12\n", Some("sales")).unwrap(),
        vec![10.0, 12.0]
    );
    // Multi-column without a column name must not guess.
    assert!(parse_series_csv("a,b\n1,2\n", None).is_err());
    assert!(parse_series_csv("a,b\n1,2\n", Some("missing")).is_err());
    assert!(parse_series_csv("value\nNaN\n", None).is_err());
    assert!(parse_series_csv("", None).is_err());
}
