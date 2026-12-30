//! Prediction intervals (split-conformal style) + future exogenous
//! inputs: quantile math, ordering, old-model errors, GGUF round-trip,
//! future-exog learning + validation, CLI end-to-end.

use std::path::PathBuf;
use std::process::Command;

use mm_ai_train_engine::checkpoint::ForecastModelFile;
use mm_ai_train_engine::forecast::{
    calibrate_intervals, conformal_half_width, parse_future_exog_csv, ForecastKind, ForecastModel,
    IntervalCalibration,
};
use mm_ai_train_engine::gguf::{
    forecast_from_gguf, forecast_gguf_bytes_quantized, parse_gguf_bytes, Quantization,
};
use mm_ai_train_engine::nn::{Activation, Mlp};
use mm_ai_train_engine::rng::Rng;

fn sine_series(n: usize) -> Vec<f32> {
    (0..n)
        .map(|t| 10.0 + 3.0 * (0.3 * t as f32).sin() + 0.01 * t as f32)
        .collect()
}

/// Exogenous `x` is a deterministic but hard-to-extrapolate pattern and
/// the target is contemporaneous: y_t = 2 * x_t. Without future x the
/// horizon values are essentially unknown; with future x they are exact.
fn future_driven(n: usize) -> (Vec<f32>, Vec<f32>) {
    let x: Vec<f32> = (0..n)
        .map(|t| {
            let h = (t as u64).wrapping_mul(2654435761) >> 24;
            (h % 200) as f32 / 50.0 - 2.0
        })
        .collect();
    let y: Vec<f32> = x.iter().map(|v| 2.0 * v).collect();
    (x, y)
}

fn model_file(model: ForecastModel) -> ForecastModelFile {
    ForecastModelFile {
        model,
        val_mae: 0.0,
        val_rmse: 0.0,
        naive_val_mae: 0.0,
        naive_val_rmse: 0.0,
        train_points: 100,
    }
}

#[test]
fn conformal_quantile_math_on_known_residuals() {
    // n=10, residuals 1..=10: rank ceil(11*level) capped at 10.
    let r: Vec<f32> = (1..=10).map(|v| v as f32).collect();
    assert_eq!(conformal_half_width(&r, 80).unwrap(), 9.0);
    assert_eq!(conformal_half_width(&r, 90).unwrap(), 10.0);
    assert_eq!(conformal_half_width(&r, 95).unwrap(), 10.0);
    // n=19, residuals 1..=19: ranks 16 / 18 / 19.
    let r: Vec<f32> = (1..=19).map(|v| v as f32).collect();
    assert_eq!(conformal_half_width(&r, 80).unwrap(), 16.0);
    assert_eq!(conformal_half_width(&r, 90).unwrap(), 18.0);
    assert_eq!(conformal_half_width(&r, 95).unwrap(), 19.0);
    // Order of input does not matter; single residual is its own width.
    assert_eq!(conformal_half_width(&[5.0, 1.0, 3.0], 80).unwrap(), 5.0);
    assert_eq!(conformal_half_width(&[2.5], 95).unwrap(), 2.5);
    // Errors: unsupported level, empty, negative, non-finite.
    assert!(conformal_half_width(&r, 85).is_err());
    assert!(conformal_half_width(&[], 90).is_err());
    assert!(conformal_half_width(&[-1.0], 90).is_err());
    assert!(conformal_half_width(&[f32::NAN], 90).is_err());
}

#[test]
fn calibrate_intervals_per_step_widths() {
    // 19 windows, horizon 2: step 0 residual = i, step 1 residual = 2i.
    let targets: Vec<Vec<f32>> = (0..19).map(|_| vec![0.0, 0.0]).collect();
    let preds: Vec<Vec<f32>> = (1..=19).map(|i| vec![i as f32, 2.0 * i as f32]).collect();
    let cal = calibrate_intervals(&preds, &targets).unwrap();
    assert_eq!(cal.windows(), 19);
    assert_eq!(cal.horizon(), 2);
    assert_eq!(cal.half_widths(80).unwrap(), [16.0, 32.0]);
    assert_eq!(cal.half_widths(90).unwrap(), [18.0, 36.0]);
    assert_eq!(cal.half_widths(95).unwrap(), [19.0, 38.0]);
    assert_eq!(cal.mean_half_width(90).unwrap(), 27.0);
    assert!(cal.half_widths(50).is_err());
    // Stored-parts validation: ordering / lengths / windows.
    assert!(IntervalCalibration::new(0, vec![1.0], vec![1.0], vec![1.0]).is_err());
    assert!(IntervalCalibration::new(5, vec![2.0], vec![1.0], vec![3.0]).is_err());
    assert!(IntervalCalibration::new(5, vec![1.0, 1.0], vec![1.0], vec![1.0]).is_err());
    assert!(IntervalCalibration::new(5, vec![-1.0], vec![1.0], vec![1.0]).is_err());
}

#[test]
fn trained_intervals_contain_point_and_widen_with_level() {
    let series = sine_series(200);
    let (model, _report) = ForecastModel::train(&series, 12, 4, &[16], 60, 0.01, 42).unwrap();
    let windows = model.calibration_windows().expect("trained = calibrated");
    assert!(windows >= 1, "calibration windows {windows}");
    let recent = &series[series.len() - 12..];
    let point = model.predict(recent).unwrap();
    let mut prev_widths = vec![0.0f32; 4];
    for level in [80u8, 90, 95] {
        let rows = model.predict_with_interval(recent, level).unwrap();
        assert_eq!(rows.len(), 4);
        for (step, row) in rows.iter().enumerate() {
            assert_eq!(row.point, point[step]);
            assert!(row.lower <= row.point && row.point <= row.upper, "{row:?}");
            let width = row.upper - row.lower;
            assert!(width >= prev_widths[step], "level {level} step {step}");
            prev_widths[step] = width;
        }
        assert_eq!(
            model.interval_half_widths(level).unwrap().len(),
            4,
            "per-step widths"
        );
    }
    // Unsupported level is a clear error everywhere.
    let err = model.predict_with_interval(recent, 85).unwrap_err();
    assert!(err.to_string().contains("80, 90, or 95"), "{err}");
    assert!(model.interval_half_widths(99).is_err());
    // GRU models calibrate too.
    let (gru, _) = ForecastModel::train_gru(&series, 8, 3, 8, 5, 0.01, 7).unwrap();
    assert!(gru.calibration_windows().is_some());
    let rows = gru.predict_with_interval(&series[..8], 90).unwrap();
    assert!(rows
        .iter()
        .all(|r| r.lower <= r.point && r.point <= r.upper));
}

#[test]
fn uncalibrated_model_interval_is_clear_error() {
    // Built from parts = like a pre-interval GGUF load: no calibration.
    let mlp = Mlp::new(&[4, 3], Activation::Tanh, &mut Rng::new(1)).unwrap();
    let model = ForecastModel::from_parts(4, 3, 0.0, 1.0, mlp).unwrap();
    assert_eq!(model.calibration_windows(), None);
    assert!(!model.future_exog());
    let err = model
        .predict_with_interval(&[1.0, 2.0, 3.0, 4.0], 90)
        .unwrap_err();
    assert!(err.to_string().contains("retrain"), "{err}");
    // Plain predict still works.
    assert_eq!(model.predict(&[1.0, 2.0, 3.0, 4.0]).unwrap().len(), 3);
}

#[test]
fn future_exog_learns_contemporaneous_driver() {
    let (x, y) = future_driven(320);
    let columns = vec![x.clone(), y.clone()];
    // Linear model: y_step = 2 * future_x_step is exactly representable.
    let (model, report) =
        ForecastModel::train_multi_future_exog(&columns, 1, 4, 3, &[], 400, 0.01, 42).unwrap();
    assert!(model.future_exog());
    assert_eq!(model.input_dim(), 4 * 2 + 3 * 1);
    assert_eq!(model.exog_column_names(), ["col0"]);
    assert!(model.calibration_windows().is_some());

    let (plain, plain_report) =
        ForecastModel::train_multi(&columns, 1, 4, 3, &[], 400, 0.01, 42).unwrap();
    assert!(!plain.future_exog());
    assert!(
        report.val_mae < plain_report.val_mae * 0.4,
        "future val MAE {} vs plain {}",
        report.val_mae,
        plain_report.val_mae
    );
    assert!(report.val_mae < 0.35, "future val MAE {}", report.val_mae);

    // Sensible prediction: future x = [1, -1, 0.5] -> y ~= [2, -2, 1].
    let recent: Vec<Vec<f32>> = (0..4).map(|t| vec![x[300 + t], y[300 + t]]).collect();
    let future = vec![vec![1.0], vec![-1.0], vec![0.5]];
    let pred = model.predict_future_exog(&recent, &future).unwrap();
    for (got, want) in pred.iter().zip([2.0, -2.0, 1.0]) {
        assert!((got - want).abs() < 0.6, "pred {pred:?}");
    }
    // Intervals work with future-exog predict and contain the point.
    let rows = model
        .predict_future_exog_with_interval(&recent, &future, 90)
        .unwrap();
    for (row, &p) in rows.iter().zip(&pred) {
        assert_eq!(row.point, p);
        assert!(row.lower <= row.point && row.point <= row.upper);
    }
}

#[test]
fn future_exog_validation_errors() {
    let (x, y) = future_driven(200);
    let columns = vec![x.clone(), y.clone()];
    let (model, _) =
        ForecastModel::train_multi_future_exog(&columns, 1, 4, 3, &[8], 20, 0.01, 3).unwrap();
    let recent: Vec<Vec<f32>> = (0..4).map(|t| vec![x[t], y[t]]).collect();

    // Plain predict paths must error, never silently ignore.
    for err in [
        model.predict_multi(&recent).unwrap_err(),
        model.predict_multi_columns(&columns).unwrap_err(),
        model.predict_multi_with_interval(&recent, 90).unwrap_err(),
    ] {
        assert!(err.to_string().contains("future"), "{err}");
    }
    // Wrong future shape / non-finite.
    assert!(model
        .predict_future_exog(&recent, &vec![vec![1.0]; 2])
        .is_err());
    assert!(model
        .predict_future_exog(&recent, &vec![vec![1.0, 2.0]; 3])
        .is_err());
    assert!(model
        .predict_future_exog(&recent, &vec![vec![f32::NAN]; 3])
        .is_err());
    // Future predict on a plain model errors.
    let (plain, _) = ForecastModel::train_multi(&columns, 1, 4, 3, &[8], 5, 0.01, 3).unwrap();
    let err = plain
        .predict_future_exog(&recent, &vec![vec![1.0]; 3])
        .unwrap_err();
    assert!(err.to_string().contains("not trained with future"), "{err}");
    // GRU + future-exog trains (sequence extends over the horizon);
    // a wrong hidden-width count is still a clear error, as is a
    // single column.
    let (gru, _) = ForecastModel::train_multi_with_kind_future_exog(
        ForecastKind::Gru,
        &columns,
        1,
        4,
        3,
        &[8],
        5,
        0.01,
        3,
    )
    .unwrap();
    assert!(gru.future_exog());
    let err = ForecastModel::train_multi_with_kind_future_exog(
        ForecastKind::Gru,
        &columns,
        1,
        4,
        3,
        &[8, 8],
        5,
        0.01,
        3,
    )
    .unwrap_err();
    assert!(err.to_string().contains("exactly one width"), "{err}");
    assert!(
        ForecastModel::train_multi_future_exog(&[y.clone()], 0, 4, 3, &[8], 5, 0.01, 3).is_err()
    );
}

#[test]
fn parse_future_exog_csv_validation() {
    let names = vec!["temp".to_string(), "rain".to_string()];
    // Any header order; rows come back in `names` order.
    let rows = parse_future_exog_csv("rain,temp\n1,10\n2,20\n3,30\n", &names, 3).unwrap();
    assert_eq!(
        rows,
        vec![vec![10.0, 1.0], vec![20.0, 2.0], vec![30.0, 3.0]]
    );
    // Wrong row count, missing/extra/duplicate names, non-finite.
    assert!(parse_future_exog_csv("temp,rain\n1,2\n", &names, 3).is_err());
    assert!(parse_future_exog_csv("temp\n1\n2\n3\n", &names, 3).is_err());
    assert!(parse_future_exog_csv("temp,rain,snow\n1,2,3\n1,2,3\n1,2,3\n", &names, 3).is_err());
    assert!(parse_future_exog_csv("temp,temp\n1,2\n1,2\n1,2\n", &names, 3).is_err());
    assert!(parse_future_exog_csv("temp,rain\n1,NaN\n1,2\n1,2\n", &names, 3).is_err());
}

#[test]
fn gguf_round_trip_preserves_intervals_and_future_flag() {
    let (x, y) = future_driven(240);
    let columns = vec![x.clone(), y.clone()];
    let (mut model, _) =
        ForecastModel::train_multi_future_exog(&columns, 1, 4, 3, &[8], 60, 0.01, 9).unwrap();
    model
        .set_column_names(vec!["driver".into(), "target".into()])
        .unwrap();
    let bytes =
        forecast_gguf_bytes_quantized(&model_file(model.clone()), Quantization::F32).unwrap();
    let parsed = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(
        parsed.metadata["mmte.forecast_future_exog"].as_bool(),
        Some(true)
    );
    assert!(parsed.metadata.contains_key("mmte.forecast_interval_q90"));
    let loaded = forecast_from_gguf(&parsed).unwrap().model;
    assert!(loaded.future_exog());
    assert_eq!(loaded.calibration_windows(), model.calibration_windows());
    for level in [80u8, 90, 95] {
        assert_eq!(
            loaded.interval_half_widths(level).unwrap(),
            model.interval_half_widths(level).unwrap()
        );
    }
    let recent: Vec<Vec<f32>> = (0..4).map(|t| vec![x[200 + t], y[200 + t]]).collect();
    let future = vec![vec![0.5], vec![-0.5], vec![1.5]];
    assert_eq!(
        loaded.predict_future_exog(&recent, &future).unwrap(),
        model.predict_future_exog(&recent, &future).unwrap()
    );

    // Old-style file (no interval/future keys): loads, plain predict
    // works, interval errors asking for a retrain.
    let mlp = Mlp::new(&[4, 3], Activation::Tanh, &mut Rng::new(1)).unwrap();
    let old = ForecastModel::from_parts(4, 3, 0.0, 1.0, mlp).unwrap();
    let bytes = forecast_gguf_bytes_quantized(&model_file(old), Quantization::F32).unwrap();
    let parsed = parse_gguf_bytes(&bytes).unwrap();
    assert!(!parsed.metadata.contains_key("mmte.forecast_interval_q90"));
    assert!(!parsed.metadata.contains_key("mmte.forecast_future_exog"));
    let loaded = forecast_from_gguf(&parsed).unwrap().model;
    assert!(!loaded.future_exog());
    assert_eq!(loaded.calibration_windows(), None);
    assert_eq!(loaded.predict(&[1.0, 2.0, 3.0, 4.0]).unwrap().len(), 3);
    let err = loaded
        .predict_with_interval(&[1.0, 2.0, 3.0, 4.0], 90)
        .unwrap_err();
    assert!(err.to_string().contains("retrain"), "{err}");
}

// ------------------------------------------------------------- CLI

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mm-ai-train")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-forecast-interval-{}-{tag}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn run(args: &[&str]) -> (bool, String) {
    let output = Command::new(bin()).args(args).output().unwrap();
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    (output.status.success(), text)
}

#[test]
fn cli_future_exog_and_interval_end_to_end() {
    let dir = temp_dir("e2e");
    let (x, y) = future_driven(240);
    let mut csv = String::from("driver,target\n");
    for t in 0..240 {
        csv.push_str(&format!("{},{}\n", x[t], y[t]));
    }
    let data = dir.join("data.csv");
    std::fs::write(&data, csv).unwrap();
    let model = dir.join("future.gguf");

    let (ok, out) = run(&[
        "train-forecast",
        "--data",
        data.to_str().unwrap(),
        "--columns",
        "driver,target",
        "--target",
        "target",
        "--future-exog",
        "--window",
        "4",
        "--horizon",
        "3",
        "--hidden",
        "8",
        "--epochs",
        "60",
        "--out",
        model.to_str().unwrap(),
    ]);
    assert!(ok, "train --future-exog failed: {out}");
    assert!(out.contains("interval calibration:"), "{out}");
    assert!(out.contains("future-exog model"), "{out}");

    // Predict without --future-data: clear error.
    let (ok, out) = run(&[
        "predict-forecast",
        "--model",
        model.to_str().unwrap(),
        "--data",
        data.to_str().unwrap(),
    ]);
    assert!(!ok && out.contains("--future-data"), "{out}");

    // Wrong future file (row count / names): clear errors.
    let bad = dir.join("bad.csv");
    std::fs::write(&bad, "driver\n1.0\n").unwrap();
    let (ok, out) = run(&[
        "predict-forecast",
        "--model",
        model.to_str().unwrap(),
        "--data",
        data.to_str().unwrap(),
        "--future-data",
        bad.to_str().unwrap(),
    ]);
    assert!(!ok && out.contains("future-exog csv"), "{out}");
    std::fs::write(&bad, "wrong\n1.0\n2.0\n3.0\n").unwrap();
    let (ok, out) = run(&[
        "predict-forecast",
        "--model",
        model.to_str().unwrap(),
        "--data",
        data.to_str().unwrap(),
        "--future-data",
        bad.to_str().unwrap(),
    ]);
    assert!(!ok && out.contains("driver"), "{out}");

    // Good future file + interval.
    let future = dir.join("future.csv");
    std::fs::write(&future, "driver\n1.0\n-1.0\n0.5\n").unwrap();
    let (ok, out) = run(&[
        "predict-forecast",
        "--model",
        model.to_str().unwrap(),
        "--data",
        data.to_str().unwrap(),
        "--future-data",
        future.to_str().unwrap(),
        "--interval",
        "90",
    ]);
    assert!(ok, "predict --future-data --interval failed: {out}");
    assert!(out.contains("90% interval"), "{out}");
    assert!(out.contains("step 1:") && out.contains('['), "{out}");
    assert!(out.contains("step 3:"), "{out}");

    // Invalid interval value.
    let (ok, out) = run(&[
        "predict-forecast",
        "--model",
        model.to_str().unwrap(),
        "--data",
        data.to_str().unwrap(),
        "--future-data",
        future.to_str().unwrap(),
        "--interval",
        "85",
    ]);
    assert!(!ok && out.contains("--interval"), "{out}");

    // GRU + --future-exog trains; univariate + --future-exog errors.
    let (ok, out) = run(&[
        "train-forecast",
        "--data",
        data.to_str().unwrap(),
        "--columns",
        "driver,target",
        "--target",
        "target",
        "--future-exog",
        "--model",
        "gru",
        "--window",
        "4",
        "--horizon",
        "3",
        "--hidden",
        "8",
        "--epochs",
        "2",
        "--out",
        dir.join("gru.gguf").to_str().unwrap(),
    ]);
    assert!(ok && out.contains("future-exog model"), "{out}");
    let (ok, out) = run(&[
        "train-forecast",
        "--data",
        data.to_str().unwrap(),
        "--column",
        "target",
        "--future-exog",
        "--window",
        "4",
        "--horizon",
        "3",
        "--epochs",
        "2",
        "--out",
        dir.join("uni.gguf").to_str().unwrap(),
    ]);
    assert!(
        !ok && out.contains("--future-exog needs --columns"),
        "{out}"
    );
}

#[test]
fn cli_interval_on_old_model_errors() {
    // Save an uncalibrated (pre-interval style) model via the library,
    // then ask the CLI for an interval.
    let dir = temp_dir("old");
    let mlp = Mlp::new(&[4, 3], Activation::Tanh, &mut Rng::new(1)).unwrap();
    let old = ForecastModel::from_parts(4, 3, 0.0, 1.0, mlp).unwrap();
    let path = dir.join("old.gguf");
    mm_ai_train_engine::gguf::save_forecast_gguf(&path, &model_file(old)).unwrap();
    let (ok, out) = run(&[
        "predict-forecast",
        "--model",
        path.to_str().unwrap(),
        "--input",
        "1,2,3,4",
        "--interval",
        "90",
    ]);
    assert!(!ok && out.contains("retrain"), "{out}");
    // Without --interval it still predicts.
    let (ok, out) = run(&[
        "predict-forecast",
        "--model",
        path.to_str().unwrap(),
        "--input",
        "1,2,3,4",
    ]);
    assert!(ok && out.contains("forecast (next 3 values)"), "{out}");
}
