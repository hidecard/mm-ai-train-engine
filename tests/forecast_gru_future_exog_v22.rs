//! GRU future exogenous inputs (v2.2): the GRU sequence extends over
//! the horizon with known exogenous values and a 0.0-normalized
//! (training-mean) target placeholder. Training, prediction,
//! intervals, dispatch/config APIs, GGUF round-trip, validation.

use mm_ai_train_engine::checkpoint::ForecastModelFile;
use mm_ai_train_engine::forecast::{
    train_forecast_multi, ForecastKind, ForecastModel, ForecastMultiConfig,
};
use mm_ai_train_engine::gguf::{
    forecast_from_gguf, forecast_gguf_bytes_quantized, parse_gguf_bytes, Quantization,
};

/// Driver `x` is a deterministic but hard-to-extrapolate pattern and
/// the target is contemporaneous: y_t = 2 * x_t. `z` is an unrelated
/// second exogenous column, so the target sits between the two
/// exogenous columns (slot mapping is exercised, not just append).
fn future_driven(n: usize) -> Vec<Vec<f32>> {
    let x: Vec<f32> = (0..n)
        .map(|t| {
            let h = (t as u64).wrapping_mul(2654435761) >> 24;
            (h % 200) as f32 / 50.0 - 2.0
        })
        .collect();
    let y: Vec<f32> = x.iter().map(|v| 2.0 * v).collect();
    let z: Vec<f32> = (0..n).map(|t| (0.1 * t as f32).sin()).collect();
    vec![x, y, z]
}

fn recent_rows(columns: &[Vec<f32>], start: usize, window: usize) -> Vec<Vec<f32>> {
    (0..window)
        .map(|t| columns.iter().map(|c| c[start + t]).collect())
        .collect()
}

fn model_file(model: ForecastModel) -> ForecastModelFile {
    ForecastModelFile {
        model,
        val_mae: 0.0,
        val_rmse: 0.0,
        naive_val_mae: 0.0,
        naive_val_rmse: 0.0,
        train_points: 240,
    }
}

#[test]
fn gru_future_exog_trains_predicts_and_uses_future_values() {
    let columns = future_driven(240);
    let (model, report) =
        ForecastModel::train_gru_multi_future_exog(&columns, 1, 4, 3, 12, 200, 0.01, 42).unwrap();
    assert_eq!(model.kind(), ForecastKind::Gru);
    assert_eq!(model.gru_hidden(), Some(12));
    assert!(model.future_exog());
    assert_eq!(model.sizes(), vec![4, 12, 3]);
    assert_eq!(model.input_dim(), 4 * 3 + 3 * 2);
    assert_eq!(model.exog_column_names(), ["col0", "col2"]);
    assert!(report.val_mae.is_finite() && report.final_loss.is_finite());
    assert!(model.calibration_windows().is_some());

    // Future driver x = [1, -1, 0.5] (z = 0) should pull the forecast
    // toward y ~= [2, -2, 1]; at minimum it must be finite, horizon
    // shaped, and clearly moved by the future values.
    let recent = recent_rows(&columns, 200, 4);
    let future = vec![vec![1.0, 0.0], vec![-1.0, 0.0], vec![0.5, 0.0]];
    let pred = model.predict_future_exog(&recent, &future).unwrap();
    assert_eq!(pred.len(), 3);
    assert!(pred.iter().all(|v| v.is_finite()), "{pred:?}");
    assert!(
        pred[0] > pred[1],
        "future driver must move forecast: {pred:?}"
    );

    let other = model
        .predict_future_exog(&recent, &vec![vec![-1.5, 0.0]; 3])
        .unwrap();
    let moved: f32 = pred
        .iter()
        .zip(&other)
        .map(|(a, b)| (a - b).abs())
        .sum::<f32>()
        / 3.0;
    assert!(
        moved > 0.2,
        "different future exog barely moved {pred:?} vs {other:?}"
    );

    // Column-major variant agrees exactly.
    let recent_columns: Vec<Vec<f32>> = columns.iter().map(|c| c[200..204].to_vec()).collect();
    assert_eq!(
        model
            .predict_future_exog_columns(&recent_columns, &future)
            .unwrap(),
        pred
    );

    // Intervals contain the point forecast.
    let rows = model
        .predict_future_exog_with_interval(&recent, &future, 90)
        .unwrap();
    assert_eq!(rows.len(), 3);
    for (row, &p) in rows.iter().zip(&pred) {
        assert_eq!(row.point, p);
        assert!(row.lower <= row.point && row.point <= row.upper, "{row:?}");
    }
    let rows = model
        .predict_future_exog_columns_with_interval(&recent_columns, &future, 80)
        .unwrap();
    assert!(rows
        .iter()
        .all(|r| r.lower <= r.point && r.point <= r.upper));

    // Plain predict paths error, never silently ignore the future.
    for err in [
        model.predict_multi(&recent).unwrap_err(),
        model.predict_multi_columns(&columns).unwrap_err(),
        model.predict_multi_with_interval(&recent, 90).unwrap_err(),
    ] {
        assert!(err.to_string().contains("future"), "{err}");
    }
    // Wrong future shape / non-finite values error.
    assert!(model.predict_future_exog(&recent, &future[..2]).is_err());
    assert!(model
        .predict_future_exog(&recent, &vec![vec![1.0]; 3])
        .is_err());
    assert!(model
        .predict_future_exog(&recent, &vec![vec![f32::NAN, 0.0]; 3])
        .is_err());
}

#[test]
fn gru_future_exog_dispatch_and_config_apis() {
    let columns = future_driven(160);
    let (model, _) = ForecastModel::train_multi_with_kind_future_exog(
        ForecastKind::Gru,
        &columns,
        1,
        4,
        3,
        &[8],
        10,
        0.01,
        3,
    )
    .unwrap();
    assert_eq!(model.kind(), ForecastKind::Gru);
    assert!(model.future_exog());
    // Exactly one GRU width, as for a plain GRU.
    for hidden in [&[][..], &[8, 8][..]] {
        let err = ForecastModel::train_multi_with_kind_future_exog(
            ForecastKind::Gru,
            &columns,
            1,
            4,
            3,
            hidden,
            5,
            0.01,
            3,
        )
        .unwrap_err();
        assert!(err.to_string().contains("exactly one width"), "{err}");
    }

    let f64_columns: Vec<Vec<f64>> = columns
        .iter()
        .map(|c| c.iter().map(|&v| v as f64).collect())
        .collect();
    let config = ForecastMultiConfig {
        kind: ForecastKind::Gru,
        window: 4,
        horizon: 3,
        hidden: vec![8],
        epochs: 10,
        future_exog: true,
        column_names: vec!["driver".into(), "target".into(), "other".into()],
        ..ForecastMultiConfig::default()
    };
    let (model, _) = train_forecast_multi(&f64_columns, 1, &config).unwrap();
    assert_eq!(model.kind(), ForecastKind::Gru);
    assert!(model.future_exog());
    assert_eq!(model.exog_column_names(), ["driver", "other"]);
    let recent = recent_rows(&columns, 100, 4);
    let pred = model
        .predict_future_exog(&recent, &vec![vec![0.5, 0.0]; 3])
        .unwrap();
    assert_eq!(pred.len(), 3);
    assert!(pred.iter().all(|v| v.is_finite()));
}

#[test]
fn gru_future_exog_gguf_round_trip() {
    let columns = future_driven(200);
    let (mut model, _) =
        ForecastModel::train_gru_multi_future_exog(&columns, 1, 4, 3, 8, 40, 0.01, 9).unwrap();
    model
        .set_column_names(vec!["driver".into(), "target".into(), "other".into()])
        .unwrap();
    let bytes =
        forecast_gguf_bytes_quantized(&model_file(model.clone()), Quantization::F32).unwrap();
    let parsed = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(
        parsed.metadata["mmte.forecast_future_exog"].as_bool(),
        Some(true)
    );
    assert_eq!(parsed.metadata["mmte.forecast_kind"].as_str(), Some("gru"));
    // Sizes metadata stays [window, hidden, horizon] for a GRU.
    assert_eq!(
        parsed.metadata["mmte.sizes"].as_u32_array(),
        Some(&[4, 8, 3][..])
    );
    let loaded = forecast_from_gguf(&parsed).unwrap().model;
    assert_eq!(loaded.kind(), ForecastKind::Gru);
    assert!(loaded.future_exog());
    assert_eq!(loaded.sizes(), model.sizes());
    assert_eq!(loaded.calibration_windows(), model.calibration_windows());

    let recent = recent_rows(&columns, 150, 4);
    let future = vec![vec![0.5, 0.1], vec![-0.5, 0.2], vec![1.5, -0.1]];
    let want = model.predict_future_exog(&recent, &future).unwrap();
    let got = loaded.predict_future_exog(&recent, &future).unwrap();
    for (g, w) in got.iter().zip(&want) {
        assert!((g - w).abs() < 1e-5, "loaded {got:?} vs original {want:?}");
    }
    // The loaded model still refuses plain prediction.
    assert!(loaded.predict_multi(&recent).is_err());
}

#[test]
fn gru_future_exog_validation_errors() {
    let columns = future_driven(120);
    // Fewer than 2 columns: no exogenous column.
    assert!(
        ForecastModel::train_gru_multi_future_exog(&columns[1..2], 0, 4, 3, 8, 5, 0.01, 3).is_err()
    );

    let (model, _) =
        ForecastModel::train_gru_multi_future_exog(&columns, 1, 4, 3, 8, 5, 0.01, 3).unwrap();
    let params = model.params().to_vec();

    // from_parts with future_exog but a single column is an error.
    let err = ForecastModel::from_parts_gru_multi_future_exog(
        4,
        3,
        &[0.0],
        &[1.0],
        0,
        Vec::new(),
        8,
        params.clone(),
        true,
    )
    .unwrap_err();
    assert!(err.to_string().contains("at least 2 columns"), "{err}");

    // The unroll cap covers window + horizon steps: 152 steps x 128^2
    // is over the cap even though the 24-step window alone is not.
    let err = ForecastModel::from_parts_gru_multi_future_exog(
        24,
        128,
        model.means(),
        model.stds(),
        1,
        Vec::new(),
        128,
        params.clone(),
        true,
    )
    .unwrap_err();
    assert!(err.to_string().contains("unroll cap"), "{err}");

    // Rebuilding the same model from parts predicts identically.
    let rebuilt = ForecastModel::from_parts_gru_multi_future_exog(
        model.window(),
        model.horizon(),
        model.means(),
        model.stds(),
        model.target_idx(),
        model.column_names().to_vec(),
        8,
        params,
        true,
    )
    .unwrap();
    assert!(rebuilt.future_exog());
    let recent = recent_rows(&columns, 80, 4);
    let future = vec![vec![0.5, 0.0]; 3];
    assert_eq!(
        rebuilt.predict_future_exog(&recent, &future).unwrap(),
        model.predict_future_exog(&recent, &future).unwrap()
    );
}
