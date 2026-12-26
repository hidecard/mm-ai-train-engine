//! Multivariate forecasting: target depends on a driver column, width
//! validation, GGUF round-trip (F32 + Q8/Q4), old univariate GGUF compat.

use mm_ai_train_engine::checkpoint::ForecastModelFile;
use mm_ai_train_engine::forecast::{
    parse_series_csv_multi, train_forecast_multi, ForecastKind, ForecastModel, ForecastMultiConfig,
    MAX_COLUMNS,
};
use mm_ai_train_engine::gguf::{
    forecast_from_gguf, forecast_gguf_bytes_quantized, parse_gguf_bytes, MetaValue, Quantization,
};

/// Driver `x` on a large scale (~500 +/- 140) and target `y` (~10 +/- 3)
/// driven by `x` two steps earlier: y_t = 10 + 0.02*(x_{t-2}-500)
/// + 0.3*sin(0.2t). With horizon 2 both forecast steps are determined by
/// driver values inside the window, so a model that uses the driver
/// column must beat naive last-value repeat; per-column normalization is
/// what makes the 100x scale difference trainable at all.
fn driver_target(n: usize) -> (Vec<f32>, Vec<f32>) {
    let x: Vec<f32> = (0..n)
        .map(|t| 500.0 + 100.0 * (0.31 * t as f32).sin() + 40.0 * (0.073 * t as f32 + 1.0).sin())
        .collect();
    let y: Vec<f32> = (0..n)
        .map(|t| {
            let lagged = if t >= 2 { x[t - 2] } else { 500.0 };
            10.0 + 0.02 * (lagged - 500.0) + 0.3 * (0.2 * t as f32).sin()
        })
        .collect();
    (x, y)
}

fn rows(x: &[f32], y: &[f32]) -> Vec<Vec<f32>> {
    x.iter().zip(y).map(|(&a, &b)| vec![a, b]).collect()
}

fn model_file(model: ForecastModel, val_mae: f32, naive_val_mae: f32) -> ForecastModelFile {
    ForecastModelFile {
        model,
        val_mae: val_mae as f64,
        val_rmse: 0.0,
        naive_val_mae: naive_val_mae as f64,
        naive_val_rmse: 0.0,
        train_points: 400,
    }
}

#[test]
fn mlp_multi_beats_naive_using_driver_column() {
    let (x, y) = driver_target(400);
    let columns = vec![x.clone(), y.clone()];
    let (model, report) =
        ForecastModel::train_multi(&columns, 1, 12, 2, &[32], 300, 0.01, 42).unwrap();

    assert_eq!(model.kind(), ForecastKind::Mlp);
    assert_eq!(model.n_columns(), 2);
    assert_eq!(model.target_idx(), 1);
    assert!(model.is_multivariate());
    assert_eq!(model.input_dim(), 24);
    assert_eq!(model.sizes(), vec![24, 32, 2]);
    assert_eq!(model.column_names(), ["col0", "col1"]);
    assert_eq!(model.target_name(), Some("col1"));
    // Per-column stats: driver ~500/large std, target ~10/small std, and
    // mean()/std() are the target column's.
    assert!(
        (model.means()[0] - 500.0).abs() < 30.0,
        "{}",
        model.means()[0]
    );
    assert!(model.stds()[0] > 50.0, "{}", model.stds()[0]);
    assert!(
        (model.means()[1] - 10.0).abs() < 1.0,
        "{}",
        model.means()[1]
    );
    assert!(model.stds()[1] < 5.0, "{}", model.stds()[1]);
    assert_eq!(model.mean(), model.means()[1]);
    assert_eq!(model.std(), model.stds()[1]);

    assert!(
        report.val_mae < report.naive_val_mae * 0.6,
        "val_mae {} should clearly beat naive {}",
        report.val_mae,
        report.naive_val_mae
    );
    assert!(report.val_rmse < report.naive_val_rmse);
    assert!(report.train_mae.is_finite() && report.final_loss.is_finite());

    // All three predict shapes agree; extra older rows are ignored.
    let recent = rows(&x, &y);
    let by_rows = model.predict_multi(&recent).unwrap();
    assert_eq!(by_rows.len(), 2);
    assert_eq!(
        by_rows,
        model.predict_multi(&recent[recent.len() - 12..]).unwrap()
    );
    let flat: Vec<f32> = recent.iter().flatten().copied().collect();
    assert_eq!(by_rows, model.predict_multi_flat(&flat).unwrap());
    assert_eq!(by_rows, model.predict_multi_columns(&columns).unwrap());
    // Forecast is in target units (~10), not driver units (~500).
    assert!(
        by_rows.iter().all(|v| (v - 10.0).abs() < 6.0),
        "{by_rows:?}"
    );
}

#[test]
fn gru_multi_trains_and_predicts() {
    let (x, y) = driver_target(320);
    let columns = vec![x.clone(), y.clone()];
    let (model, report) =
        ForecastModel::train_gru_multi(&columns, 1, 12, 2, 16, 120, 0.01, 7).unwrap();
    assert_eq!(model.kind(), ForecastKind::Gru);
    assert_eq!(model.gru_hidden(), Some(16));
    assert_eq!(model.sizes(), vec![12, 16, 2]);
    // Gate input weights are [columns, hidden].
    let w_z = model.params().iter().find(|p| p.name == "gru.w_z").unwrap();
    assert_eq!(w_z.shape, vec![2, 16]);
    assert!(
        report.val_mae < report.naive_val_mae,
        "gru val_mae {} vs naive {}",
        report.val_mae,
        report.naive_val_mae
    );
    let pred = model.predict_multi(&rows(&x, &y)).unwrap();
    assert_eq!(pred.len(), 2);
    assert!(pred.iter().all(|v| v.is_finite() && (v - 10.0).abs() < 6.0));
}

#[test]
fn predict_width_validation() {
    let (x, y) = driver_target(200);
    let columns = vec![x.clone(), y.clone()];
    let (mut model, _) =
        ForecastModel::train_multi(&columns, 1, 12, 2, &[16], 30, 0.01, 1).unwrap();
    model
        .set_column_names(vec!["driver".into(), "sales".into()])
        .unwrap();
    assert_eq!(model.target_name(), Some("sales"));

    // Wrong row width (too narrow / too wide), too few rows, non-finite.
    let narrow: Vec<Vec<f32>> = y.iter().map(|&v| vec![v]).collect();
    let err = model.predict_multi(&narrow).unwrap_err().to_string();
    assert!(err.contains("expected 2 columns"), "{err}");
    assert!(err.contains("driver"), "{err}");
    let wide: Vec<Vec<f32>> = rows(&x, &y)
        .into_iter()
        .map(|mut r| {
            r.push(0.0);
            r
        })
        .collect();
    assert!(model.predict_multi(&wide).is_err());
    assert!(model.predict_multi(&rows(&x, &y)[..5]).is_err());
    let mut bad = rows(&x, &y);
    let last = bad.len() - 1;
    bad[last][0] = f32::NAN;
    assert!(model.predict_multi(&bad).is_err());
    // Flat buffer not a multiple of the column count.
    assert!(model.predict_multi_flat(&[1.0, 2.0, 3.0]).is_err());
    // Column-major with the wrong column count / ragged lengths.
    assert!(model.predict_multi_columns(&[y.clone()]).is_err());
    assert!(model
        .predict_multi_columns(&[x.clone(), y[..100].to_vec()])
        .is_err());
    // The univariate entry point refuses a multivariate model.
    let err = model.predict(&y).unwrap_err().to_string();
    assert!(err.contains("predict_multi"), "{err}");
    // Bad renames.
    assert!(model.set_column_names(vec!["only".into()]).is_err());
    assert!(model
        .set_column_names(vec!["same".into(), "same".into()])
        .is_err());
    assert!(model
        .set_column_names(vec!["".into(), "sales".into()])
        .is_err());
}

#[test]
fn train_multi_validation_errors() {
    let (x, y) = driver_target(200);
    let columns = vec![x.clone(), y.clone()];
    assert!(ForecastModel::train_multi(&[], 0, 12, 2, &[16], 5, 0.01, 1).is_err());
    assert!(ForecastModel::train_multi(&columns, 2, 12, 2, &[16], 5, 0.01, 1).is_err());
    let ragged = vec![x.clone(), y[..100].to_vec()];
    assert!(ForecastModel::train_multi(&ragged, 1, 12, 2, &[16], 5, 0.01, 1).is_err());
    let too_many: Vec<Vec<f32>> = (0..=MAX_COLUMNS).map(|_| y.clone()).collect();
    assert!(ForecastModel::train_multi(&too_many, 0, 12, 2, &[16], 5, 0.01, 1).is_err());
    // Non-finite in a non-target column is still an error.
    let mut bad_x = x.clone();
    bad_x[50] = f32::INFINITY;
    assert!(ForecastModel::train_multi(&[bad_x, y.clone()], 1, 12, 2, &[16], 5, 0.01, 1).is_err());
    // GRU dispatch requires exactly one hidden width.
    assert!(ForecastModel::train_multi_with_kind(
        ForecastKind::Gru,
        &columns,
        1,
        12,
        2,
        &[16, 16],
        5,
        0.01,
        1
    )
    .is_err());
}

#[test]
fn train_forecast_multi_f64_config_with_names() {
    let (x, y) = driver_target(300);
    let columns: Vec<Vec<f64>> = vec![
        x.iter().map(|&v| v as f64).collect(),
        y.iter().map(|&v| v as f64).collect(),
    ];
    let config = ForecastMultiConfig {
        window: 12,
        horizon: 2,
        hidden: vec![32],
        epochs: 200,
        column_names: vec!["driver".into(), "sales".into()],
        ..ForecastMultiConfig::default()
    };
    let (model, report) = train_forecast_multi(&columns, 1, &config).unwrap();
    assert_eq!(model.column_names(), ["driver", "sales"]);
    assert_eq!(model.target_name(), Some("sales"));
    assert!(report.val_mae < report.naive_val_mae);

    // Non-finite f64 and mismatched names are errors.
    let mut bad = columns.clone();
    bad[0][3] = f64::NAN;
    assert!(train_forecast_multi(&bad, 1, &config).is_err());
    let bad_names = ForecastMultiConfig {
        column_names: vec!["only".into()],
        ..config.clone()
    };
    assert!(train_forecast_multi(&columns, 1, &bad_names).is_err());
}

#[test]
fn multi_is_deterministic_for_a_seed() {
    let (x, y) = driver_target(200);
    let columns = vec![x.clone(), y.clone()];
    let (a, _) = ForecastModel::train_multi(&columns, 1, 12, 2, &[16], 40, 0.01, 99).unwrap();
    let (b, _) = ForecastModel::train_multi(&columns, 1, 12, 2, &[16], 40, 0.01, 99).unwrap();
    assert_eq!(
        a.predict_multi(&rows(&x, &y)).unwrap(),
        b.predict_multi(&rows(&x, &y)).unwrap()
    );
}

#[test]
fn gguf_round_trip_multi_mlp_and_quantized() {
    let (x, y) = driver_target(300);
    let columns = vec![x.clone(), y.clone()];
    let (mut model, report) =
        ForecastModel::train_multi(&columns, 1, 12, 2, &[32], 150, 0.01, 42).unwrap();
    model
        .set_column_names(vec!["driver".into(), "sales".into()])
        .unwrap();
    let before = model.predict_multi(&rows(&x, &y)).unwrap();
    let means = model.means().to_vec();
    let stds = model.stds().to_vec();
    let file = model_file(model, report.val_mae, report.naive_val_mae);

    for (quant, tol) in [
        (Quantization::F32, 0.0f32),
        (Quantization::Q8_0, 0.5),
        (Quantization::Q4_0, 2.0),
    ] {
        let bytes = forecast_gguf_bytes_quantized(&file, quant).unwrap();
        let parsed = parse_gguf_bytes(&bytes).unwrap();
        assert_eq!(
            parsed.metadata["mmte.forecast_columns"]
                .as_str_array()
                .unwrap(),
            ["driver", "sales"]
        );
        assert_eq!(
            parsed.metadata["mmte.forecast_column_count"].as_u32(),
            Some(2)
        );
        assert_eq!(parsed.metadata["mmte.forecast_target"].as_u32(), Some(1));
        assert_eq!(
            parsed.metadata["mmte.forecast_target_name"].as_str(),
            Some("sales")
        );
        assert_eq!(
            parsed.metadata["mmte.forecast_means"]
                .as_f32_array()
                .unwrap(),
            means
        );
        assert_eq!(
            parsed.metadata["mmte.forecast_stds"]
                .as_f32_array()
                .unwrap(),
            stds
        );

        let loaded = forecast_from_gguf(&parsed).unwrap().model;
        assert_eq!(loaded.n_columns(), 2);
        assert_eq!(loaded.target_idx(), 1);
        assert_eq!(loaded.column_names(), ["driver", "sales"]);
        assert_eq!(loaded.means(), means);
        let after = loaded.predict_multi(&rows(&x, &y)).unwrap();
        for (a, b) in before.iter().zip(&after) {
            assert!((a - b).abs() <= tol, "{quant:?}: {a} vs {b}");
        }
        // Loaded model still validates input width.
        assert!(loaded.predict_multi(&vec![vec![1.0]; 12]).is_err());
    }
}

#[test]
fn gguf_round_trip_multi_gru() {
    let (x, y) = driver_target(240);
    let columns = vec![x.clone(), y.clone()];
    let (model, report) =
        ForecastModel::train_gru_multi(&columns, 0, 12, 2, 16, 30, 0.01, 3).unwrap();
    assert_eq!(model.target_idx(), 0);
    let before = model.predict_multi(&rows(&x, &y)).unwrap();
    let file = model_file(model, report.val_mae, report.naive_val_mae);
    let bytes = forecast_gguf_bytes_quantized(&file, Quantization::F32).unwrap();
    let parsed = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(parsed.metadata["mmte.forecast_target"].as_u32(), Some(0));
    let loaded = forecast_from_gguf(&parsed).unwrap().model;
    assert_eq!(loaded.kind(), ForecastKind::Gru);
    assert_eq!(loaded.n_columns(), 2);
    assert_eq!(loaded.predict_multi(&rows(&x, &y)).unwrap(), before);
}

#[test]
fn gguf_tampered_multi_metadata_errors() {
    let (x, y) = driver_target(200);
    let columns = vec![x, y];
    let (model, report) =
        ForecastModel::train_multi(&columns, 1, 12, 2, &[16], 20, 0.01, 1).unwrap();
    let file = model_file(model, report.val_mae, report.naive_val_mae);
    let bytes = forecast_gguf_bytes_quantized(&file, Quantization::F32).unwrap();
    let parsed = parse_gguf_bytes(&bytes).unwrap();

    let mut missing_means = parsed.clone();
    missing_means.metadata.remove("mmte.forecast_means");
    assert!(forecast_from_gguf(&missing_means).is_err());

    let mut bad_target = parsed.clone();
    bad_target
        .metadata
        .insert("mmte.forecast_target".into(), MetaValue::U32(5));
    assert!(forecast_from_gguf(&bad_target).is_err());

    let mut bad_names = parsed.clone();
    bad_names.metadata.insert(
        "mmte.forecast_columns".into(),
        MetaValue::ArrayStr(vec!["only".into()]),
    );
    assert!(forecast_from_gguf(&bad_names).is_err());

    let mut bad_count = parsed;
    bad_count
        .metadata
        .insert("mmte.forecast_column_count".into(), MetaValue::U32(3));
    assert!(forecast_from_gguf(&bad_count).is_err());
}

#[test]
fn univariate_gguf_has_no_multi_metadata_and_loads_as_one_column() {
    let series: Vec<f32> = (0..240)
        .map(|t| 50.0 + 10.0 * (t as f32 * std::f32::consts::TAU / 24.0).sin())
        .collect();
    let (model, report) = ForecastModel::train(&series, 24, 6, &[32], 40, 0.01, 42).unwrap();
    assert_eq!(model.n_columns(), 1);
    assert!(model.column_names().is_empty());
    let before = model.predict(&series).unwrap();
    let file = model_file(model, report.val_mae, report.naive_val_mae);
    let bytes = forecast_gguf_bytes_quantized(&file, Quantization::F32).unwrap();
    let parsed = parse_gguf_bytes(&bytes).unwrap();
    for key in [
        "mmte.forecast_columns",
        "mmte.forecast_column_count",
        "mmte.forecast_target",
        "mmte.forecast_means",
        "mmte.forecast_stds",
    ] {
        assert!(!parsed.metadata.contains_key(key), "unexpected {key}");
    }
    let loaded = forecast_from_gguf(&parsed).unwrap().model;
    assert_eq!(loaded.n_columns(), 1);
    assert_eq!(loaded.target_idx(), 0);
    assert_eq!(loaded.predict(&series).unwrap(), before);
}

#[test]
fn parse_series_csv_multi_column_order() {
    let mut text = String::from("sales,driver,other\n");
    for t in 0..50 {
        text.push_str(&format!("{},{},{}\n", t as f32 * 0.5, 500 + t, t));
    }
    // Requested order wins over file order; target index = position.
    let columns = parse_series_csv_multi(&text, &["driver", "sales"]).unwrap();
    assert_eq!(columns.len(), 2);
    assert_eq!(columns[0][0], 500.0);
    assert_eq!(columns[0][49], 549.0);
    assert_eq!(columns[1][49], 24.5);
    assert!(parse_series_csv_multi(&text, &["missing"]).is_err());
    assert!(parse_series_csv_multi(&text, &[]).is_err());
    assert!(parse_series_csv_multi(&text, &["sales", "sales"]).is_err());
}
