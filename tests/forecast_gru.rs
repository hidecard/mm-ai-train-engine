//! GRU forecasting: real recurrence trained by BPTT, GGUF round-trip
//! (F32 + quantized), old MLP GGUF compatibility, malformed-input errors.

use mm_ai_train_engine::checkpoint::ForecastModelFile;
use mm_ai_train_engine::forecast::{ForecastKind, ForecastModel, MAX_GRU_HIDDEN};
use mm_ai_train_engine::gguf::{
    forecast_from_gguf, forecast_gguf_bytes_quantized, parse_gguf_bytes, quantization, read_gguf,
    save_forecast_gguf, write_gguf_bytes, MetaValue, Quantization,
};
use mm_ai_train_engine::nn::Param;

fn sine_series(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (i as f32 * std::f32::consts::TAU / 24.0).sin() * 10.0 + 50.0)
        .collect()
}

fn model_file(model: ForecastModel, val_mae: f32, naive_val_mae: f32) -> ForecastModelFile {
    ForecastModelFile {
        model,
        val_mae: val_mae as f64,
        val_rmse: 0.0,
        naive_val_mae: naive_val_mae as f64,
        naive_val_rmse: 0.0,
        train_points: 480,
    }
}

#[test]
fn gru_learns_sine_and_beats_naive() {
    let series = sine_series(480);
    let (model, report) = ForecastModel::train_gru(&series, 24, 6, 32, 60, 0.01, 42).unwrap();
    assert_eq!(model.kind(), ForecastKind::Gru);
    assert_eq!(model.gru_hidden(), Some(32));
    assert!(model.mlp().is_none());
    assert!(model.layers().is_none());
    assert_eq!(model.sizes(), vec![24, 32, 6]);
    assert_eq!(model.window(), 24);
    assert_eq!(model.horizon(), 6);
    // 9 gate tensors + head weight/bias, named for GGUF.
    let names: Vec<&str> = model.params().iter().map(|p| p.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "gru.w_z",
            "gru.u_z",
            "gru.b_z",
            "gru.w_r",
            "gru.u_r",
            "gru.b_r",
            "gru.w_n",
            "gru.u_n",
            "gru.b_n",
            "head.weight",
            "head.bias"
        ]
    );
    assert!(
        report.val_mae < report.naive_val_mae,
        "GRU val MAE {} must beat naive {} (report {report:?})",
        report.val_mae,
        report.naive_val_mae
    );
    assert!(report.val_rmse < report.naive_val_rmse, "{report:?}");
    assert!(report.train_mae.is_finite() && report.final_loss.is_finite());
    // Same no-leakage normalization as the MLP: stats from the training
    // portion only (~50 / ~7 for this series).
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
    let mut bad = series[series.len() - 24..].to_vec();
    bad[3] = f32::NAN;
    assert!(model.predict(&bad).is_err());
}

#[test]
fn gru_loss_decreases_and_training_is_deterministic() {
    let series = sine_series(480);
    let (_, early) = ForecastModel::train_gru(&series, 24, 6, 32, 2, 0.01, 42).unwrap();
    let (a, report_a) = ForecastModel::train_gru(&series, 24, 6, 32, 40, 0.01, 42).unwrap();
    let (b, report_b) = ForecastModel::train_gru(&series, 24, 6, 32, 40, 0.01, 42).unwrap();
    assert!(
        report_a.final_loss < early.final_loss * 0.5,
        "loss must drop with training: {} -> {}",
        early.final_loss,
        report_a.final_loss
    );
    assert_eq!(report_a, report_b);
    assert_eq!(a.predict(&series).unwrap(), b.predict(&series).unwrap());
    for (pa, pb) in a.params().iter().zip(b.params()) {
        assert_eq!(pa.data, pb.data);
    }
}

#[test]
fn train_with_kind_dispatch_and_shape_errors() {
    let series = sine_series(240);
    let (gru, _) =
        ForecastModel::train_with_kind(ForecastKind::Gru, &series, 24, 6, &[16], 20, 0.01, 7)
            .unwrap();
    assert_eq!(gru.kind(), ForecastKind::Gru);
    assert_eq!(gru.gru_hidden(), Some(16));

    let (mlp, _) =
        ForecastModel::train_with_kind(ForecastKind::Mlp, &series, 24, 6, &[16], 20, 0.01, 7)
            .unwrap();
    assert_eq!(mlp.kind(), ForecastKind::Mlp);
    assert_eq!(mlp.gru_hidden(), None);
    assert!(mlp.mlp().is_some());

    // GRU is single-layer: zero or multiple widths are errors, not
    // silently dropped.
    for hidden in [&[][..], &[64, 32][..]] {
        assert!(ForecastModel::train_with_kind(
            ForecastKind::Gru,
            &series,
            24,
            6,
            hidden,
            5,
            0.01,
            1
        )
        .is_err());
    }
    // Hidden width caps and the unroll-memory cap.
    assert!(ForecastModel::train_gru(&series, 24, 6, 0, 5, 0.01, 1).is_err());
    assert!(ForecastModel::train_gru(&series, 24, 6, MAX_GRU_HIDDEN + 1, 5, 0.01, 1).is_err());
    // window 512 x hidden 256^2 is far over the unroll cap.
    assert!(ForecastModel::train_gru(&series, 512, 6, 256, 5, 0.01, 1).is_err());
    // Shared validation still applies.
    assert!(ForecastModel::train_gru(&series[..20], 24, 6, 16, 5, 0.01, 1).is_err());
    assert!(ForecastModel::train_gru(&series, 24, 6, 16, 0, 0.01, 1).is_err());
    assert!(ForecastModel::train_gru(&series, 24, 6, 16, 5, f32::NAN, 1).is_err());
    let mut with_nan = series.clone();
    with_nan[10] = f32::NAN;
    assert!(ForecastModel::train_gru(&with_nan, 24, 6, 16, 5, 0.01, 1).is_err());

    assert_eq!(ForecastKind::from_name("gru"), Some(ForecastKind::Gru));
    assert_eq!(ForecastKind::from_name("MLP"), Some(ForecastKind::Mlp));
    assert_eq!(ForecastKind::from_name("lstm"), None);
    assert_eq!(ForecastKind::Gru.name(), "gru");
    assert_eq!(ForecastKind::default(), ForecastKind::Mlp);
}

#[test]
fn gru_gguf_round_trip_predict_equal() {
    let series = sine_series(480);
    let (model, report) = ForecastModel::train_gru(&series, 24, 6, 32, 40, 0.01, 42).unwrap();
    let before = model.predict(&series).unwrap();
    let file = model_file(model, report.val_mae, report.naive_val_mae);

    let bytes = forecast_gguf_bytes_quantized(&file, Quantization::F32).unwrap();
    let parsed = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(parsed.metadata["mmte.forecast_kind"].as_str(), Some("gru"));
    assert_eq!(parsed.metadata["mmte.gru_hidden"].as_u32(), Some(32));
    assert_eq!(quantization(&parsed), None);

    let loaded = forecast_from_gguf(&parsed).unwrap();
    assert_eq!(loaded.model.kind(), ForecastKind::Gru);
    assert_eq!(loaded.model.gru_hidden(), Some(32));
    assert_eq!(loaded.model.sizes(), vec![24, 32, 6]);
    assert_eq!(loaded.model.predict(&series).unwrap(), before);
    assert_eq!(loaded.val_mae, report.val_mae as f64);
    assert_eq!(loaded.train_points, 480);

    // Same through an actual file.
    let path = std::env::temp_dir().join(format!("mmte-forecast-gru-{}.gguf", std::process::id()));
    save_forecast_gguf(&path, &file).unwrap();
    let loaded = forecast_from_gguf(&read_gguf(&path).unwrap()).unwrap();
    assert_eq!(loaded.model.predict(&series).unwrap(), before);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn gru_gguf_quantized_round_trip_is_close() {
    let series = sine_series(480);
    let (model, report) = ForecastModel::train_gru(&series, 24, 6, 32, 40, 0.01, 42).unwrap();
    let before = model.predict(&series).unwrap();
    let file = model_file(model, report.val_mae, report.naive_val_mae);

    for (quant, name, tol) in [
        (Quantization::Q8_0, "q8_0", 0.5f32),
        (Quantization::Q4_0, "q4_0", 2.0f32),
    ] {
        let bytes = forecast_gguf_bytes_quantized(&file, quant).unwrap();
        let parsed = parse_gguf_bytes(&bytes).unwrap();
        assert_eq!(quantization(&parsed), Some(name));
        let loaded = forecast_from_gguf(&parsed).unwrap();
        assert_eq!(loaded.model.kind(), ForecastKind::Gru);
        let after = loaded.model.predict(&series).unwrap();
        for (a, b) in before.iter().zip(&after) {
            assert!(b.is_finite());
            assert!(
                (a - b).abs() < tol,
                "{name} forecast drifted too far: {a} vs {b}"
            );
        }
    }
}

#[test]
fn old_mlp_gguf_without_kind_still_loads() {
    // Reproduce a pre-GRU writer: same metadata/tensors, but no
    // mmte.forecast_kind (and no mmte.gru_hidden).
    let series = sine_series(240);
    let (model, report) = ForecastModel::train(&series, 24, 6, &[32], 60, 0.01, 99).unwrap();
    let before = model.predict(&series).unwrap();
    let metadata = vec![
        (
            "general.architecture".into(),
            MetaValue::Str("mmte-forecast".into()),
        ),
        (
            "general.name".into(),
            MetaValue::Str("mm-ai-train-engine forecast model".into()),
        ),
        (
            "mmte.activation".into(),
            MetaValue::Str(model.activation().name().into()),
        ),
        (
            "mmte.sizes".into(),
            MetaValue::ArrayU32(model.sizes().iter().map(|s| *s as u32).collect()),
        ),
        ("mmte.window".into(), MetaValue::U32(model.window() as u32)),
        (
            "mmte.horizon".into(),
            MetaValue::U32(model.horizon() as u32),
        ),
        ("mmte.mean".into(), MetaValue::F64(model.mean() as f64)),
        ("mmte.std".into(), MetaValue::F64(model.std() as f64)),
        ("mmte.val_mae".into(), MetaValue::F64(report.val_mae as f64)),
        (
            "mmte.val_rmse".into(),
            MetaValue::F64(report.val_rmse as f64),
        ),
        (
            "mmte.naive_val_mae".into(),
            MetaValue::F64(report.naive_val_mae as f64),
        ),
        (
            "mmte.naive_val_rmse".into(),
            MetaValue::F64(report.naive_val_rmse as f64),
        ),
        ("mmte.train_points".into(), MetaValue::U32(240)),
    ];
    let bytes = write_gguf_bytes(&metadata, model.params()).unwrap();
    let parsed = parse_gguf_bytes(&bytes).unwrap();
    assert!(!parsed.metadata.contains_key("mmte.forecast_kind"));

    let loaded = forecast_from_gguf(&parsed).unwrap();
    assert_eq!(loaded.model.kind(), ForecastKind::Mlp);
    assert_eq!(loaded.model.predict(&series).unwrap(), before);

    // And new MLP files carry the kind explicitly and round-trip too.
    let file = model_file(model, report.val_mae, report.naive_val_mae);
    let bytes = forecast_gguf_bytes_quantized(&file, Quantization::F32).unwrap();
    let parsed = parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(parsed.metadata["mmte.forecast_kind"].as_str(), Some("mlp"));
    assert!(!parsed.metadata.contains_key("mmte.gru_hidden"));
    let loaded = forecast_from_gguf(&parsed).unwrap();
    assert_eq!(loaded.model.kind(), ForecastKind::Mlp);
    assert_eq!(loaded.model.predict(&series).unwrap(), before);
}

#[test]
fn malformed_gru_gguf_is_clear_error() {
    let series = sine_series(240);
    let (model, report) = ForecastModel::train_gru(&series, 24, 6, 16, 20, 0.01, 3).unwrap();
    let file = model_file(model, report.val_mae, report.naive_val_mae);
    let bytes = forecast_gguf_bytes_quantized(&file, Quantization::F32).unwrap();
    let good = parse_gguf_bytes(&bytes).unwrap();
    assert!(forecast_from_gguf(&good).is_ok());

    // Unknown kind.
    let mut bad = good.clone();
    bad.metadata
        .insert("mmte.forecast_kind".into(), MetaValue::Str("lstm".into()));
    assert!(forecast_from_gguf(&bad).is_err());

    // Non-string kind.
    let mut bad = good.clone();
    bad.metadata
        .insert("mmte.forecast_kind".into(), MetaValue::U32(1));
    assert!(forecast_from_gguf(&bad).is_err());

    // Missing gru_hidden.
    let mut bad = good.clone();
    bad.metadata.remove("mmte.gru_hidden");
    assert!(forecast_from_gguf(&bad).is_err());

    // gru_hidden disagreeing with mmte.sizes.
    let mut bad = good.clone();
    bad.metadata
        .insert("mmte.gru_hidden".into(), MetaValue::U32(8));
    assert!(forecast_from_gguf(&bad).is_err());

    // Missing tensor.
    let mut bad = good.clone();
    bad.tensors.pop();
    assert!(forecast_from_gguf(&bad).is_err());

    // Extra tensor.
    let mut bad = good.clone();
    bad.tensors
        .push(Param::new("extra", vec![1], vec![0.0]).unwrap());
    assert!(forecast_from_gguf(&bad).is_err());

    // Mis-shaped tensor (same name, wrong shape).
    let mut bad = good.clone();
    let idx = bad
        .tensors
        .iter()
        .position(|t| t.name == "gru.u_z")
        .unwrap();
    bad.tensors[idx] = Param::new("gru.u_z", vec![16, 8], vec![0.0; 128]).unwrap();
    assert!(forecast_from_gguf(&bad).is_err());

    // Non-finite weight.
    let mut bad = good.clone();
    bad.tensors[0].data[0] = f32::NAN;
    assert!(forecast_from_gguf(&bad).is_err());

    // Reordered tensors still load (order is not semantic).
    let mut shuffled = good.clone();
    shuffled.tensors.reverse();
    let loaded = forecast_from_gguf(&shuffled).unwrap();
    assert_eq!(loaded.model.kind(), ForecastKind::Gru);
}

#[test]
fn from_parts_gru_validates_params() {
    let series = sine_series(240);
    let (model, _) = ForecastModel::train_gru(&series, 24, 6, 16, 20, 0.01, 3).unwrap();
    let params: Vec<Param> = model.params().to_vec();
    let rebuilt = ForecastModel::from_parts_gru(
        model.window(),
        model.horizon(),
        model.mean(),
        model.std(),
        16,
        params.clone(),
    )
    .unwrap();
    assert_eq!(
        rebuilt.predict(&series).unwrap(),
        model.predict(&series).unwrap()
    );

    // Wrong hidden width for these tensors.
    assert!(ForecastModel::from_parts_gru(24, 6, 50.0, 7.0, 8, params.clone()).is_err());
    // Duplicate tensor instead of a missing one.
    let mut dup = params.clone();
    dup[1] = dup[0].clone();
    assert!(ForecastModel::from_parts_gru(24, 6, 50.0, 7.0, 16, dup).is_err());
    // Insane normalization stats / caps.
    assert!(ForecastModel::from_parts_gru(24, 6, f32::NAN, 7.0, 16, params.clone()).is_err());
    assert!(ForecastModel::from_parts_gru(24, 6, 50.0, 0.0, 16, params.clone()).is_err());
    assert!(ForecastModel::from_parts_gru(512, 6, 50.0, 7.0, 256, params).is_err());
}
