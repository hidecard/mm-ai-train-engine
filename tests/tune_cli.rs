//! v1.6 CLI integration: `tune` (grid + random), multivariate
//! `train-forecast`/`predict-forecast`, and `train-image --augment`,
//! using the real `mm-ai-train` binary.

use std::path::PathBuf;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mm-ai-train")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mm-ai-train-tune-cli-{}-{tag}", std::process::id()));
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

fn sample_csv(dir: &PathBuf) -> PathBuf {
    let path = dir.join("data.csv");
    let mut csv = String::from("x1,x2,label\n");
    for i in 0..30 {
        let jitter = (i % 5) as f32 * 0.1;
        csv.push_str(&format!("{},{},cat\n", -2.0 + jitter, -2.0 - jitter));
        csv.push_str(&format!("{},{},dog\n", 2.0 - jitter, 2.0 + jitter));
    }
    std::fs::write(&path, csv).unwrap();
    path
}

#[test]
fn cli_tune_grid_prints_table_and_saves_predictable_model() {
    let dir = temp_dir("grid");
    let data = sample_csv(&dir);
    let model = dir.join("tuned.bin");
    let (ok, out) = run(&[
        "tune",
        "--data",
        data.to_str().unwrap(),
        "--label",
        "label",
        "--search",
        "grid",
        "--lrs",
        "0.01,0.05",
        "--hidden",
        "8,16",
        "--epochs",
        "30",
        "--out",
        model.to_str().unwrap(),
    ]);
    assert!(ok, "tune grid failed: {out}");
    assert!(out.contains("val_accuracy"), "{out}");
    assert!(out.contains("best: lr="), "{out}");
    assert!(out.contains("saved model to"), "{out}");
    assert!(model.exists());
    let (ok, out) = run(&[
        "predict",
        "--model",
        model.to_str().unwrap(),
        "--input",
        "-2,-2",
    ]);
    assert!(ok, "predict tuned model failed: {out}");
    assert!(out.contains("cat"), "{out}");
}

#[test]
fn cli_tune_random_log_uniform_and_regression() {
    let dir = temp_dir("random");
    let data = sample_csv(&dir);
    let model = dir.join("tuned.gguf");
    let (ok, out) = run(&[
        "tune",
        "--data",
        data.to_str().unwrap(),
        "--label",
        "label",
        "--search",
        "random",
        "--trials",
        "4",
        "--log-uniform-lr",
        "--lr-range",
        "0.0001,0.1",
        "--epochs",
        "20,40",
        "--out",
        model.to_str().unwrap(),
    ]);
    assert!(ok, "tune random failed: {out}");
    assert!(out.contains("best: lr="), "{out}");
    assert!(model.exists());

    // Regression: --label names the target column.
    let reg = dir.join("reg.csv");
    let mut csv = String::from("x,y\n");
    for i in 0..40 {
        csv.push_str(&format!("{},{}\n", i as f32 * 0.1, i as f32 * 0.2 + 1.0));
    }
    std::fs::write(&reg, csv).unwrap();
    let reg_model = dir.join("reg.bin");
    let (ok, out) = run(&[
        "tune",
        "--data",
        reg.to_str().unwrap(),
        "--label",
        "y",
        "--task",
        "regression",
        "--lrs",
        "0.01",
        "--hidden",
        "8",
        "--epochs",
        "30",
        "--out",
        reg_model.to_str().unwrap(),
    ]);
    assert!(ok, "tune regression failed: {out}");
    assert!(out.contains("val_rmse"), "{out}");
    assert!(reg_model.exists());
}

#[test]
fn cli_forecast_multivariate_round_trip() {
    let dir = temp_dir("multi");
    let data = dir.join("multi.csv");
    let mut csv = String::from("sales,temp\n");
    for i in 0..80 {
        csv.push_str(&format!("{},{}\n", 10 + (i % 7), 20 + (i % 5)));
    }
    std::fs::write(&data, csv).unwrap();
    let model = dir.join("multi.gguf");
    let (ok, out) = run(&[
        "train-forecast",
        "--data",
        data.to_str().unwrap(),
        "--columns",
        "sales,temp",
        "--target",
        "sales",
        "--window",
        "8",
        "--horizon",
        "3",
        "--epochs",
        "20",
        "--hidden",
        "16",
        "--out",
        model.to_str().unwrap(),
    ]);
    assert!(ok, "train-forecast multivariate failed: {out}");
    assert!(out.contains("columns sales, temp"), "{out}");
    assert!(out.contains("next 3 forecast (sales)"), "{out}");
    let (ok, out) = run(&[
        "predict-forecast",
        "--model",
        model.to_str().unwrap(),
        "--data",
        data.to_str().unwrap(),
    ]);
    assert!(ok, "predict-forecast multivariate failed: {out}");
    assert!(out.contains("forecast (next 3 values)"), "{out}");
    // --input alone cannot feed a multivariate model.
    let (ok, out) = run(&[
        "predict-forecast",
        "--model",
        model.to_str().unwrap(),
        "--input",
        "1,2,3,4,5,6,7,8",
    ]);
    assert!(!ok, "multivariate --input should fail: {out}");
    assert!(out.contains("multivariate"), "{out}");
}

#[test]
fn cli_train_image_augment_expands_train_split_only() {
    let dir = temp_dir("augment");
    for (class, value) in [("dark", 0), ("bright", 255)] {
        let class_dir = dir.join("imgs").join(class);
        std::fs::create_dir_all(&class_dir).unwrap();
        for i in 0..10 {
            let pixels = vec![value.to_string(); 16].join(" ");
            std::fs::write(
                class_dir.join(format!("{i}.pgm")),
                format!("P2\n4 4\n255\n{pixels}\n"),
            )
            .unwrap();
        }
    }
    let model = dir.join("aug.bin");
    let (ok, out) = run(&[
        "train-image",
        "--data",
        dir.join("imgs").to_str().unwrap(),
        "--size",
        "8",
        "--epochs",
        "3",
        "--aug-copies",
        "2",
        "--out",
        model.to_str().unwrap(),
    ]);
    assert!(ok, "train-image --aug-copies failed: {out}");
    // 20 images, val-split 0.2 per class -> 16 train, x(1+2) = 48.
    assert!(out.contains("augmentation: 16 train images -> 48"), "{out}");
    assert!(out.contains("validation untouched"), "{out}");
    assert!(model.exists());
}
