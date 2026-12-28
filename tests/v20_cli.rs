//! v2.0 CLI integration: `distill`, `active`, `predict
//! --uncertainty`, and evaluate calibration output, using the
//! real `mm-ai-train` binary.

use std::path::PathBuf;
use std::process::Command;

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mm-ai-train")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mm-ai-train-v20-cli-{}-{tag}", std::process::id()));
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
fn cli_distill_active_uncertainty_and_calibration() {
    let dir = temp_dir("flow");
    let data = sample_csv(&dir);
    let data_s = data.to_str().unwrap();
    let ensemble = dir.join("ensemble.gguf");
    let (ok, out) = run(&[
        "train",
        "--data",
        data_s,
        "--label",
        "label",
        "--ensemble",
        "3",
        "--epochs",
        "60",
        "--out",
        ensemble.to_str().unwrap(),
    ]);
    assert!(ok, "train ensemble failed: {out}");

    // Distill ensemble -> single student, then predict with it.
    let student = dir.join("student.gguf");
    let (ok, out) = run(&[
        "distill",
        "--teacher",
        ensemble.to_str().unwrap(),
        "--data",
        data_s,
        "--out",
        student.to_str().unwrap(),
        "--hidden",
        "8",
        "--epochs",
        "80",
    ]);
    assert!(ok, "distill failed: {out}");
    assert!(out.contains("agreement"), "distill report: {out}");
    let (ok, out) = run(&[
        "predict",
        "--model",
        student.to_str().unwrap(),
        "--input",
        "2,2",
        "--uncertainty",
    ]);
    assert!(ok, "predict student failed: {out}");
    assert!(out.contains("dog"), "student prediction: {out}");
    assert!(out.contains("entropy="), "uncertainty line: {out}");

    // Active learning selects rows and writes them with columns kept.
    let selected = dir.join("to-label.csv");
    let (ok, out) = run(&[
        "active",
        "--model",
        ensemble.to_str().unwrap(),
        "--data",
        data_s,
        "--top-k",
        "5",
        "--strategy",
        "disagreement",
        "--out",
        selected.to_str().unwrap(),
    ]);
    assert!(ok, "active failed: {out}");
    let selected_csv = std::fs::read_to_string(&selected).unwrap();
    assert_eq!(
        selected_csv.lines().count(),
        6,
        "header + 5 rows: {selected_csv}"
    );
    assert!(selected_csv.starts_with("x1,x2,label"));

    // Evaluate shows calibration metrics.
    let (ok, out) = run(&[
        "evaluate",
        "--model",
        student.to_str().unwrap(),
        "--data",
        data_s,
    ]);
    assert!(ok, "evaluate failed: {out}");
    let lower = out.to_lowercase();
    assert!(lower.contains("brier"), "evaluate brier: {out}");
    assert!(
        lower.contains("pr auc") || lower.contains("pr_auc"),
        "evaluate pr: {out}"
    );
    assert!(
        lower.contains("ece") || lower.contains("calibration"),
        "evaluate ece: {out}"
    );
}
