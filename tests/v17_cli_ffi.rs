//! v1.7 integration: CLI `cv`, `train --ensemble` + ensemble
//! `predict`/`inspect`, `train-audio --augment`, and FFI
//! `mmte_cv_json` / `mmte_train_ensemble_json` app contracts.

use std::ffi::{CStr, CString};
use std::path::PathBuf;
use std::process::Command;

use mm_ai_train_engine::ffi::{mmte_cv_json, mmte_free_string, mmte_train_ensemble_json};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mm-ai-train")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("mm-ai-train-v17-{}-{tag}", std::process::id()));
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
fn cli_cv_prints_fold_and_mean_accuracy() {
    let dir = temp_dir("cv");
    let data = sample_csv(&dir);
    let (ok, out) = run(&[
        "cv",
        "--data",
        data.to_str().unwrap(),
        "--label",
        "label",
        "--folds",
        "5",
        "--epochs",
        "40",
    ]);
    assert!(ok, "{out}");
    assert!(out.contains("fold 1:"), "{out}");
    assert!(out.contains("fold 5:"), "{out}");
    assert!(out.contains("mean accuracy:"), "{out}");
}

#[test]
fn cli_ensemble_trains_predicts_and_inspects() {
    let dir = temp_dir("ens");
    let data = sample_csv(&dir);
    let model = dir.join("ensemble.gguf");
    let (ok, out) = run(&[
        "train",
        "--data",
        data.to_str().unwrap(),
        "--label",
        "label",
        "--ensemble",
        "3",
        "--epochs",
        "40",
        "--out",
        model.to_str().unwrap(),
    ]);
    assert!(ok, "{out}");
    assert!(out.contains("ensemble train accuracy:"), "{out}");
    assert!(out.contains("mmte-ensemble GGUF, 3 members"), "{out}");

    let (ok, out) = run(&[
        "predict",
        "--model",
        model.to_str().unwrap(),
        "--input",
        "2,2",
        "--format",
        "json",
    ]);
    assert!(ok, "{out}");
    assert!(out.contains("\"prediction\": \"dog\""), "{out}");

    let (ok, out) = run(&["inspect", "--model", model.to_str().unwrap()]);
    assert!(ok, "{out}");
    assert!(out.contains("ensemble of 3 MLPs"), "{out}");
    assert!(out.contains("member 3:"), "{out}");

    // Non-GGUF ensemble output is a clear error, not a silent rename.
    let bad = dir.join("ensemble.bin");
    let (ok, out) = run(&[
        "train",
        "--data",
        data.to_str().unwrap(),
        "--label",
        "label",
        "--ensemble",
        "3",
        "--out",
        bad.to_str().unwrap(),
    ]);
    assert!(!ok, "{out}");
    assert!(out.contains("GGUF bundle"), "{out}");
}

fn write_wav(path: &PathBuf, freq: f32, sample_rate: u32, seconds: f32) {
    let n = (sample_rate as f32 * seconds) as usize;
    let mut data = Vec::with_capacity(44 + n * 2);
    let byte_rate = sample_rate * 2;
    data.extend_from_slice(b"RIFF");
    data.extend_from_slice(&(36 + (n * 2) as u32).to_le_bytes());
    data.extend_from_slice(b"WAVEfmt ");
    data.extend_from_slice(&16u32.to_le_bytes());
    data.extend_from_slice(&1u16.to_le_bytes()); // PCM
    data.extend_from_slice(&1u16.to_le_bytes()); // mono
    data.extend_from_slice(&sample_rate.to_le_bytes());
    data.extend_from_slice(&byte_rate.to_le_bytes());
    data.extend_from_slice(&2u16.to_le_bytes());
    data.extend_from_slice(&16u16.to_le_bytes());
    data.extend_from_slice(b"data");
    data.extend_from_slice(&((n * 2) as u32).to_le_bytes());
    for i in 0..n {
        let t = i as f32 / sample_rate as f32;
        let sample = (2.0 * std::f32::consts::PI * freq * t).sin() * 0.7;
        data.extend_from_slice(&((sample * i16::MAX as f32) as i16).to_le_bytes());
    }
    std::fs::write(path, data).unwrap();
}

#[test]
fn cli_train_audio_augment_expands_train_split_only() {
    let dir = temp_dir("audio");
    for (class, freq) in [("low", 220.0f32), ("high", 880.0f32)] {
        let class_dir = dir.join(class);
        std::fs::create_dir_all(&class_dir).unwrap();
        for i in 0..6 {
            write_wav(
                &class_dir.join(format!("clip{i}.wav")),
                freq + i as f32 * 3.0,
                16_000,
                0.5,
            );
        }
    }
    let model = dir.join("sounds.gguf");
    let (ok, out) = run(&[
        "train-audio",
        "--data",
        dir.to_str().unwrap(),
        "--out",
        model.to_str().unwrap(),
        "--epochs",
        "40",
        "--augment",
        "--aug-copies",
        "2",
    ]);
    assert!(ok, "{out}");
    assert!(out.contains("augmentation: +"), "{out}");
    assert!(out.contains("validation accuracy:"), "{out}");
}

fn call(f: extern "C" fn(*const std::ffi::c_char) -> *mut std::ffi::c_char, input: &str) -> String {
    let input_c = CString::new(input).unwrap();
    let ptr = f(input_c.as_ptr());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh FFI result string.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn ffi_csv() -> String {
    let mut csv = String::from("x1,x2,label\\n");
    for i in 0..25 {
        let jitter = (i % 5) as f32 * 0.1;
        csv.push_str(&format!("{},{},cat\\n", -2.0 + jitter, -2.0 - jitter));
        csv.push_str(&format!("{},{},dog\\n", 2.0 - jitter, 2.0 + jitter));
    }
    csv
}

#[test]
fn ffi_cv_and_ensemble_contracts() {
    let csv = ffi_csv();
    let out = call(
        mmte_cv_json,
        &format!(
            "{{\"csv\":\"{csv}\",\"label\":\"label\",\"folds\":5,\"seed\":42,\
             \"task\":\"classification\",\"hidden\":[16],\"epochs\":40,\"lr\":0.01}}"
        ),
    );
    assert!(out.contains("\"ok\":true"), "{out}");
    assert!(out.contains("\"folds\":5"), "{out}");
    assert!(out.contains("\"metric\":\"accuracy\""), "{out}");
    assert!(out.contains("\"mean_metric\":"), "{out}");

    let out = call(
        mmte_train_ensemble_json,
        &format!(
            "{{\"csv\":\"{csv}\",\"label\":\"label\",\"members\":3,\"seed\":42,\
             \"task\":\"classification\",\"hidden\":[16],\"epochs\":40,\"lr\":0.01}}"
        ),
    );
    assert!(out.contains("\"ok\":true"), "{out}");
    assert!(out.contains("\"members\":3"), "{out}");
    assert!(out.contains("\"val_metric\":"), "{out}");
    assert!(out.contains("\"model_gguf_base64\":\"R0dVRg"), "{out}"); // "GGUF" b64
    assert!(!out.contains("model_json"), "{out}");

    let out = call(
        mmte_cv_json,
        "{\"csv\":\"x,label\\n1,a\\n\",\"label\":\"nope\"}",
    );
    assert!(out.contains("\"ok\":false"), "{out}");
}
