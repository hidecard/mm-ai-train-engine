//! GGUF container end-to-end: train -> export .gguf -> identical
//! predictions/answers from the .gguf file as from the original.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mm-ai-train")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-gguf-test-{}-{tag}",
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

fn run_with_stdin(args: &[&str], stdin_text: &str) -> (bool, String) {
    let mut child = Command::new(bin())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(stdin_text.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    (output.status.success(), text)
}

#[test]
fn gguf_mlp_export_predict_identical() {
    let dir = temp_dir("mlp");
    let csv = dir.join("data.csv");
    let mut text = String::from("x1,x2,label\n");
    for i in 0..30 {
        let j = (i % 5) as f32 * 0.1;
        text.push_str(&format!("{},{},cat\n", -2.0 + j, -2.0 - j));
        text.push_str(&format!("{},{},dog\n", 2.0 - j, 2.0 + j));
    }
    std::fs::write(&csv, text).unwrap();
    // Train straight to .gguf (format by extension).
    let gguf = dir.join("model.gguf");
    let (ok, out) = run(&[
        "train",
        "--data",
        csv.to_str().unwrap(),
        "--label",
        "label",
        "--epochs",
        "40",
        "--out",
        gguf.to_str().unwrap(),
    ]);
    assert!(ok, "{out}");
    let bytes = std::fs::read(&gguf).unwrap();
    assert_eq!(&bytes[0..4], b"GGUF");
    // Export gguf -> json -> gguf and compare predictions exactly.
    let json = dir.join("model.json");
    let (ok, out) = run(&[
        "export",
        "--model",
        gguf.to_str().unwrap(),
        "--out",
        json.to_str().unwrap(),
    ]);
    assert!(ok, "{out}");
    let (ok, from_gguf) = run(&[
        "predict",
        "--model",
        gguf.to_str().unwrap(),
        "--input",
        "-2,-2",
        "--format",
        "json",
    ]);
    assert!(ok, "{from_gguf}");
    let (ok, from_json) = run(&[
        "predict",
        "--model",
        json.to_str().unwrap(),
        "--input",
        "-2,-2",
        "--format",
        "json",
    ]);
    assert!(ok, "{from_json}");
    assert_eq!(from_gguf, from_json);
    assert!(from_gguf.contains("cat"), "{from_gguf}");
    let (ok, inspect) = run(&["inspect", "--model", gguf.to_str().unwrap()]);
    assert!(ok, "{inspect}");
}

#[test]
fn gguf_text_export_chat_identical() {
    let dir = temp_dir("text");
    let qa = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/qa.jsonl");
    let bin_model = dir.join("qa.bin");
    let (ok, out) = run(&[
        "train-text",
        "--data",
        qa.to_str().unwrap(),
        "--epochs",
        "60",
        "--out",
        bin_model.to_str().unwrap(),
    ]);
    assert!(ok, "{out}");
    let gguf = dir.join("qa.gguf");
    let (ok, out) = run(&[
        "export",
        "--model",
        bin_model.to_str().unwrap(),
        "--out",
        gguf.to_str().unwrap(),
    ]);
    assert!(ok, "{out}");
    let question = "What is the capital of Myanmar?\nquit\n";
    let (ok, from_bin) =
        run_with_stdin(&["chat", "--model", bin_model.to_str().unwrap()], question);
    assert!(ok, "{from_bin}");
    let (ok, from_gguf) = run_with_stdin(&["chat", "--model", gguf.to_str().unwrap()], question);
    assert!(ok, "{from_gguf}");
    // Identical apart from the banner line echoing the model path.
    let strip_path = |text: &str| {
        text.lines()
            .filter(|line| !line.starts_with("model: "))
            .collect::<Vec<_>>()
            .join("\n")
    };
    assert_eq!(strip_path(&from_bin), strip_path(&from_gguf));
    assert!(from_gguf.contains("Naypyidaw"), "{from_gguf}");
    let (ok, inspect) = run(&["inspect", "--model", gguf.to_str().unwrap()]);
    assert!(ok, "{inspect}");
}

#[test]
fn gguf_corrupted_file_errors_cleanly() {
    let dir = temp_dir("corrupt");
    let bad = dir.join("bad.gguf");
    std::fs::write(&bad, b"GGUF\x03\x00\x00\x00garbagegarbage").unwrap();
    let (ok, out) = run(&["inspect", "--model", bad.to_str().unwrap()]);
    assert!(!ok, "{out}");
}
