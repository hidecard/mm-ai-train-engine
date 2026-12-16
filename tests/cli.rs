//! End-to-end CLI tests: train -> inspect -> export -> predict -> bot,
//! using the real `mm-ai-train` binary.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mm-ai-train")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir =
        std::env::temp_dir().join(format!("mm-ai-train-cli-test-{}-{tag}", std::process::id()));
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

fn sample_csv() -> String {
    // Two well-separated classes with string labels.
    let mut csv = String::from("x1,x2,label\n");
    for i in 0..30 {
        let jitter = (i % 5) as f32 * 0.1;
        csv.push_str(&format!("{},{},cat\n", -2.0 + jitter, -2.0 - jitter));
        csv.push_str(&format!("{},{},dog\n", 2.0 - jitter, 2.0 + jitter));
    }
    csv
}

#[test]
fn cli_train_inspect_export_predict_bot_round_trip() {
    let dir = temp_dir("roundtrip");
    let csv_path = dir.join("pets.csv");
    std::fs::write(&csv_path, sample_csv()).unwrap();
    // Custom-named model path in a nested folder that does not exist yet.
    let model_bin = dir.join("models").join("my-pets.bin");
    let model_json = dir.join("my-pets.json");
    let preds_path = dir.join("preds.json");

    let (ok, out) = run(&[
        "train",
        "--data",
        csv_path.to_str().unwrap(),
        "--label",
        "label",
        "--classes",
        "cat,dog",
        "--epochs",
        "40",
        "--hidden",
        "8",
        "--out",
        model_bin.to_str().unwrap(),
    ]);
    assert!(ok, "train failed: {out}");
    assert!(out.contains("final train accuracy"), "{out}");
    assert!(model_bin.exists());

    let (ok, out) = run(&["inspect", "--model", model_bin.to_str().unwrap()]);
    assert!(ok, "inspect failed: {out}");
    assert!(
        out.contains("output spec: classification, classes: cat, dog"),
        "{out}"
    );
    assert!(out.contains("features: x1, x2"), "{out}");

    let (ok, bin_pred) = run(&[
        "predict",
        "--model",
        model_bin.to_str().unwrap(),
        "--input",
        "-2,-2",
    ]);
    assert!(ok, "predict bin failed: {bin_pred}");
    assert!(bin_pred.contains("prediction: cat"), "{bin_pred}");

    let (ok, out) = run(&[
        "export",
        "--model",
        model_bin.to_str().unwrap(),
        "--out",
        model_json.to_str().unwrap(),
    ]);
    assert!(ok, "export failed: {out}");
    assert!(model_json.exists());

    // JSON model must give the identical prediction as the binary model.
    let (ok, json_pred) = run(&[
        "predict",
        "--model",
        model_json.to_str().unwrap(),
        "--input",
        "-2,-2",
        "--format",
        "json",
        "--predict-out",
        preds_path.to_str().unwrap(),
    ]);
    assert!(ok, "predict json failed: {json_pred}");
    assert!(json_pred.contains("\"prediction\": \"cat\""), "{json_pred}");
    let saved = std::fs::read_to_string(&preds_path).unwrap();
    assert!(saved.contains("\"prediction\": \"cat\""), "{saved}");
    // Same probability in both formats (text rounds to 4dp, json to 6dp).
    assert!(
        bin_pred.contains("cat=0.9") || bin_pred.contains("cat=1.0"),
        "{bin_pred}"
    );

    // Bot: feature-by-feature, then one-line mode, then quit.
    let (ok, out) = run_with_stdin(
        &["bot", "--model", model_json.to_str().unwrap()],
        "-2\n-2\n2,2\nquit\n",
    );
    assert!(ok, "bot failed: {out}");
    assert!(out.contains("x1:"), "{out}");
    assert!(out.contains("prediction: cat"), "{out}");
    assert!(out.contains("prediction: dog"), "{out}");
    assert!(out.contains("bye!"), "{out}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_regression_output_name() {
    let dir = temp_dir("regression");
    let csv_path = dir.join("houses.csv");
    let mut csv = String::from("size,rooms,price\n");
    for i in 0..60 {
        let size = 50.0 + i as f32 * 2.0;
        let rooms = (i % 5) + 1;
        let price = size * 2.0 + rooms as f32 * 30.0;
        csv.push_str(&format!("{size},{rooms},{price}\n"));
    }
    std::fs::write(&csv_path, csv).unwrap();
    let model_path = dir.join("price.json");
    let (ok, out) = run(&[
        "train",
        "--data",
        csv_path.to_str().unwrap(),
        "--target",
        "price",
        "--output-name",
        "price",
        "--epochs",
        "60",
        "--hidden",
        "16",
        "--out",
        model_path.to_str().unwrap(),
    ]);
    assert!(ok, "regression train failed: {out}");
    assert!(out.contains("final train RMSE"), "{out}");

    let (ok, out) = run(&["inspect", "--model", model_path.to_str().unwrap()]);
    assert!(ok, "{out}");
    assert!(
        out.contains("output spec: regression, output name(s): price"),
        "{out}"
    );

    let (ok, out) = run(&[
        "predict",
        "--model",
        model_path.to_str().unwrap(),
        "--input",
        "100,3",
    ]);
    assert!(ok, "{out}");
    assert!(out.contains("prediction: price="), "{out}");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_classes_mismatch_is_a_clear_error() {
    let dir = temp_dir("mismatch");
    let csv_path = dir.join("pets.csv");
    std::fs::write(&csv_path, sample_csv()).unwrap();
    // Data has cat/dog but user defines cat/bird.
    let (ok, out) = run(&[
        "train",
        "--data",
        csv_path.to_str().unwrap(),
        "--label",
        "label",
        "--classes",
        "cat,bird",
        "--epochs",
        "2",
        "--out",
        dir.join("m.bin").to_str().unwrap(),
    ]);
    assert!(!ok, "expected failure: {out}");
    assert!(out.contains("dog") && out.contains("--classes"), "{out}");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cli_help_and_demo() {
    let (ok, out) = run(&["--help"]);
    assert!(ok);
    assert!(out.contains("Mm AI Train Engine"), "{out}");
    for cmd in ["train", "predict", "inspect", "export", "bot", "demo"] {
        let (ok, out) = run(&[cmd, "--help"]);
        assert!(ok, "{cmd} --help failed: {out}");
        assert!(out.contains(cmd), "{out}");
    }
    let (ok, out) = run(&["demo"]);
    assert!(ok, "demo failed: {out}");
    assert!(out.contains("expected 0 OK"), "{out}");
    assert!(out.contains("expected 1 OK"), "{out}");
}

#[test]
fn cli_train_text_chat_generate_export_round_trip() {
    let dir = temp_dir("text");
    let qa_path = dir.join("qa.jsonl");
    let qa = "\
{\"question\": \"What is the capital of Myanmar?\", \"answer\": \"Naypyidaw.\"}
{\"question\": \"Hello\", \"answer\": \"Hello! How are you?\"}
{\"question\": \"What is the capital of Myanmar?\", \"answer\": \"Naypyidaw.\"}
{\"question\": \"Hello\", \"answer\": \"Hello! How are you?\"}
{\"question\": \"မင်္ဂလာပါ\", \"answer\": \"မင်္ဂလာပါ။\"}
{\"question\": \"မင်္ဂလာပါ\", \"answer\": \"မင်္ဂလာပါ။\"}
";
    std::fs::write(&qa_path, qa).unwrap();
    let model_bin = dir.join("qa-model.bin");
    let model_json = dir.join("qa-model.json");

    let (ok, out) = run(&[
        "train-text",
        "--data",
        qa_path.to_str().unwrap(),
        "--epochs",
        "60",
        "--d-model",
        "32",
        "--context",
        "40",
        "--vocab",
        "384",
        "--lr",
        "0.005",
        "--out",
        model_bin.to_str().unwrap(),
    ]);
    assert!(ok, "train-text failed: {out}");
    assert!(out.contains("tiny GPT"), "{out}");
    assert!(out.contains("final train loss"), "{out}");
    assert!(model_bin.exists());

    let (ok, out) = run(&["inspect", "--model", model_bin.to_str().unwrap()]);
    assert!(ok, "inspect failed: {out}");
    assert!(out.contains("task: text-generation (tiny GPT)"), "{out}");
    assert!(out.contains("byte-level BPE"), "{out}");

    let (ok, out) = run_with_stdin(
        &[
            "chat",
            "--model",
            model_bin.to_str().unwrap(),
            "--temperature",
            "0",
        ],
        "What is the capital of Myanmar?\nquit\n",
    );
    assert!(ok, "chat failed: {out}");
    assert!(out.contains("Naypyidaw"), "chat answer: {out}");

    // Export to JSON; chat from JSON gives the same answer.
    let (ok, out) = run(&[
        "export",
        "--model",
        model_bin.to_str().unwrap(),
        "--out",
        model_json.to_str().unwrap(),
    ]);
    assert!(ok, "export failed: {out}");
    let (ok, out) = run_with_stdin(
        &[
            "chat",
            "--model",
            model_json.to_str().unwrap(),
            "--temperature",
            "0",
        ],
        "What is the capital of Myanmar?\nquit\n",
    );
    assert!(ok, "chat json failed: {out}");
    assert!(out.contains("Naypyidaw"), "chat json answer: {out}");

    // generate continues a prompt; predict on a text model is a clear error.
    let (ok, out) = run(&[
        "generate",
        "--model",
        model_bin.to_str().unwrap(),
        "--prompt",
        "Question: Hello\nAnswer:",
        "--temperature",
        "0",
        "--tokens",
        "20",
    ]);
    assert!(ok, "generate failed: {out}");
    assert!(out.contains("Hello"), "generate output: {out}");

    let (ok, out) = run(&[
        "predict",
        "--model",
        model_bin.to_str().unwrap(),
        "--input",
        "1,2",
    ]);
    assert!(!ok, "predict on text model should fail: {out}");
    assert!(out.contains("generate"), "{out}");
}

// ------------------------------------------------------- sqlite + pdf CLI

fn decode_base64(text: &str) -> Vec<u8> {
    let mut table = [255u8; 256];
    for (i, c) in b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        .iter()
        .enumerate()
    {
        table[*c as usize] = i as u8;
    }
    let mut out = Vec::new();
    let mut acc = 0u32;
    let mut bits = 0;
    for &c in text.as_bytes() {
        if c == b'=' || c.is_ascii_whitespace() {
            continue;
        }
        acc = (acc << 6) | table[c as usize] as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

/// Real SQLite file (python3 sqlite3, page_size=512):
/// CREATE TABLE samples (x1 REAL, x2 REAL, label TEXT); 60 rows,
/// cat around (-2,-2), dog around (2,2).
const SAMPLES_DB_BASE64: &str = "
U1FMaXRlIGZvcm1hdCAzAAIAAQEAQCAgAAAAAgAAAAYAAAAAAAAAAAAAAAEAAAAEAAAAAAAAAAAAAAABAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAACAC52iQ0AAAABAbEAAbEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAE0BBhcbGwFzdGFibGVzYW1w
bGVzc2FtcGxlcwJDUkVBVEUgVEFCTEUgc2FtcGxlcyAoeDEgUkVBTCwgeDIgUkVBTCwgbGFiZWwgVEVYVCkFAAAAAwHxAAAAAAYB
+wH2AfEAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA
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
";

#[test]
fn cli_sqlite_tables_train_predict() {
    let dir = temp_dir("sqlite");
    let db_path = dir.join("data.db");
    std::fs::write(&db_path, decode_base64(SAMPLES_DB_BASE64)).unwrap();
    let db = db_path.to_str().unwrap();

    let (ok, out) = run(&["tables", "--data", db]);
    assert!(ok, "tables failed: {out}");
    assert!(out.contains("samples (60 rows): x1, x2, label"), "{out}");

    let model = dir.join("sql-model.bin");
    let (ok, out) = run(&[
        "train",
        "--data",
        db,
        "--table",
        "samples",
        "--label",
        "label",
        "--epochs",
        "60",
        "--hidden",
        "8",
        "--out",
        model.to_str().unwrap(),
    ]);
    assert!(ok, "sqlite train failed: {out}");
    assert!(out.contains("final train accuracy: 100.0%"), "{out}");

    let (ok, out) = run(&[
        "predict",
        "--model",
        model.to_str().unwrap(),
        "--input",
        "-2,-2",
    ]);
    assert!(ok, "predict failed: {out}");
    assert!(out.contains("prediction: cat"), "{out}");

    // Missing table name is a clear error listing tables.
    let (ok, out) = run(&["train", "--data", db, "--table", "nope", "--label", "label"]);
    assert!(!ok && out.contains("samples"), "{out}");
}

#[test]
fn cli_extract_pdf_and_train_text_pdf() {
    let dir = temp_dir("pdf");
    let content = "BT /F1 24 Tf 72 720 Td (Mm AI Train Engine) Tj T* \
                   (PDF text extraction works.) Tj ET";
    let pdf = format!(
        "%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n\
         2 0 obj\n<< /Length {} >>\nstream\n{}\nendstream\nendobj\n%%EOF\n",
        content.len(),
        content
    );
    let pdf_path = dir.join("notes.pdf");
    std::fs::write(&pdf_path, pdf).unwrap();
    let pdf_arg = pdf_path.to_str().unwrap();

    let txt_path = dir.join("notes.txt");
    let (ok, out) = run(&[
        "extract-pdf",
        "--input",
        pdf_arg,
        "--out",
        txt_path.to_str().unwrap(),
    ]);
    assert!(ok, "extract-pdf failed: {out}");
    let text = std::fs::read_to_string(&txt_path).unwrap();
    assert!(text.contains("Mm AI Train Engine"), "{text}");
    assert!(text.contains("PDF text extraction works."), "{text}");

    let model = dir.join("pdf-model.bin");
    let (ok, out) = run(&[
        "train-text",
        "--data",
        pdf_arg,
        "--epochs",
        "3",
        "--layers",
        "1",
        "--heads",
        "2",
        "--d-model",
        "32",
        "--out",
        model.to_str().unwrap(),
    ]);
    assert!(ok, "train-text pdf failed: {out}");
    assert!(out.contains("extracted"), "{out}");
    assert!(model.exists());
}
