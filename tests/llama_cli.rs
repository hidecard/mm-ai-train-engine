//! End-to-end CLI tests for the llama-architecture text mode:
//! `train-text --arch llama` -> GGUF -> inspect / generate / chat /
//! export (quantized), plus the validation and foreign-file errors.
//! Uses the real `mm-ai-train` binary and `examples/qa.jsonl`.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

use mm_ai_train_engine::gguf::{write_gguf_bytes, MetaValue};

fn bin() -> &'static str {
    env!("CARGO_BIN_EXE_mm-ai-train")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-llama-cli-{}-{tag}",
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

fn qa_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/qa.jsonl")
}

/// Train the small-but-answering llama model shared by the round-trip
/// assertions (deterministic seed; greedy EN + MY answers verified).
fn train_llama(dir: &PathBuf) -> PathBuf {
    let model = dir.join("qa-llama.gguf");
    let (ok, out) = run(&[
        "train-text",
        "--arch",
        "llama",
        "--data",
        qa_path().to_str().unwrap(),
        "--epochs",
        "60",
        "--d-model",
        "32",
        "--context",
        "64",
        "--vocab",
        "384",
        "--lr",
        "0.005",
        "--kv-heads",
        "2",
        "--out",
        model.to_str().unwrap(),
    ]);
    assert!(ok, "train-text --arch llama failed: {out}");
    assert!(
        out.contains("model: llama layers=2 heads=4 kv_heads=2 d_model=32 ffn_dim=88"),
        "{out}"
    );
    assert!(out.contains("final train loss"), "{out}");
    assert!(model.exists());
    model
}

fn chat_greedy(model: &PathBuf) -> String {
    let (ok, out) = run_with_stdin(
        &[
            "chat",
            "--model",
            model.to_str().unwrap(),
            "--temperature",
            "0",
        ],
        "What is the capital of Myanmar?\nမြန်မာနိုင်ငံ၏ မြို့တော်က ဘာလဲ?\nquit\n",
    );
    assert!(ok, "chat failed: {out}");
    out
}

#[test]
fn llama_train_inspect_generate_chat_export_round_trip() {
    let dir = temp_dir("roundtrip");
    let model = train_llama(&dir);

    // The checkpoint really is a llama-architecture GGUF.
    let bytes = std::fs::read(&model).unwrap();
    assert_eq!(&bytes[0..4], b"GGUF");
    let parsed = mm_ai_train_engine::gguf::parse_gguf_bytes(&bytes).unwrap();
    assert_eq!(
        mm_ai_train_engine::gguf::architecture(&parsed),
        Some("llama")
    );

    let (ok, out) = run(&["inspect", "--model", model.to_str().unwrap()]);
    assert!(ok, "inspect failed: {out}");
    assert!(out.contains("task: text-generation (llama)"), "{out}");
    assert!(
        out.contains("architecture: llama layers=2 heads=4 kv_heads=2"),
        "{out}"
    );
    assert!(out.contains("trained on:"), "{out}");
    assert!(out.contains("final train loss:"), "{out}");

    // --llama-compat passes (already llama), with the honest caveat.
    let (ok, out) = run(&[
        "inspect",
        "--model",
        model.to_str().unwrap(),
        "--llama-compat",
        "true",
    ]);
    assert!(ok, "inspect --llama-compat failed: {out}");
    assert!(out.contains("already llama architecture"), "{out}");
    assert!(out.contains("not yet verified"), "{out}");

    // Greedy generate is deterministic across runs.
    let gen_args = [
        "generate",
        "--model",
        model.to_str().unwrap(),
        "--prompt",
        "Question: Hello\nAnswer:",
        "--temperature",
        "0",
        "--tokens",
        "20",
    ];
    let (ok1, gen1) = run(&gen_args);
    let (ok2, gen2) = run(&gen_args);
    assert!(ok1 && ok2, "{gen1} / {gen2}");
    assert_eq!(gen1, gen2, "greedy generate must be deterministic");
    assert!(gen1.contains("Hello"), "{gen1}");

    // Greedy chat answers in English and Myanmar.
    let out = chat_greedy(&model);
    assert!(out.contains("Naypyidaw"), "EN chat answer: {out}");
    assert!(out.contains("နေပြည်တော်"), "MY chat answer: {out}");

    // Quantized export round-trips and still answers.
    let q8 = dir.join("qa-llama-q8.gguf");
    let (ok, out) = run(&[
        "export",
        "--model",
        model.to_str().unwrap(),
        "--out",
        q8.to_str().unwrap(),
        "--quantize",
        "q8_0",
    ]);
    assert!(ok, "export q8_0 failed: {out}");
    assert!(out.contains("llama architecture, quantized q8_0"), "{out}");
    let out = chat_greedy(&q8);
    assert!(out.contains("Naypyidaw"), "q8 EN chat answer: {out}");
    assert!(out.contains("နေပြည်တော်"), "q8 MY chat answer: {out}");

    // --format gguf-llama succeeds for a llama model.
    let fmt_out = dir.join("qa-llama-fmt.gguf");
    let (ok, out) = run(&[
        "export",
        "--model",
        model.to_str().unwrap(),
        "--out",
        fmt_out.to_str().unwrap(),
        "--format",
        "gguf-llama",
    ]);
    assert!(ok, "export --format gguf-llama failed: {out}");
    assert!(fmt_out.exists());

    // GGUF-native: .bin/.json/.onnx exports are clear errors.
    for name in ["x.bin", "x.json"] {
        let (ok, out) = run(&[
            "export",
            "--model",
            model.to_str().unwrap(),
            "--out",
            dir.join(name).to_str().unwrap(),
        ]);
        assert!(!ok, "export to {name} must fail: {out}");
        assert!(out.contains("GGUF-native"), "{out}");
    }
    let (ok, out) = run(&[
        "export",
        "--model",
        model.to_str().unwrap(),
        "--out",
        dir.join("x.onnx").to_str().unwrap(),
    ]);
    assert!(!ok, "export to onnx must fail: {out}");
    assert!(out.contains("ONNX export supports MLP"), "{out}");

    // Wrong-kind commands point at generate/chat.
    for args in [
        vec![
            "predict",
            "--model",
            model.to_str().unwrap(),
            "--input",
            "1,2",
        ],
        vec!["bot", "--model", model.to_str().unwrap()],
        vec![
            "predict-image",
            "--model",
            model.to_str().unwrap(),
            "--input",
            "x.png",
        ],
    ] {
        let (ok, out) = run(&args);
        assert!(!ok, "{args:?} must fail: {out}");
        assert!(out.contains("text (mmte-gpt/llama)"), "{args:?}: {out}");
    }
}

#[test]
fn llama_flag_validation_errors_before_training() {
    let dir = temp_dir("validation");
    let qa = qa_path();
    let qa = qa.to_str().unwrap();

    // --arch llama with a non-.gguf --out: error before data loading
    // (the data path does not even exist) and no file written.
    let out_bin = dir.join("model.bin");
    let (ok, out) = run(&[
        "train-text",
        "--arch",
        "llama",
        "--data",
        dir.join("missing.jsonl").to_str().unwrap(),
        "--out",
        out_bin.to_str().unwrap(),
    ]);
    assert!(!ok, "{out}");
    assert!(out.contains("--out <name>.gguf"), "{out}");
    assert!(!out_bin.exists());

    // Llama-only flags with the default (mmte) arch are errors,
    // never silently ignored.
    for flag in ["--ffn-dim", "--kv-heads", "--rope-theta", "--rms-eps"] {
        let (ok, out) = run(&[
            "train-text",
            "--data",
            qa,
            flag,
            "2",
            "--out",
            dir.join("m.bin").to_str().unwrap(),
        ]);
        assert!(!ok, "{flag} with mmte arch must fail: {out}");
        assert!(out.contains("only applies with --arch llama"), "{out}");
    }

    // Unknown arch names both values.
    let (ok, out) = run(&[
        "train-text",
        "--arch",
        "bogus",
        "--data",
        qa,
        "--out",
        dir.join("m.gguf").to_str().unwrap(),
    ]);
    assert!(!ok, "{out}");
    assert!(out.contains("--arch must be mmte or llama"), "{out}");

    // kv-heads must divide heads; head_dim must be even.
    let (ok, out) = run(&[
        "train-text",
        "--arch",
        "llama",
        "--data",
        qa,
        "--heads",
        "4",
        "--kv-heads",
        "3",
        "--out",
        dir.join("m.gguf").to_str().unwrap(),
    ]);
    assert!(!ok, "{out}");
    assert!(out.contains("--kv-heads"), "{out}");
    let (ok, out) = run(&[
        "train-text",
        "--arch",
        "llama",
        "--data",
        qa,
        "--d-model",
        "36",
        "--heads",
        "4",
        "--out",
        dir.join("m.gguf").to_str().unwrap(),
    ]);
    assert!(!ok, "{out}");
    assert!(out.contains("head_dim"), "{out}");
}

#[test]
fn default_arch_is_mmte_and_config_file_arch_works() {
    let dir = temp_dir("default-config");
    let qa = qa_path();
    let qa = qa.to_str().unwrap();

    // No --arch: unchanged mmte tiny GPT.
    let mmte = dir.join("qa-model.bin");
    let (ok, out) = run(&[
        "train-text",
        "--data",
        qa,
        "--epochs",
        "2",
        "--d-model",
        "32",
        "--out",
        mmte.to_str().unwrap(),
    ]);
    assert!(ok, "default train-text failed: {out}");
    assert!(out.contains("model: tiny GPT"), "{out}");
    let (ok, out) = run(&["inspect", "--model", mmte.to_str().unwrap()]);
    assert!(ok, "{out}");
    assert!(out.contains("task: text-generation (tiny GPT)"), "{out}");

    // [train-text] arch = llama in a config file.
    let config = dir.join("train.conf");
    std::fs::write(
        &config,
        "[train-text]\narch = llama\nepochs = 2\nd-model = 32\n",
    )
    .unwrap();
    let llama = dir.join("qa-llama.gguf");
    let (ok, out) = run(&[
        "train-text",
        "--config",
        config.to_str().unwrap(),
        "--data",
        qa,
        "--out",
        llama.to_str().unwrap(),
    ]);
    assert!(ok, "config arch=train failed: {out}");
    assert!(out.contains("model: llama"), "{out}");
    let (ok, out) = run(&["inspect", "--model", llama.to_str().unwrap()]);
    assert!(ok, "{out}");
    assert!(out.contains("task: text-generation (llama)"), "{out}");
}

#[test]
fn foreign_llama_gguf_is_refused_with_llama_cpp_pointer() {
    let dir = temp_dir("foreign");

    // A real-Llama-shaped file: SentencePiece tokenizer, big vocab.
    let foreign = dir.join("foreign.gguf");
    let metadata = vec![
        (
            "general.architecture".into(),
            MetaValue::Str("llama".into()),
        ),
        (
            "tokenizer.ggml.model".into(),
            MetaValue::Str("llama".into()),
        ),
        ("llama.embedding_length".into(), MetaValue::U32(4096)),
        ("llama.block_count".into(), MetaValue::U32(32)),
        ("llama.context_length".into(), MetaValue::U32(4096)),
        ("llama.vocab_size".into(), MetaValue::U32(32000)),
    ];
    std::fs::write(&foreign, write_gguf_bytes(&metadata, &[]).unwrap()).unwrap();
    for args in [
        vec!["inspect", "--model", foreign.to_str().unwrap()],
        vec![
            "generate",
            "--model",
            foreign.to_str().unwrap(),
            "--prompt",
            "Hello",
        ],
        vec!["chat", "--model", foreign.to_str().unwrap()],
    ] {
        let (ok, out) = run(&args);
        assert!(!ok, "{args:?} must refuse a foreign llama GGUF: {out}");
        assert!(out.contains("use llama.cpp for other GGUFs"), "{out}");
    }

    // Byte-BPE tokenizer but over the tiny-model vocab cap.
    let big = dir.join("big.gguf");
    let metadata = vec![
        (
            "general.architecture".into(),
            MetaValue::Str("llama".into()),
        ),
        ("tokenizer.ggml.model".into(), MetaValue::Str("gpt2".into())),
        ("tokenizer.ggml.merges".into(), MetaValue::ArrayStr(vec![])),
        ("llama.vocab_size".into(), MetaValue::U32(32000)),
    ];
    std::fs::write(&big, write_gguf_bytes(&metadata, &[]).unwrap()).unwrap();
    let (ok, out) = run(&["inspect", "--model", big.to_str().unwrap()]);
    assert!(!ok, "{out}");
    assert!(out.contains("over the 8192 cap"), "{out}");
    assert!(out.contains("use llama.cpp for other GGUFs"), "{out}");
}
