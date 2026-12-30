//! Sampling controls (top-p nucleus + repetition penalty) across
//! the library, CLI, FFI and web server. The legacy temperature /
//! top-k path must stay bit-identical when the new controls are
//! off (top_p 1.0, repetition_penalty 1.0).

use std::ffi::{CStr, CString};
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::time::Duration;

use mm_ai_train_engine::checkpoint::{save_text_model_any, AnyModelFile, TextModelFile};
use mm_ai_train_engine::ffi::{mmte_chat_json, mmte_chat_with_sampling_json, mmte_free_string};
use mm_ai_train_engine::gpt::{
    sample_token, sample_token_with_sampling, Gpt, GptConfig, SamplingConfig,
};
use mm_ai_train_engine::llama::{Llama, LlamaConfig};
use mm_ai_train_engine::rng::Rng;
use mm_ai_train_engine::serve::spawn_server;
use mm_ai_train_engine::tokenizer::Tokenizer;

fn config(temperature: f32, top_k: usize, top_p: f32, repetition_penalty: f32) -> SamplingConfig {
    SamplingConfig {
        temperature,
        top_k,
        top_p,
        repetition_penalty,
    }
}

// ------------------------------------------------------------ top-p

#[test]
fn top_p_small_keeps_only_the_top_token() {
    // Token 1 dominates: softmax mass ~0.9999, so any nucleus
    // below that keeps token 1 alone, whatever the seed.
    let logits = [0.0f32, 10.0, 0.0, 0.0, -5.0];
    for seed in 0..50u64 {
        let picked = sample_token_with_sampling(
            &logits,
            &[],
            &config(1.0, 0, 0.5, 1.0),
            &mut Rng::new(seed),
        );
        assert_eq!(picked, 1, "seed {seed}");
    }
    // Cumulative masses here are ~0.68 / 0.93 / 0.97 / 1.0, so
    // top_p 0.6 keeps only token 0 and top_p 0.9 keeps {0, 1} —
    // and both survivors really do get sampled.
    let logits = [3.0f32, 2.0, 0.0, 0.0];
    let mut seen = [false; 4];
    for seed in 0..200u64 {
        let only_top = sample_token_with_sampling(
            &logits,
            &[],
            &config(1.0, 0, 0.6, 1.0),
            &mut Rng::new(seed),
        );
        assert_eq!(only_top, 0, "seed {seed}");
        let nucleus = sample_token_with_sampling(
            &logits,
            &[],
            &config(1.0, 0, 0.9, 1.0),
            &mut Rng::new(seed),
        );
        assert!(
            nucleus <= 1,
            "seed {seed} picked {nucleus} outside the nucleus"
        );
        seen[nucleus] = true;
    }
    assert!(seen[0] && seen[1], "both nucleus tokens sampled: {seen:?}");
}

#[test]
fn top_p_one_and_penalty_one_match_the_legacy_sampler() {
    // Varied logits / temperatures / top-k, a non-empty seen set:
    // with the new controls off, picks and RNG consumption must be
    // exactly the historical sample_token behaviour.
    let cases: &[(&[f32], f32, usize)] = &[
        (&[1.0, 2.0, 0.5, -1.0, 3.0], 0.8, 40),
        (&[1.0, 2.0, 0.5, -1.0, 3.0], 0.8, 2),
        (&[0.1, 0.2, 0.3], 1.5, 0),
        (&[5.0, 5.0, 5.0, 5.0], 0.7, 3),
        (&[-2.0, -1.0, 0.0, 1.0], 0.0, 40), // greedy: no RNG draw
        (&[2.0, 1.0], -1.0, 0),             // greedy too
    ];
    for (logits, temperature, top_k) in cases {
        let mut legacy_rng = Rng::new(1234);
        let mut sampling_rng = Rng::new(1234);
        for _ in 0..100 {
            let legacy = sample_token(logits, *temperature, *top_k, &mut legacy_rng);
            let sampling = sample_token_with_sampling(
                logits,
                &[0, 1, 1, 2],
                &config(*temperature, *top_k, 1.0, 1.0),
                &mut sampling_rng,
            );
            assert_eq!(legacy, sampling, "logits {logits:?} temp {temperature}");
        }
        assert_eq!(
            legacy_rng.state(),
            sampling_rng.state(),
            "RNG consumption diverged for temp {temperature}"
        );
    }
}

// ------------------------------------------------- repetition penalty

#[test]
fn repetition_penalty_flips_the_greedy_choice_away_from_seen_tokens() {
    // Positive logits: seen token 0 is divided by the penalty.
    let logits = [2.0f32, 1.9, 0.0];
    let greedy = config(0.0, 0, 1.0, 1.0);
    assert_eq!(
        sample_token_with_sampling(&logits, &[0], &greedy, &mut Rng::new(1)),
        0,
        "penalty 1.0 must not change the greedy pick"
    );
    assert_eq!(
        sample_token_with_sampling(&logits, &[0], &config(0.0, 0, 1.0, 2.0), &mut Rng::new(1)),
        1,
        "2.0 / 2 = 1.0 < 1.9, so the unseen token wins"
    );
    // Negative logits: seen token 0 is multiplied (pushed down).
    let logits = [-1.0f32, -1.5, -3.0];
    assert_eq!(
        sample_token_with_sampling(&logits, &[0], &config(0.0, 0, 1.0, 2.0), &mut Rng::new(1)),
        1,
        "-1.0 * 2 = -2.0 < -1.5, so the unseen token wins"
    );
    // Applied once per distinct seen token, not per occurrence:
    // 4.0 / 2 = 2.0 still beats 1.5 (three applications would not).
    let logits = [4.0f32, 1.5];
    assert_eq!(
        sample_token_with_sampling(
            &logits,
            &[0, 0, 0],
            &config(0.0, 0, 1.0, 2.0),
            &mut Rng::new(1)
        ),
        0
    );
    // Out-of-vocabulary seen ids are ignored, not a panic.
    assert_eq!(
        sample_token_with_sampling(&logits, &[99], &config(0.0, 0, 1.0, 2.0), &mut Rng::new(1)),
        0
    );
}

// -------------------------------------------------------- validation

#[test]
fn invalid_sampling_configs_are_clear_errors() {
    assert!(SamplingConfig::default().validate().is_ok());
    assert_eq!(SamplingConfig::default().temperature, 0.8);
    assert_eq!(SamplingConfig::default().top_k, 40);
    assert_eq!(SamplingConfig::default().top_p, 1.0);
    assert_eq!(SamplingConfig::default().repetition_penalty, 1.0);
    // Greedy temperatures stay valid; top_k 0 (off) too.
    assert!(config(0.0, 0, 1.0, 1.0).validate().is_ok());
    assert!(config(-2.0, 0, 0.01, 0.5).validate().is_ok());

    for (bad, field) in [
        (config(f32::NAN, 40, 1.0, 1.0), "temperature"),
        (config(f32::INFINITY, 40, 1.0, 1.0), "temperature"),
        (config(0.8, 40, 0.0, 1.0), "top_p"),
        (config(0.8, 40, -0.1, 1.0), "top_p"),
        (config(0.8, 40, 1.01, 1.0), "top_p"),
        (config(0.8, 40, f32::NAN, 1.0), "top_p"),
        (config(0.8, 40, 1.0, 0.0), "repetition_penalty"),
        (config(0.8, 40, 1.0, -1.0), "repetition_penalty"),
        (config(0.8, 40, 1.0, f32::INFINITY), "repetition_penalty"),
    ] {
        let err = bad.validate().unwrap_err().to_string();
        assert!(err.contains(field), "error should name {field}: {err}");
    }
    // Builders compose.
    let built = SamplingConfig::default()
        .with_temperature(0.0)
        .with_top_k(0)
        .with_top_p(0.9)
        .with_repetition_penalty(1.2);
    assert_eq!(built, config(0.0, 0, 0.9, 1.2));
}

// ------------------------------------------------- model generation

fn tiny_gpt() -> Gpt {
    let cfg = GptConfig {
        vocab_size: 300,
        context: 16,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
    };
    Gpt::new(cfg, &mut Rng::new(42)).unwrap()
}

#[test]
fn gpt_cached_and_uncached_agree_under_greedy_penalty() {
    let model = tiny_gpt();
    let prompt = [72usize, 101, 108, 108, 111];
    let sampling = config(0.0, 0, 1.0, 1.3);
    let cached = model
        .generate_with_sampling(&prompt, 12, &sampling, &mut Rng::new(7))
        .unwrap();
    let uncached = model
        .generate_uncached_with_sampling(&prompt, 12, &sampling, &mut Rng::new(7))
        .unwrap();
    assert_eq!(cached, uncached);
    assert!(!cached.is_empty());

    // Legacy generate == generate_with_sampling with the new
    // controls off, sampled path included (same picks, same RNG).
    let mut legacy_rng = Rng::new(99);
    let legacy = model
        .generate(&prompt, 12, 0.8, 40, &mut legacy_rng)
        .unwrap();
    let mut sampling_rng = Rng::new(99);
    let sampling_out = model
        .generate_with_sampling(&prompt, 12, &config(0.8, 40, 1.0, 1.0), &mut sampling_rng)
        .unwrap();
    assert_eq!(legacy, sampling_out);
    assert_eq!(legacy_rng.state(), sampling_rng.state());

    // Invalid config: error before generating, both paths.
    let bad = config(0.8, 40, 2.0, 1.0);
    assert!(model
        .generate_with_sampling(&prompt, 4, &bad, &mut Rng::new(1))
        .is_err());
    assert!(model
        .generate_uncached_with_sampling(&prompt, 4, &bad, &mut Rng::new(1))
        .is_err());
}

#[test]
fn llama_cached_and_uncached_agree_under_greedy_penalty() {
    let cfg = LlamaConfig {
        vocab_size: 300,
        context: 16,
        d_model: 32,
        n_layer: 2,
        n_head: 4,
        n_kv_head: 2,
        ffn_dim: 64,
        rope_theta: 10000.0,
        rms_eps: 1e-5,
        tied_embeddings: true,
    };
    let model = Llama::new(cfg, &mut Rng::new(42)).unwrap();
    let prompt = [72usize, 101, 108, 108, 111];
    let sampling = config(0.0, 0, 1.0, 1.3);
    let cached = model
        .generate_with_sampling(&prompt, 12, &sampling, &mut Rng::new(7))
        .unwrap();
    let uncached = model
        .generate_uncached_with_sampling(&prompt, 12, &sampling, &mut Rng::new(7))
        .unwrap();
    assert_eq!(cached, uncached);

    let mut legacy_rng = Rng::new(99);
    let legacy = model
        .generate(&prompt, 12, 0.8, 40, &mut legacy_rng)
        .unwrap();
    let mut sampling_rng = Rng::new(99);
    let sampling_out = model
        .generate_with_sampling(&prompt, 12, &config(0.8, 40, 1.0, 1.0), &mut sampling_rng)
        .unwrap();
    assert_eq!(legacy, sampling_out);
    assert_eq!(legacy_rng.state(), sampling_rng.state());
    assert!(model
        .generate_with_sampling(&prompt, 4, &config(0.8, 40, 1.0, 0.0), &mut Rng::new(1))
        .is_err());
}

// ------------------------------------------------------------ fixtures

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-sampling-v22-{}-{tag}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

/// A tiny untrained text model file (bin + gguf) plus its GGUF
/// bytes: generation runs and decodes, which is all the plumbing
/// tests need.
fn tiny_text_model_files(dir: &PathBuf) -> (PathBuf, Vec<u8>) {
    let corpus = "Question: Hello?\nAnswer: Hello! How are you? ".repeat(10);
    let tok = Tokenizer::train(&corpus, 300).unwrap();
    let cfg = GptConfig {
        vocab_size: tok.vocab_size(),
        context: 32,
        d_model: 16,
        n_layer: 1,
        n_head: 2,
    };
    let model = Gpt::new(cfg, &mut Rng::new(42)).unwrap();
    let file = TextModelFile {
        config: cfg,
        merges: tok.merges().to_vec(),
        final_loss: 1.0,
        train_tokens: 100,
        params: model.params().to_vec(),
    };
    let bin_path = dir.join("tiny.bin");
    save_text_model_any(&bin_path, &file).unwrap();
    let gguf_path = dir.join("tiny.gguf");
    save_text_model_any(&gguf_path, &file).unwrap();
    let gguf_bytes = std::fs::read(&gguf_path).unwrap();
    (bin_path, gguf_bytes)
}

// ---------------------------------------------------------------- CLI

fn run(args: &[&str]) -> (bool, String) {
    let output = Command::new(env!("CARGO_BIN_EXE_mm-ai-train"))
        .args(args)
        .output()
        .unwrap();
    let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&output.stderr));
    (output.status.success(), text)
}

fn run_with_stdin(args: &[&str], stdin_text: &str) -> (bool, String) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_mm-ai-train"))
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
fn cli_generate_and_chat_accept_sampling_flags_and_reject_bad_values() {
    let dir = temp_dir("cli");
    let (model, _) = tiny_text_model_files(&dir);
    let model = model.to_str().unwrap();

    // Help names both flags on both commands.
    for cmd in ["generate", "chat"] {
        let (ok, out) = run(&[cmd, "--help"]);
        assert!(ok, "{cmd} --help failed: {out}");
        assert!(out.contains("--top-p"), "{cmd} help lacks --top-p: {out}");
        assert!(
            out.contains("--repetition-penalty"),
            "{cmd} help lacks --repetition-penalty: {out}"
        );
    }

    // Valid flags generate.
    let (ok, out) = run(&[
        "generate",
        "--model",
        model,
        "--prompt",
        "Hello",
        "--tokens",
        "5",
        "--top-p",
        "0.9",
        "--repetition-penalty",
        "1.2",
    ]);
    assert!(ok, "generate with sampling flags failed: {out}");
    assert!(out.contains("Hello"), "generate output: {out}");

    // Valid flags chat (greedy + penalty, one question).
    let (ok, out) = run_with_stdin(
        &[
            "chat",
            "--model",
            model,
            "--temperature",
            "0",
            "--tokens",
            "5",
            "--top-p",
            "0.9",
            "--repetition-penalty",
            "1.2",
        ],
        "Hello?\nquit\n",
    );
    assert!(ok, "chat with sampling flags failed: {out}");
    assert!(out.contains("bot:"), "chat output: {out}");

    // Invalid values are clear errors naming the field.
    for (flag, value, field) in [
        ("--top-p", "0", "top_p"),
        ("--top-p", "1.5", "top_p"),
        ("--top-p", "nan", "top_p"),
        ("--repetition-penalty", "0", "repetition_penalty"),
        ("--repetition-penalty", "-1", "repetition_penalty"),
        ("--temperature", "nan", "temperature"),
        ("--temperature", "inf", "temperature"),
    ] {
        let (ok, out) = run(&[
            "generate", "--model", model, "--prompt", "Hello", flag, value,
        ]);
        assert!(!ok, "generate {flag} {value} should fail: {out}");
        assert!(
            out.contains(field),
            "generate {flag} {value} error should name {field}: {out}"
        );
    }
    let (ok, out) = run(&["chat", "--model", model, "--top-p", "2"]);
    assert!(!ok, "chat --top-p 2 should fail: {out}");
    assert!(out.contains("top_p"), "chat error: {out}");
}

// ---------------------------------------------------------------- FFI

fn ffi_chat(bytes: &[u8], question: &str) -> String {
    let question_c = CString::new(question).unwrap();
    let ptr = mmte_chat_json(bytes.as_ptr(), bytes.len(), question_c.as_ptr());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh mmte_chat_json result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn ffi_chat_sampling(bytes: &[u8], question: &str, options: Option<&str>) -> String {
    let question_c = CString::new(question).unwrap();
    let options_c = options.map(|o| CString::new(o).unwrap());
    let options_ptr = options_c.as_ref().map_or(std::ptr::null(), |o| o.as_ptr());
    let ptr = mmte_chat_with_sampling_json(
        bytes.as_ptr(),
        bytes.len(),
        question_c.as_ptr(),
        options_ptr,
    );
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh mmte_chat_with_sampling_json result.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

#[test]
fn ffi_chat_with_sampling_defaults_match_and_options_validate() {
    let dir = temp_dir("ffi");
    let (_, gguf_bytes) = tiny_text_model_files(&dir);

    // Null / empty / {} options = mmte_chat_json, byte for byte.
    let plain = ffi_chat(&gguf_bytes, "Hello?");
    assert!(plain.contains("\"answer\""), "plain chat: {plain}");
    for options in [None, Some(""), Some("{}"), Some("  ")] {
        assert_eq!(
            ffi_chat_sampling(&gguf_bytes, "Hello?", options),
            plain,
            "options {options:?} should give the default answer"
        );
    }

    // Real options run and answer.
    let reply = ffi_chat_sampling(
        &gguf_bytes,
        "Hello?",
        Some(
            "{\"temperature\": 0, \"top_k\": 0, \"top_p\": 0.9, \
              \"repetition_penalty\": 1.2, \"tokens\": 5, \"seed\": 7}",
        ),
    );
    assert!(reply.contains("\"answer\""), "sampling chat: {reply}");

    // Wrong type / out of range / unknown field / malformed JSON
    // are {"error": ...} naming the problem.
    for (options, needle) in [
        ("{\"top_p\": 0}", "top_p"),
        ("{\"top_p\": 1.5}", "top_p"),
        ("{\"top_p\": \"high\"}", "top_p"),
        ("{\"repetition_penalty\": 0}", "repetition_penalty"),
        ("{\"repetition_penalty\": -1}", "repetition_penalty"),
        ("{\"temperature\": \"warm\"}", "temperature"),
        ("{\"tokens\": -3}", "tokens"),
        ("{\"seed\": 1.5}", "seed"),
        ("{\"bogus\": 1}", "bogus"),
        ("{", "options_json"),
        ("[1, 2]", "options_json"),
    ] {
        let reply = ffi_chat_sampling(&gguf_bytes, "Hello?", Some(options));
        assert!(
            reply.contains("\"error\"") && reply.contains(needle),
            "options {options} should error naming {needle}: {reply}"
        );
    }
}

// --------------------------------------------------------------- serve

fn post_chat(addr: std::net::SocketAddr, body: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .unwrap();
    let request = format!(
        "POST /api/chat HTTP/1.1\r\nHost: localhost\r\n\
         Content-Type: application/json\r\nContent-Length: {}\r\n\
         Connection: close\r\n\r\n{body}",
        body.len()
    );
    stream.write_all(request.as_bytes()).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("no header/body split in response: {raw:?}"));
    let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, body.to_string())
}

#[test]
fn serve_chat_accepts_top_p_and_repetition_penalty_and_validates_them() {
    let config = GptConfig {
        vocab_size: Tokenizer::byte_level().vocab_size(),
        context: 32,
        d_model: 16,
        n_layer: 1,
        n_head: 2,
    };
    let gpt = Gpt::new(config, &mut Rng::new(42)).unwrap();
    let server = spawn_server(
        AnyModelFile::Text(TextModelFile {
            config,
            merges: vec![],
            final_loss: 1.0,
            train_tokens: 100,
            params: gpt.params().to_vec(),
        }),
        "127.0.0.1",
        0,
    )
    .unwrap();
    let addr = server.addr();

    let (status, body) = post_chat(
        addr,
        "{\"message\": \"Hello?\", \"max_tokens\": 5, \"temperature\": 0, \
          \"top_p\": 0.9, \"repetition_penalty\": 1.2}",
    );
    assert_eq!(status, 200, "valid sampling chat: {body}");
    assert!(body.contains("\"reply\""), "body: {body}");

    for (request, needle) in [
        ("{\"message\": \"Hello?\", \"top_p\": 0}", "top_p"),
        ("{\"message\": \"Hello?\", \"top_p\": 1.5}", "top_p"),
        ("{\"message\": \"Hello?\", \"top_p\": \"high\"}", "top_p"),
        (
            "{\"message\": \"Hello?\", \"repetition_penalty\": 0}",
            "repetition_penalty",
        ),
        (
            "{\"message\": \"Hello?\", \"repetition_penalty\": -1}",
            "repetition_penalty",
        ),
    ] {
        let (status, body) = post_chat(addr, request);
        assert_eq!(status, 400, "request {request}: {body}");
        assert!(
            body.contains("\"error\"") && body.contains(needle),
            "request {request} should error naming {needle}: {body}"
        );
    }
}
