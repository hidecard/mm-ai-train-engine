//! Ensemble integration (v1.8 backend): GGUF bundle in the web bot
//! (`serve_ensemble` / `spawn_ensemble_server`), Telegram bot predict
//! path, quantized bundle re-export (Q8_0/Q4_0), honest first-member
//! ONNX export, and app Bot ensemble prediction over the FFI
//! (`mmte_predict_ensemble_json` raw bytes +
//! `mmte_predict_ensemble_base64_json` single-JSON).
//!
//! Hand-built members with known averaging math (same fixtures as
//! tests/ensemble.rs): classification members A (identity) and B
//! (swapped x2) predict [0.425131, 0.574869] for input [1, 0];
//! regression members predict a mean of 18.0 for input [3].

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::time::Duration;

use mm_ai_train_engine::checkpoint::ModelFile;
use mm_ai_train_engine::ensemble::{
    ensemble_gguf_bytes, ensemble_gguf_export, is_ensemble_gguf, load_ensemble_gguf_bytes,
    requantize_ensemble_gguf_bytes, save_ensemble_gguf_quantized, EnsembleModel,
};
use mm_ai_train_engine::ffi::{
    mmte_free_string, mmte_model_info_json, mmte_predict_ensemble_base64_json,
    mmte_predict_ensemble_json,
};
use mm_ai_train_engine::gguf::{parse_gguf_bytes, save_mlp_gguf, Quantization};
use mm_ai_train_engine::nn::{Activation, Param};
use mm_ai_train_engine::onnx::{export_ensemble_onnx_first_member, parse_onnx_model};
use mm_ai_train_engine::serve::spawn_ensemble_server;
use mm_ai_train_engine::telegram::{
    handle_update_json_ensemble, poll_once_ensemble, TelegramBot, TelegramTransport,
};

// ------------------------------------------------------------ fixtures

fn class_member(weight: Vec<f32>, bias: Vec<f32>) -> ModelFile {
    ModelFile {
        sizes: vec![2, 2],
        activation: Activation::Relu,
        classification: true,
        feature_names: vec!["x".into(), "y".into()],
        label_name: "label".into(),
        class_names: vec!["a".into(), "b".into()],
        output_names: Vec::new(),
        mean: vec![0.0, 0.0],
        std: vec![1.0, 1.0],
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.25,
        final_accuracy: Some(0.9),
        params: vec![
            Param::new("layer0.weight", vec![2, 2], weight).unwrap(),
            Param::new("layer0.bias", vec![2], bias).unwrap(),
        ],
    }
}

fn classification_ensemble() -> EnsembleModel {
    EnsembleModel::new(vec![
        class_member(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]),
        class_member(vec![0.0, 2.0, 2.0, 0.0], vec![0.0, 0.0]),
    ])
    .unwrap()
}

fn regression_ensemble() -> EnsembleModel {
    let member = |weight: f32, bias: f32, target_mean: Vec<f32>, target_std: Vec<f32>| ModelFile {
        sizes: vec![1, 1],
        activation: Activation::Relu,
        classification: false,
        feature_names: vec!["x".into()],
        label_name: "y".into(),
        class_names: Vec::new(),
        output_names: vec!["y".into()],
        mean: vec![0.0],
        std: vec![1.0],
        target_mean,
        target_std,
        final_loss: 0.1,
        final_accuracy: None,
        params: vec![
            Param::new("layer0.weight", vec![1, 1], vec![weight]).unwrap(),
            Param::new("layer0.bias", vec![1], vec![bias]).unwrap(),
        ],
    };
    EnsembleModel::new(vec![
        member(2.0, 1.0, vec![10.0], vec![2.0]),
        member(4.0, 0.0, Vec::new(), Vec::new()),
    ])
    .unwrap()
}

/// Members wide enough to hold Q8_0/Q4_0-eligible tensors:
/// sizes [8, 8, 2] -> layer0.weight has 64 values (eligible),
/// the other three tensors (8/16/2) stay F32.
fn wide_ensemble() -> EnsembleModel {
    let member = |scale: f32| {
        let w0: Vec<f32> = (0..64)
            .map(|i| ((i % 13) as f32 - 6.0) * 0.05 * scale)
            .collect();
        let w1: Vec<f32> = (0..16)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.1 * scale)
            .collect();
        ModelFile {
            sizes: vec![8, 8, 2],
            activation: Activation::Tanh,
            classification: true,
            feature_names: (0..8).map(|i| format!("f{i}")).collect(),
            label_name: "wide".into(),
            class_names: vec!["a".into(), "b".into()],
            output_names: Vec::new(),
            mean: vec![0.0; 8],
            std: vec![1.0; 8],
            target_mean: Vec::new(),
            target_std: Vec::new(),
            final_loss: 0.2,
            final_accuracy: Some(0.95),
            params: vec![
                Param::new("layer0.weight", vec![8, 8], w0).unwrap(),
                Param::new("layer0.bias", vec![8], vec![0.01; 8]).unwrap(),
                Param::new("layer1.weight", vec![8, 2], w1).unwrap(),
                Param::new("layer1.bias", vec![2], vec![0.0, 0.0]).unwrap(),
            ],
        }
    };
    EnsembleModel::new(vec![member(1.0), member(-0.7)]).unwrap()
}

// ------------------------------------------------------------ prepared

#[test]
fn prepared_ensemble_predicts_like_the_model_and_resolves_names() {
    let ensemble = classification_ensemble();
    let want = ensemble.predict_proba(&[1.0, 0.0]).unwrap();
    let prepared = ensemble.prepare().unwrap();
    assert_eq!(prepared.len(), 2);
    assert!(prepared.classification());
    assert_eq!(prepared.input_dim(), 2);
    assert_eq!(prepared.output_dim(), 2);
    assert_eq!(prepared.feature_names(), ["x", "y"]);
    assert_eq!(prepared.class_names(), ["a", "b"]);
    assert!(prepared.output_names().is_empty());
    assert_eq!(prepared.predict_proba(&[1.0, 0.0]).unwrap(), want);
    assert_eq!(prepared.predict_class(&[1.0, 0.0]).unwrap(), 1);
    assert!(prepared.predict(&[1.0]).is_err());

    // Empty name lists resolve to training defaults, never blank UI.
    let mut unnamed = class_member(vec![1.0, 0.0, 0.0, 1.0], vec![0.0, 0.0]);
    unnamed.feature_names = Vec::new();
    unnamed.class_names = Vec::new();
    let prepared = EnsembleModel::new(vec![unnamed])
        .unwrap()
        .prepare()
        .unwrap();
    assert_eq!(prepared.feature_names(), ["feature_0", "feature_1"]);
    assert_eq!(prepared.class_names(), ["0", "1"]);
}

// ------------------------------------------------------------ quantized export

#[test]
fn quantized_bundle_export_q8_q4_round_trips_as_ensemble() {
    let ensemble = wide_ensemble();
    let row = [0.5f32, -1.0, 0.25, 2.0, 0.0, 1.0, -0.5, 0.75];
    let exact = ensemble.predict_proba(&row).unwrap();

    for (quant, tolerance) in [(Quantization::Q8_0, 0.02f32), (Quantization::Q4_0, 0.15)] {
        let export = ensemble_gguf_export(&ensemble, quant).unwrap();
        assert_eq!(export.quantization, quant);
        assert_eq!(export.members, 2);
        assert_eq!(export.total_tensors, 8);
        // Only each member's 64-value layer0.weight is eligible.
        assert_eq!(export.quantized_tensors, 2, "{quant:?}");
        assert!(is_ensemble_gguf(&export.bytes));
        let parsed = parse_gguf_bytes(&export.bytes).unwrap();
        assert_eq!(
            parsed.metadata["mmte.quantization"].as_str(),
            Some(quant.name())
        );
        let loaded = load_ensemble_gguf_bytes(&export.bytes).unwrap();
        assert_eq!(loaded.len(), 2);
        let probs = loaded.predict_proba(&row).unwrap();
        for (got, want) in probs.iter().zip(&exact) {
            assert!(
                (got - want).abs() < tolerance,
                "{quant:?} probs {probs:?} vs exact {exact:?}"
            );
        }
        // Re-export from the F32 bundle bytes reaches the same place.
        let f32_bytes = ensemble_gguf_bytes(&ensemble).unwrap();
        let requantized = requantize_ensemble_gguf_bytes(&f32_bytes, quant).unwrap();
        assert_eq!(requantized.quantized_tensors, 2);
        assert_eq!(requantized.bytes, export.bytes);
    }

    // F32 export quantizes nothing and round-trips exactly.
    let export = ensemble_gguf_export(&ensemble, Quantization::F32).unwrap();
    assert_eq!(export.quantized_tensors, 0);
    let loaded = load_ensemble_gguf_bytes(&export.bytes).unwrap();
    assert_eq!(loaded.predict_proba(&row).unwrap(), exact);

    // Path variant returns the same report.
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-ensemble-serve-test-{}",
        std::process::id()
    ));
    let path = dir.join("wide-q8.gguf");
    let report = save_ensemble_gguf_quantized(&path, &ensemble, Quantization::Q8_0).unwrap();
    assert_eq!(report.quantized_tensors, 2);
    assert_eq!(std::fs::read(&path).unwrap(), report.bytes);
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn quantized_export_with_no_eligible_tensor_stays_f32_honestly() {
    // [2, 2] members: every tensor is under 32 values.
    let ensemble = classification_ensemble();
    let export = ensemble_gguf_export(&ensemble, Quantization::Q8_0).unwrap();
    assert_eq!(export.total_tensors, 4);
    assert_eq!(export.quantized_tensors, 0);
    let parsed = parse_gguf_bytes(&export.bytes).unwrap();
    assert!(
        !parsed.metadata.contains_key("mmte.quantization"),
        "no quantization happened, so none may be claimed"
    );
    // Predictions are still exact.
    let loaded = load_ensemble_gguf_bytes(&export.bytes).unwrap();
    assert_eq!(
        loaded.predict_proba(&[1.0, 0.0]).unwrap(),
        ensemble.predict_proba(&[1.0, 0.0]).unwrap()
    );

    // Re-quantize refuses non-ensemble input with a clear error.
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-ensemble-serve-mlp-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let mlp_path = dir.join("single.gguf");
    save_mlp_gguf(&mlp_path, &ensemble.members[0]).unwrap();
    let mlp_bytes = std::fs::read(&mlp_path).unwrap();
    let err = requantize_ensemble_gguf_bytes(&mlp_bytes, Quantization::Q8_0).unwrap_err();
    assert!(err.to_string().contains("mmte-ensemble"), "{err}");
    assert!(requantize_ensemble_gguf_bytes(b"garbage", Quantization::Q4_0).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------ ONNX first member

#[test]
fn onnx_export_is_honest_first_member_only() {
    let ensemble = classification_ensemble();
    let export = export_ensemble_onnx_first_member(&ensemble, true).unwrap();
    assert_eq!(export.exported_member, 0);
    assert_eq!(export.total_members, 2);
    assert_eq!(export.omitted_members, 1);
    assert!(
        export.warning.contains("ONLY member 0 of 2"),
        "{}",
        export.warning
    );
    assert!(export.warning.contains("NOT the averaged ensemble"));

    let parsed = parse_onnx_model(&export.bytes).unwrap();
    assert_eq!(parsed.doc_string, export.warning);
    let meta = |key: &str| {
        parsed
            .metadata
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.clone())
    };
    assert_eq!(meta("mmte.ensemble").as_deref(), Some("true"));
    assert_eq!(meta("mmte.ensemble_members").as_deref(), Some("2"));
    assert_eq!(meta("mmte.ensemble_exported_member").as_deref(), Some("0"));
    assert_eq!(meta("mmte.ensemble_omitted_members").as_deref(), Some("1"));
    assert_eq!(
        meta("mmte.ensemble_warning").as_deref(),
        Some(export.warning.as_str())
    );
    assert_eq!(
        meta("mmte.standardization.mean").as_deref(),
        Some("0.0,0.0")
    );
    // Graph is member 0 alone: identity weight + softmax head, i.e.
    // softmax([1, 0]) for input [1, 0] — NOT the ensemble mean.
    let ops: Vec<&str> = parsed
        .graph
        .nodes
        .iter()
        .map(|n| n.op_type.as_str())
        .collect();
    assert_eq!(ops, ["Gemm", "Softmax"]);
    let weight = parsed
        .graph
        .initializers
        .iter()
        .find(|t| t.name == "layer0.weight")
        .unwrap();
    assert_eq!(weight.values, vec![1.0, 0.0, 0.0, 1.0]);

    // Single-member ensemble omits nothing and says so.
    let single = EnsembleModel::new(vec![ensemble.members[0].clone()]).unwrap();
    let export = export_ensemble_onnx_first_member(&single, false).unwrap();
    assert_eq!(export.omitted_members, 0);
    assert!(export.warning.contains("nothing was omitted"));

    // Softmax on regression is an error, not a wrong graph.
    let err = export_ensemble_onnx_first_member(&regression_ensemble(), true).unwrap_err();
    assert!(err.to_string().contains("regression"), "{err}");
    assert!(export_ensemble_onnx_first_member(&regression_ensemble(), false).is_ok());
}

// ------------------------------------------------------------ web bot

fn http(addr: SocketAddr, request: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(60)))
        .unwrap();
    stream.write_all(request.as_bytes()).unwrap();
    let mut raw = String::new();
    stream.read_to_string(&mut raw).unwrap();
    let (head, body) = raw
        .split_once("\r\n\r\n")
        .unwrap_or_else(|| panic!("no header/body split: {raw:?}"));
    let status: u16 = head.split_whitespace().nth(1).unwrap().parse().unwrap();
    (status, body.to_string())
}

fn get(addr: SocketAddr, path: &str) -> (u16, String) {
    http(
        addr,
        &format!("GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"),
    )
}

fn post_json(addr: SocketAddr, path: &str, body: &str) -> (u16, String) {
    http(
        addr,
        &format!(
            "POST {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n\
             Content-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        ),
    )
}

#[test]
fn ensemble_web_bot_info_predict_and_chat_error() {
    let server = spawn_ensemble_server(classification_ensemble(), "127.0.0.1", 0).unwrap();
    let addr = server.addr();

    let (status, page) = get(addr, "/");
    assert_eq!(status, 200);
    assert!(
        page.contains("info.kind===\"ensemble\""),
        "page handles ensemble kind"
    );

    let (status, info) = get(addr, "/api/info");
    assert_eq!(status, 200, "{info}");
    for needle in [
        "\"kind\":\"ensemble\"",
        "\"architecture\":\"mmte-ensemble\"",
        "\"task\":\"classification\"",
        "\"features\":[\"x\",\"y\"]",
        "\"classes\":[\"a\",\"b\"]",
        "\"members\":2",
        "\"member_sizes\":[[2,2],[2,2]]",
        "\"input_dim\":2",
        "\"output_dim\":2",
    ] {
        assert!(info.contains(needle), "info missing {needle}: {info}");
    }

    // Averaged probabilities: mean of softmax([1,0]) and softmax([0,2]).
    let (status, body) = post_json(addr, "/api/predict", "{\"features\":[1.0,0.0]}");
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("\"prediction\":\"b\""), "{body}");
    assert!(body.contains("\"class_index\":1"), "{body}");
    assert!(body.contains("\"kind\":\"ensemble\""), "{body}");
    assert!(body.contains("\"ensemble_members\":2"), "{body}");
    assert!(body.contains("0.425131"), "{body}");
    assert!(body.contains("0.574869"), "{body}");

    // Chat is a clear 400 naming the ensemble + predict route.
    let (status, body) = post_json(addr, "/api/chat", "{\"message\":\"hello\"}");
    assert_eq!(status, 400, "{body}");
    assert!(
        body.contains("ensemble") && body.contains("/api/predict"),
        "{body}"
    );

    // Wrong width / non-finite are 400s, not panics.
    for bad in ["{\"features\":[1.0]}", "{\"features\":[1.0,\"x\"]}", "{}"] {
        let (status, body) = post_json(addr, "/api/predict", bad);
        assert_eq!(status, 400, "{bad} -> {body}");
        assert!(body.contains("\"error\""), "{body}");
    }
    server.shutdown().unwrap();
}

#[test]
fn ensemble_web_bot_regression_predicts_averaged_output() {
    let server = spawn_ensemble_server(regression_ensemble(), "127.0.0.1", 0).unwrap();
    let addr = server.addr();
    let (status, info) = get(addr, "/api/info");
    assert_eq!(status, 200, "{info}");
    assert!(info.contains("\"task\":\"regression\""), "{info}");
    assert!(info.contains("\"outputs\":[\"y\"]"), "{info}");

    let (status, body) = post_json(addr, "/api/predict", "{\"features\":[3.0]}");
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("\"outputs\":{\"y\":18.000000}"), "{body}");
    assert!(body.contains("\"prediction\":18.000000"), "{body}");
    assert!(body.contains("\"ensemble_members\":2"), "{body}");
    server.shutdown().unwrap();
}

// ------------------------------------------------------------ telegram bot

fn update(id: i64, chat_id: i64, text: &str) -> String {
    format!(
        "{{\"update_id\":{id},\"message\":{{\"chat\":{{\"id\":{chat_id}}},\"text\":{:?}}}}}",
        text
    )
}

#[test]
fn ensemble_telegram_bot_welcome_predict_and_guidance() {
    let bot = TelegramBot::new_ensemble(classification_ensemble()).unwrap();

    let (_, welcome) = bot.handle_update_json(&update(1, 42, "/start")).unwrap();
    assert!(welcome.contains("x, y"), "{welcome}");
    assert!(welcome.contains("Ensemble model (2 members)"), "{welcome}");

    let (chat_id, reply) = bot.handle_update_json(&update(2, 42, "1, 0")).unwrap();
    assert_eq!(chat_id, 42);
    assert!(reply.contains("prediction: b"), "{reply}");
    assert!(reply.contains("a=0.4251"), "{reply}");
    assert!(reply.contains("ensemble of 2 members, averaged"), "{reply}");

    // Wrong count / non-numbers get feature guidance, no prediction.
    for text in ["1", "1, 0, 3", "hello"] {
        let (_, reply) = bot.handle_update_json(&update(3, 42, text)).unwrap();
        assert!(!reply.contains("prediction:"), "{text} -> {reply}");
        assert!(reply.contains("x, y"), "{text} -> {reply}");
    }

    // Free-function twin + regression bot.
    let ensemble = regression_ensemble();
    let (_, reply) = handle_update_json_ensemble(&ensemble, &update(1, 7, "3")).unwrap();
    assert!(reply.contains("y=18.0000"), "{reply}");
    assert!(reply.contains("ensemble of 2 members"), "{reply}");
}

struct FakeTransport {
    updates: String,
    sent: RefCell<Vec<(i64, String)>>,
}

impl TelegramTransport for FakeTransport {
    fn get_updates(
        &self,
        _offset: i64,
        _timeout_secs: u64,
    ) -> mm_ai_train_engine::error::Result<String> {
        Ok(self.updates.clone())
    }
    fn send_message(&self, chat_id: i64, text: &str) -> mm_ai_train_engine::error::Result<()> {
        self.sent.borrow_mut().push((chat_id, text.to_string()));
        Ok(())
    }
}

#[test]
fn ensemble_telegram_poll_once_sends_averaged_reply() {
    let transport = FakeTransport {
        updates: format!(
            "{{\"ok\":true,\"result\":[{},{}]}}",
            update(10, 5, "/start"),
            update(11, 5, "1 0")
        ),
        sent: RefCell::new(Vec::new()),
    };
    let mut offset = 0;
    let sent = poll_once_ensemble(&classification_ensemble(), &transport, &mut offset).unwrap();
    assert_eq!(sent, 2);
    assert_eq!(offset, 12);
    let sent = transport.sent.borrow();
    assert!(
        sent[0].1.contains("Ensemble model (2 members)"),
        "{:?}",
        sent[0]
    );
    assert!(sent[1].1.contains("prediction: b"), "{:?}", sent[1]);
}

// ------------------------------------------------------------ FFI predict

fn b64_encode(bytes: &[u8]) -> String {
    const TABLE: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::new();
    for chunk in bytes.chunks(3) {
        let b = [
            chunk[0] as u32,
            *chunk.get(1).unwrap_or(&0) as u32,
            *chunk.get(2).unwrap_or(&0) as u32,
        ];
        let n = (b[0] << 16) | (b[1] << 8) | b[2];
        out.push(TABLE[(n >> 18) as usize & 63] as char);
        out.push(TABLE[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            TABLE[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            TABLE[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

fn ffi_string(ptr: *mut c_char) -> String {
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh FFI result string.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn ffi_predict_bytes(bytes: &[u8], features_json: &str) -> String {
    let features = CString::new(features_json).unwrap();
    ffi_string(mmte_predict_ensemble_json(
        bytes.as_ptr(),
        bytes.len(),
        features.as_ptr(),
    ))
}

fn ffi_predict_base64(input_json: &str) -> String {
    let input = CString::new(input_json).unwrap();
    ffi_string(mmte_predict_ensemble_base64_json(input.as_ptr()))
}

#[test]
fn ffi_predict_ensemble_bytes_and_base64_agree() {
    let bytes = ensemble_gguf_bytes(&classification_ensemble()).unwrap();

    let by_bytes = ffi_predict_bytes(&bytes, "[1.0, 0.0]");
    for needle in [
        "\"ok\":true",
        "\"kind\":\"ensemble\"",
        "\"architecture\":\"mmte-ensemble\"",
        "\"members\":2",
        "\"task\":\"classification\"",
        "\"classes\":[\"a\",\"b\"]",
        "\"predicted\":\"b\"",
        "\"predicted_index\":1",
    ] {
        assert!(by_bytes.contains(needle), "missing {needle}: {by_bytes}");
    }
    // Averaged probabilities, and honestly no invented logits.
    assert!(by_bytes.contains("0.425130"), "{by_bytes}");
    assert!(!by_bytes.contains("logits"), "{by_bytes}");

    // Object features form + base64 twin (train-ensemble field name
    // and the gguf_b64 alias) give the identical reply.
    assert_eq!(
        ffi_predict_bytes(&bytes, "{\"features\":[1.0,0.0]}"),
        by_bytes
    );
    let b64 = b64_encode(&bytes);
    assert_eq!(
        ffi_predict_base64(&format!(
            "{{\"model_gguf_base64\":\"{b64}\",\"features\":[1.0,0.0]}}"
        )),
        by_bytes
    );
    assert_eq!(
        ffi_predict_base64(&format!(
            "{{\"gguf_b64\":\"{b64}\",\"features\":[1.0,0.0]}}"
        )),
        by_bytes
    );

    // Regression bundle through the same entry points.
    let reg_bytes = ensemble_gguf_bytes(&regression_ensemble()).unwrap();
    let reply = ffi_predict_bytes(&reg_bytes, "[3.0]");
    assert!(reply.contains("\"task\":\"regression\""), "{reply}");
    assert!(reply.contains("\"output_names\":[\"y\"]"), "{reply}");
    assert!(reply.contains("\"outputs\":[18.0]"), "{reply}");
}

#[test]
fn ffi_model_info_describes_ensemble_bundle() {
    let bytes = ensemble_gguf_bytes(&classification_ensemble()).unwrap();
    let info = ffi_string(mmte_model_info_json(bytes.as_ptr(), bytes.len()));
    for needle in [
        "\"kind\":\"ensemble\"",
        "\"architecture\":\"mmte-ensemble\"",
        "\"features\":[\"x\",\"y\"]",
        "\"classes\":[\"a\",\"b\"]",
        "\"members\":2",
        "\"is_text\":false",
    ] {
        assert!(info.contains(needle), "missing {needle}: {info}");
    }
}

#[test]
fn ffi_predict_ensemble_bad_input_is_error_json_not_crash() {
    let bytes = ensemble_gguf_bytes(&classification_ensemble()).unwrap();
    // Wrong feature count / non-number features.
    for features in ["[1.0]", "[1.0,\"x\"]", "not json", "{}"] {
        let reply = ffi_predict_bytes(&bytes, features);
        assert!(reply.contains("\"error\""), "{features} -> {reply}");
    }
    // Garbage / truncated bundle.
    for bad in [&b"not a gguf"[..], &bytes[..bytes.len() / 2]] {
        let reply = ffi_predict_bytes(bad, "[1.0,0.0]");
        assert!(reply.contains("\"error\""), "{reply}");
    }
    // A single-MLP GGUF is named, with the right entry point.
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-ensemble-serve-ffi-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let mlp_path = dir.join("single.gguf");
    save_mlp_gguf(&mlp_path, &classification_ensemble().members[0]).unwrap();
    let mlp_bytes = std::fs::read(&mlp_path).unwrap();
    let reply = ffi_predict_bytes(&mlp_bytes, "[1.0,0.0]");
    assert!(reply.contains("mmte-mlp"), "{reply}");
    assert!(reply.contains("mmte_predict_json"), "{reply}");
    let _ = std::fs::remove_dir_all(&dir);

    // Base64 twin: missing/invalid fields are ok:false errors.
    for input in [
        "{}",
        "{\"features\":[1.0,0.0]}",
        "{\"model_gguf_base64\":\"!!!\",\"features\":[1.0,0.0]}",
        "{\"model_gguf_base64\":42,\"features\":[1.0,0.0]}",
        "not json",
    ] {
        let reply = ffi_predict_base64(input);
        assert!(reply.contains("\"ok\":false"), "{input} -> {reply}");
        assert!(reply.contains("\"error\""), "{input} -> {reply}");
    }

    // Null arguments are safe.
    let features = CString::new("[1.0,0.0]").unwrap();
    for ptr in [
        mmte_predict_ensemble_json(std::ptr::null(), 0, features.as_ptr()),
        mmte_predict_ensemble_json(bytes.as_ptr(), 0, features.as_ptr()),
        mmte_predict_ensemble_json(bytes.as_ptr(), bytes.len(), std::ptr::null()),
        mmte_predict_ensemble_base64_json(std::ptr::null()),
    ] {
        let reply = ffi_string(ptr);
        assert!(reply.contains("\"error\""), "{reply}");
    }
}
