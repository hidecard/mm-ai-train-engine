//! FFI ensemble explain (v1.9): `mmte_explain_ensemble_json` (and
//! the ensemble form of `mmte_explain_json`) explain an
//! `mmte-ensemble` GGUF bundle's averaged predictions, while the
//! original single-model `model_json` request keeps working.

use std::ffi::{c_char, CStr, CString};

use mm_ai_train_engine::checkpoint::{model_to_json_string, ModelFile};
use mm_ai_train_engine::ensemble::{ensemble_gguf_bytes, EnsembleModel};
use mm_ai_train_engine::ffi::{mmte_explain_ensemble_json, mmte_explain_json, mmte_free_string};
use mm_ai_train_engine::gguf::save_mlp_gguf;
use mm_ai_train_engine::nn::{Activation, Param};

/// Classification member: logits `[-k*x, k*x]`, feature `y` ignored
/// (`k = 0` is a member that always predicts 50/50).
fn class_member(k: f32) -> ModelFile {
    ModelFile {
        sizes: vec![2, 2],
        activation: Activation::Relu,
        classification: true,
        feature_names: vec!["x".into(), "y".into()],
        label_name: "label".into(),
        class_names: vec!["neg".into(), "pos".into()],
        output_names: Vec::new(),
        mean: vec![0.0, 0.0],
        std: vec![1.0, 1.0],
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.1,
        final_accuracy: Some(1.0),
        params: vec![
            Param::new("layer0.weight", vec![2, 2], vec![-k, k, 0.0, 0.0]).unwrap(),
            Param::new("layer0.bias", vec![2], vec![0.0, 0.0]).unwrap(),
        ],
    }
}

/// One signal member + one 50/50 member: only the averaged
/// prediction scores baseline 1.0 on the CSV below (the second
/// member alone would score 0.5), so a perfect baseline proves
/// both members were averaged, not one member explained.
fn classification_ensemble() -> EnsembleModel {
    EnsembleModel::new(vec![class_member(2.0), class_member(0.0)]).unwrap()
}

const CLASS_CSV: &str = "x,y,label\\n-2,1,neg\\n-2,-1,neg\\n2,1,pos\\n2,-1,pos\\n\
                         -3,0,neg\\n3,0,pos\\n-1,2,neg\\n1,-2,pos";

/// Regression member: output `k*x`, feature `y` ignored.
fn regression_member(k: f32) -> ModelFile {
    ModelFile {
        sizes: vec![2, 1],
        activation: Activation::Relu,
        classification: false,
        feature_names: vec!["x".into(), "y".into()],
        label_name: "target".into(),
        class_names: Vec::new(),
        output_names: vec!["target".into()],
        mean: vec![0.0, 0.0],
        std: vec![1.0, 1.0],
        target_mean: Vec::new(),
        target_std: Vec::new(),
        final_loss: 0.1,
        final_accuracy: None,
        params: vec![
            Param::new("layer0.weight", vec![2, 1], vec![k, 0.0]).unwrap(),
            Param::new("layer0.bias", vec![1], vec![0.0]).unwrap(),
        ],
    }
}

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

fn json_escape(text: &str) -> String {
    let mut out = String::new();
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c => out.push(c),
        }
    }
    out
}

fn call(f: extern "C" fn(*const c_char) -> *mut c_char, input: &str) -> String {
    let input = CString::new(input).unwrap();
    let ptr = f(input.as_ptr());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh FFI result string.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn ensemble_request(bytes: &[u8], csv: &str, label: &str) -> String {
    format!(
        "{{\"model_gguf_base64\":\"{}\",\"csv\":\"{csv}\",\"label\":\"{label}\",\
         \"repeats\":10,\"seed\":42}}",
        b64_encode(bytes)
    )
}

#[test]
fn ffi_explain_ensemble_classification_averages_members() {
    let bytes = ensemble_gguf_bytes(&classification_ensemble()).unwrap();
    let request = ensemble_request(&bytes, CLASS_CSV, "label");
    // Both entry points accept the ensemble form identically.
    let reply = call(mmte_explain_ensemble_json, &request);
    assert_eq!(call(mmte_explain_json, &request), reply);
    for needle in [
        "\"ok\":true",
        "\"kind\":\"ensemble\"",
        "\"architecture\":\"mmte-ensemble\"",
        "\"members\":2",
        "\"metric\":\"accuracy\"",
        "\"baseline\":1",
        "\"rows\":8",
    ] {
        assert!(reply.contains(needle), "missing {needle}: {reply}");
    }
    // Signal feature x ranks before ignored y, with all the share.
    let x_at = reply.find("\"name\":\"x\"").unwrap();
    let y_at = reply.find("\"name\":\"y\"").unwrap();
    assert!(x_at < y_at, "{reply}");
    assert!(reply.contains("\"share\":1"), "{reply}");
}

#[test]
fn ffi_explain_ensemble_regression() {
    // Members predict 3x and 2x; the average 2.5x is the target.
    let ensemble =
        EnsembleModel::new(vec![regression_member(3.0), regression_member(2.0)]).unwrap();
    let bytes = ensemble_gguf_bytes(&ensemble).unwrap();
    let csv = "x,y,target\\n-2,1,-5\\n-1,-1,-2.5\\n1,2,2.5\\n2,-2,5\\n0,3,0\\n3,0,7.5";
    let reply = call(
        mmte_explain_ensemble_json,
        &ensemble_request(&bytes, csv, "target"),
    );
    for needle in [
        "\"ok\":true",
        "\"kind\":\"ensemble\"",
        "\"members\":2",
        "\"metric\":\"rmse\"",
        "\"baseline\":0",
    ] {
        assert!(reply.contains(needle), "missing {needle}: {reply}");
    }
    assert!(
        reply.find("\"name\":\"x\"").unwrap() < reply.find("\"name\":\"y\"").unwrap(),
        "{reply}"
    );
}

#[test]
fn ffi_explain_single_model_json_still_works() {
    // Backward compat: the v1.8 request shape, unchanged reply
    // apart from the added kind field.
    let model_json = model_to_json_string(&class_member(2.0)).unwrap();
    let request = format!(
        "{{\"model_json\":\"{}\",\"csv\":\"{CLASS_CSV}\",\"label\":\"label\"}}",
        json_escape(&model_json)
    );
    let reply = call(mmte_explain_json, &request);
    for needle in [
        "\"ok\":true",
        "\"kind\":\"mlp\"",
        "\"metric\":\"accuracy\"",
        "\"baseline\":1",
    ] {
        assert!(reply.contains(needle), "missing {needle}: {reply}");
    }
    assert!(!reply.contains("\"members\""), "{reply}");
}

#[test]
fn ffi_explain_ensemble_bad_input_is_error_json_not_crash() {
    let bytes = ensemble_gguf_bytes(&classification_ensemble()).unwrap();
    let b64 = b64_encode(&bytes);
    let model_json = json_escape(&model_to_json_string(&class_member(2.0)).unwrap());

    // Both model sources, and neither.
    let both = format!(
        "{{\"model_json\":\"{model_json}\",\"model_gguf_base64\":\"{b64}\",\
         \"csv\":\"{CLASS_CSV}\",\"label\":\"label\"}}"
    );
    let reply = call(mmte_explain_ensemble_json, &both);
    assert!(reply.contains("exactly one"), "{reply}");
    let reply = call(
        mmte_explain_ensemble_json,
        &format!("{{\"csv\":\"{CLASS_CSV}\",\"label\":\"label\"}}"),
    );
    assert!(reply.contains("model_gguf_base64"), "{reply}");

    // Bad base64 / not GGUF / truncated bundle.
    for bad in ["!!!", &b64_encode(b"not a gguf"), &b64_encode(&bytes[..32])] {
        let reply = call(
            mmte_explain_ensemble_json,
            &format!(
                "{{\"model_gguf_base64\":\"{bad}\",\"csv\":\"{CLASS_CSV}\",\
                 \"label\":\"label\"}}"
            ),
        );
        assert!(reply.contains("\"error\""), "{reply}");
    }

    // A single-MLP GGUF is named, with the right request field.
    let dir = std::env::temp_dir().join(format!(
        "mm-ai-train-explain-ensemble-ffi-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let mlp_path = dir.join("single.gguf");
    save_mlp_gguf(&mlp_path, &class_member(2.0)).unwrap();
    let mlp_bytes = std::fs::read(&mlp_path).unwrap();
    let reply = call(
        mmte_explain_ensemble_json,
        &ensemble_request(&mlp_bytes, CLASS_CSV, "label"),
    );
    assert!(reply.contains("mmte-mlp"), "{reply}");
    assert!(reply.contains("model_json"), "{reply}");
    let _ = std::fs::remove_dir_all(&dir);

    // Unknown class in the CSV.
    let csv = "x,y,label\\n2,1,maybe\\n-2,1,neg";
    let reply = call(
        mmte_explain_ensemble_json,
        &ensemble_request(&bytes, csv, "label"),
    );
    assert!(reply.contains("not a model class"), "{reply}");

    // Null is safe.
    let ptr = mmte_explain_ensemble_json(std::ptr::null());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh FFI result string.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    assert!(text.contains("\"error\""), "{text}");
}
