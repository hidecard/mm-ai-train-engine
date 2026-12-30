//! FFI evaluate (v2.1): `mmte_evaluate_json` scores a single
//! tabular model (`model_json`) or an `mmte-ensemble` GGUF bundle
//! (`model_gguf_base64`, averaged predictions) on labelled CSV —
//! the same request shape as explain, minus repeats/seed.
//! Classification and regression, undefined metrics as JSON
//! `null` (never NaN), the small-n `ece_reliable` flag, and
//! error JSON (never a crash) for bad input.

use std::ffi::{c_char, CStr, CString};

use mm_ai_train_engine::checkpoint::{model_to_json_string, ModelFile};
use mm_ai_train_engine::ensemble::{ensemble_gguf_bytes, EnsembleModel};
use mm_ai_train_engine::ffi::{mmte_evaluate_json, mmte_free_string};
use mm_ai_train_engine::nn::{Activation, Param};

/// Classification member: logits `[-k*x, k*x]`, feature `y` ignored
/// (`k = 0` always predicts 50/50).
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

/// 8 rows the k=2 member separates perfectly (4 neg, 4 pos).
/// `\n` stays escaped: this is embedded in a JSON string.
const CLASS_CSV: &str = "x,y,label\\n-2,1,neg\\n-2,-1,neg\\n2,1,pos\\n2,-1,pos\\n\
                         -3,0,neg\\n3,0,pos\\n-1,2,neg\\n1,-2,pos";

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

fn call(input: &str) -> String {
    let input = CString::new(input).unwrap();
    let ptr = mmte_evaluate_json(input.as_ptr());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh FFI result string.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    text
}

fn single_request(model: &ModelFile, csv: &str, label: Option<&str>) -> String {
    let model_json = json_escape(&model_to_json_string(model).unwrap());
    match label {
        Some(label) => {
            format!("{{\"model_json\":\"{model_json}\",\"csv\":\"{csv}\",\"label\":\"{label}\"}}")
        }
        None => format!("{{\"model_json\":\"{model_json}\",\"csv\":\"{csv}\"}}"),
    }
}

fn ensemble_request(bytes: &[u8], csv: &str, label: &str) -> String {
    format!(
        "{{\"model_gguf_base64\":\"{}\",\"csv\":\"{csv}\",\"label\":\"{label}\"}}",
        b64_encode(bytes)
    )
}

/// First `"field":<number>` value in a reply, for comparing
/// metrics without a JSON parser dependency.
fn number_field(reply: &str, field: &str) -> f64 {
    let needle = format!("\"{field}\":");
    let at = reply
        .find(&needle)
        .unwrap_or_else(|| panic!("missing {needle} in {reply}"))
        + needle.len();
    let text: String = reply[at..]
        .chars()
        .take_while(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | 'e' | 'E' | '+'))
        .collect();
    text.parse()
        .unwrap_or_else(|_| panic!("bad number {text:?} in {reply}"))
}

#[test]
fn ffi_evaluate_classification_single_model() {
    let reply = call(&single_request(
        &class_member(2.0),
        CLASS_CSV,
        Some("label"),
    ));
    for needle in [
        "\"ok\":true",
        "\"kind\":\"mlp\"",
        "\"task\":\"classification\"",
        "\"rows\":8",
        "\"label_column\":\"label\"",
        "\"accuracy\":1",
        "\"roc_auc_macro_ovr\":1",
        "\"pr_auc_macro_ovr\":1",
        "\"confusion_matrix\":[[4,0],[0,4]]",
        "\"name\":\"neg\",\"precision\":1,\"recall\":1,\"f1\":1,\"support\":4",
        "\"name\":\"pos\",\"precision\":1,\"recall\":1,\"f1\":1,\"support\":4",
        "\"regression\":null",
        "\"drift\":null",
        // 8 rows: ECE is flagged unreliable, in the flag and notes.
        "\"ece_reliable\":false",
        "ECE is unreliable at this sample size",
    ] {
        assert!(reply.contains(needle), "missing {needle}: {reply}");
    }
    assert!(!reply.contains("\"members\""), "{reply}");
    assert!(!reply.contains("NaN"), "{reply}");
    // Probability metrics are present and sane for a confident,
    // correct model (logits +-2..+-6).
    let log_loss = number_field(&reply, "log_loss");
    assert!(log_loss > 0.0 && log_loss < 0.1, "log_loss {log_loss}");
    let brier = number_field(&reply, "brier_score");
    assert!(brier > 0.0 && brier < 0.05, "brier {brier}");
    let ece = number_field(&reply, "ece");
    assert!((0.0..=1.0).contains(&ece), "ece {ece}");
    // Default 10 calibration bins: top-label + 2 per-class reports.
    assert_eq!(reply.matches("\"lower\":").count(), 30, "{reply}");
}

#[test]
fn ffi_evaluate_label_defaults_to_model_label_name() {
    let reply = call(&single_request(&class_member(2.0), CLASS_CSV, None));
    assert!(reply.contains("\"ok\":true"), "{reply}");
    assert!(reply.contains("\"label_column\":\"label\""), "{reply}");
}

#[test]
fn ffi_evaluate_ece_reliable_at_100_plus_rows() {
    // 120 rows: the 8-row pattern repeated with alternating y.
    let mut csv = String::from("x,y,label");
    for i in 0..120 {
        let (x, label) = if i % 2 == 0 { (-2, "neg") } else { (2, "pos") };
        csv.push_str(&format!("\\n{x},{},{}", i % 3, label));
    }
    let reply = call(&single_request(&class_member(2.0), &csv, Some("label")));
    assert!(reply.contains("\"rows\":120"), "{reply}");
    assert!(reply.contains("\"ece_reliable\":true"), "{reply}");
    assert!(!reply.contains("ECE is unreliable"), "{reply}");
}

#[test]
fn ffi_evaluate_calibration_bins_field() {
    let model_json = json_escape(&model_to_json_string(&class_member(2.0)).unwrap());
    let request = format!(
        "{{\"model_json\":\"{model_json}\",\"csv\":\"{CLASS_CSV}\",\
         \"label\":\"label\",\"calibration_bins\":5}}"
    );
    let reply = call(&request);
    assert!(reply.contains("\"ok\":true"), "{reply}");
    // 5 bins x (top-label + 2 per-class) reports.
    assert_eq!(reply.matches("\"lower\":").count(), 15, "{reply}");
}

#[test]
fn ffi_evaluate_single_class_undefined_auc_is_null() {
    // Only "pos" rows: ROC AUC needs both sides -> null, never
    // NaN; accuracy/log loss still compute.
    let csv = "x,y,label\\n2,1,pos\\n3,0,pos\\n1,-2,pos";
    let reply = call(&single_request(&class_member(2.0), csv, Some("label")));
    for needle in [
        "\"ok\":true",
        "\"accuracy\":1",
        "\"roc_auc_macro_ovr\":null",
        "\"roc_auc_per_class\":[null,null]",
        "single class",
    ] {
        assert!(reply.contains(needle), "missing {needle}: {reply}");
    }
    assert!(!reply.contains("NaN"), "{reply}");
}

#[test]
fn ffi_evaluate_regression_single_model() {
    // Output 2.5x hits every target exactly.
    let csv = "x,y,target\\n-2,1,-5\\n-1,-1,-2.5\\n1,2,2.5\\n2,-2,5\\n0,3,0";
    let reply = call(&single_request(
        &regression_member(2.5),
        csv,
        Some("target"),
    ));
    for needle in [
        "\"ok\":true",
        "\"kind\":\"mlp\"",
        "\"task\":\"regression\"",
        "\"rows\":5",
        "\"classification\":null",
        // No calibration in regression: flag is null, not false.
        "\"ece_reliable\":null",
        "\"name\":\"target\",\"mae\":0,\"rmse\":0,\"r2\":1",
        "\"mae\":0,\"rmse\":0,\"r2\":1",
    ] {
        assert!(reply.contains(needle), "missing {needle}: {reply}");
    }
    assert!(!reply.contains("NaN"), "{reply}");
}

#[test]
fn ffi_evaluate_regression_constant_target_r2_is_null() {
    // Constant actuals: R2 is undefined -> null (never NaN),
    // MAE/RMSE still compute (model predicts 0, target is 3).
    let csv = "x,y,target\\n-2,1,3\\n0,0,3\\n2,-1,3";
    let reply = call(&single_request(
        &regression_member(0.0),
        csv,
        Some("target"),
    ));
    for needle in ["\"ok\":true", "\"mae\":3,\"rmse\":3,\"r2\":null", "n/a"] {
        assert!(reply.contains(needle), "missing {needle}: {reply}");
    }
    assert!(!reply.contains("NaN"), "{reply}");
}

#[test]
fn ffi_evaluate_ensemble_classification_averages_members() {
    // Signal member + 50/50 member: averaged probabilities stay
    // correct (accuracy 1) but less confident than the signal
    // member alone, so log loss rises — proving the bundle was
    // averaged, not one member scored.
    let ensemble = EnsembleModel::new(vec![class_member(2.0), class_member(0.0)]).unwrap();
    let bytes = ensemble_gguf_bytes(&ensemble).unwrap();
    let reply = call(&ensemble_request(&bytes, CLASS_CSV, "label"));
    for needle in [
        "\"ok\":true",
        "\"kind\":\"ensemble\"",
        "\"architecture\":\"mmte-ensemble\"",
        "\"members\":2",
        "\"task\":\"classification\"",
        "\"accuracy\":1",
        "\"confusion_matrix\":[[4,0],[0,4]]",
    ] {
        assert!(reply.contains(needle), "missing {needle}: {reply}");
    }
    let single = call(&single_request(
        &class_member(2.0),
        CLASS_CSV,
        Some("label"),
    ));
    assert!(
        number_field(&reply, "log_loss") > number_field(&single, "log_loss"),
        "ensemble log_loss should exceed single: {reply} vs {single}"
    );
}

#[test]
fn ffi_evaluate_ensemble_regression() {
    // Members predict 3x and 2x; the average 2.5x is the target.
    let ensemble =
        EnsembleModel::new(vec![regression_member(3.0), regression_member(2.0)]).unwrap();
    let bytes = ensemble_gguf_bytes(&ensemble).unwrap();
    let csv = "x,y,target\\n-2,1,-5\\n1,2,2.5\\n2,-2,5\\n0,3,0";
    let reply = call(&ensemble_request(&bytes, csv, "target"));
    for needle in [
        "\"ok\":true",
        "\"kind\":\"ensemble\"",
        "\"members\":2",
        "\"task\":\"regression\"",
        "\"mae\":0,\"rmse\":0,\"r2\":1",
    ] {
        assert!(reply.contains(needle), "missing {needle}: {reply}");
    }
}

#[test]
fn ffi_evaluate_bad_input_is_error_json_not_crash() {
    // Not JSON at all.
    let reply = call("not json");
    assert!(reply.contains("\"ok\":false"), "{reply}");
    assert!(reply.contains("evaluate request json"), "{reply}");

    // Neither model source, and both.
    let reply = call(&format!("{{\"csv\":\"{CLASS_CSV}\",\"label\":\"label\"}}"));
    assert!(reply.contains("model_gguf_base64"), "{reply}");
    let model_json = json_escape(&model_to_json_string(&class_member(2.0)).unwrap());
    let ensemble = EnsembleModel::new(vec![class_member(2.0), class_member(0.0)]).unwrap();
    let b64 = b64_encode(&ensemble_gguf_bytes(&ensemble).unwrap());
    let reply = call(&format!(
        "{{\"model_json\":\"{model_json}\",\"model_gguf_base64\":\"{b64}\",\
         \"csv\":\"{CLASS_CSV}\",\"label\":\"label\"}}"
    ));
    assert!(reply.contains("exactly one"), "{reply}");

    // Missing CSV.
    let reply = call(&format!(
        "{{\"model_json\":\"{model_json}\",\"label\":\"label\"}}"
    ));
    assert!(reply.contains("csv\\\" must be"), "{reply}");

    // Label column that is not in the CSV header.
    let reply = call(&single_request(&class_member(2.0), CLASS_CSV, Some("nope")));
    assert!(reply.contains("\"ok\":false"), "{reply}");
    assert!(reply.contains("nope"), "{reply}");
    assert!(reply.contains("not found"), "{reply}");

    // Non-string label is an error, not silently ignored.
    let reply = call(&format!(
        "{{\"model_json\":\"{model_json}\",\"csv\":\"{CLASS_CSV}\",\"label\":3}}"
    ));
    assert!(reply.contains("label\\\" must name"), "{reply}");

    // A class the model does not know.
    let csv = "x,y,label\\n2,1,maybe\\n-2,1,neg";
    let reply = call(&single_request(&class_member(2.0), csv, Some("label")));
    assert!(reply.contains("not a model class"), "{reply}");

    // Bad base64 bundle.
    let reply = call(&format!(
        "{{\"model_gguf_base64\":\"!!!\",\"csv\":\"{CLASS_CSV}\",\"label\":\"label\"}}"
    ));
    assert!(reply.contains("\"error\""), "{reply}");

    // Null is safe.
    let ptr = mmte_evaluate_json(std::ptr::null::<c_char>());
    assert!(!ptr.is_null());
    // SAFETY: ptr is a fresh FFI result string.
    let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
    mmte_free_string(ptr);
    assert!(text.contains("\"error\""), "{text}");
}

#[test]
fn ffi_evaluate_reference_csv_turns_on_drift() {
    // Held-out eval rows shifted in x vs the training reference:
    // drift is present, sorted, and names both row counts.
    let model_json = json_escape(&model_to_json_string(&class_member(2.0)).unwrap());
    let reference = "x,y,label\\n-2,1,neg\\n-2,-1,neg\\n2,1,pos\\n2,-1,pos\\n-3,0,neg\\n3,0,pos\\n-1,2,neg\\n1,-2,pos";
    let request = format!(
        "{{\"model_json\":\"{model_json}\",\"csv\":\"{CLASS_CSV}\",\
         \"label\":\"label\",\"reference_csv\":\"{reference}\"}}"
    );
    let reply = call(&request);
    for needle in [
        "\"ok\":true",
        "\"drift\":{\"reference_rows\":8,\"eval_rows\":8",
        "\"max_psi\":",
        "\"psi_thresholds\":\"heuristic rule of thumb:",
        "\"name\":\"x\"",
        "\"reference_mean\":",
        "\"mean_shift_std_units\":",
        "\"psi\":",
        "\"level\":",
    ] {
        assert!(reply.contains(needle), "missing {needle}: {reply}");
    }
    assert!(!reply.contains("\"drift\":null"), "{reply}");
    assert!(!reply.contains("NaN"), "{reply}");

    // Empty / null reference skips drift (back-compat), it is
    // not an error.
    for reference_field in ["\"reference_csv\":\"\"", "\"reference_csv\":null"] {
        let request = format!(
            "{{\"model_json\":\"{model_json}\",\"csv\":\"{CLASS_CSV}\",\
             \"label\":\"label\",{reference_field}}}"
        );
        let reply = call(&request);
        assert!(reply.contains("\"ok\":true"), "{reply}");
        assert!(reply.contains("\"drift\":null"), "{reply}");
    }
}

#[test]
fn ffi_evaluate_reference_csv_bad_type_and_over_cap_are_errors() {
    let model_json = json_escape(&model_to_json_string(&class_member(2.0)).unwrap());
    // Non-string reference is a clear error, not silently ignored.
    let reply = call(&format!(
        "{{\"model_json\":\"{model_json}\",\"csv\":\"{CLASS_CSV}\",\
         \"label\":\"label\",\"reference_csv\":3}}"
    ));
    assert!(reply.contains("\"ok\":false"), "{reply}");
    assert!(reply.contains("reference_csv\\\" must be"), "{reply}");

    // Over the 256 KB cap, like csv.
    let big = "x,y,label\\n".to_string() + &"1,2,pos\\n".repeat(40_000);
    assert!(big.len() > 256 * 1024);
    let reply = call(&format!(
        "{{\"model_json\":\"{model_json}\",\"csv\":\"{CLASS_CSV}\",\
         \"label\":\"label\",\"reference_csv\":\"{big}\"}}"
    ));
    assert!(
        reply.contains("\"ok\":false"),
        "{}",
        &reply[..reply.len().min(300)]
    );
    assert!(reply.contains("reference_csv is"), "{reply}");
    assert!(reply.contains("262144-byte limit"), "{reply}");
}
