//! C ABI for embedding the engine in other programs (the Flutter app).
//!
//! Ownership rules:
//! - [`mmte_version`] and [`mmte_last_error`] return pointers owned by
//!   this library. Do NOT free them. The `mmte_last_error` pointer is
//!   valid until the next `mmte_*` call on the same thread.
//! - [`mmte_predict_json`] returns a heap-allocated C string owned by
//!   the caller; free it exactly once with [`mmte_free_string`].
//! - Input strings are borrowed for the duration of the call only.
//!
//! Every function is null-safe and panic-safe (`catch_unwind`): bad
//! input yields a `{"error": "..."}` JSON string (and sets
//! [`mmte_last_error`]), never a crash across the FFI boundary. This is
//! deliberate — the app treats the native library as an enhancement and
//! falls back to its pure-Dart engine if loading or calling fails.

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::checkpoint::parse_model_json;
use crate::formats::{object_field, parse_json_document, Json};

static VERSION: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();

thread_local! {
    static LAST_ERROR: RefCell<Option<CString>> = const { RefCell::new(None) };
}

fn set_last_error(message: &str) {
    // Strip interior NULs so the C string is always well-formed.
    let cleaned: String = message.chars().filter(|c| *c != '\0').collect();
    LAST_ERROR.with(|slot| {
        *slot.borrow_mut() = CString::new(cleaned).ok();
    });
}

fn clear_last_error() {
    LAST_ERROR.with(|slot| *slot.borrow_mut() = None);
}

/// Engine version as a NUL-terminated string (e.g. `"0.6.0"`).
/// Library-owned; do not free.
#[no_mangle]
pub extern "C" fn mmte_version() -> *const c_char {
    VERSION.as_ptr() as *const c_char
}

/// Last error message on this thread, or an empty string if none.
/// Library-owned; do not free. Valid until the next `mmte_*` call on
/// the same thread.
#[no_mangle]
pub extern "C" fn mmte_last_error() -> *const c_char {
    LAST_ERROR.with(|slot| match &*slot.borrow() {
        Some(message) => message.as_ptr(),
        None => c"".as_ptr(),
    })
}

/// Free a string returned by [`mmte_predict_json`]. Null is a no-op.
/// Freeing any other pointer (or freeing twice) is undefined behaviour,
/// as with C `free`.
#[no_mangle]
pub extern "C" fn mmte_free_string(ptr: *mut c_char) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees ptr came from mmte_predict_json and has
    // not been freed before (documented ownership rule above).
    unsafe {
        drop(CString::from_raw(ptr));
    }
}

fn json_escape(value: &str) -> String {
    let mut out = String::with_capacity(value.len() + 2);
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn error_json(message: &str) -> String {
    set_last_error(message);
    format!("{{\"error\": {}}}", json_escape(message))
}

fn parse_features(text: &str) -> Result<Vec<f32>, String> {
    let value = parse_json_document(text).map_err(|e| format!("features json: {e}"))?;
    let items = match &value {
        Json::Arr(items) => items,
        Json::Obj(entries) => match object_field(entries, "features") {
            Some(Json::Arr(items)) => items,
            _ => {
                return Err(
                    "features json: expected an array of numbers or {\"features\": [...]}".into(),
                )
            }
        },
        _ => {
            return Err(
                "features json: expected an array of numbers or {\"features\": [...]}".into(),
            )
        }
    };
    let mut features = Vec::with_capacity(items.len());
    for item in items {
        match item {
            Json::Num(n) if n.is_finite() => features.push(*n as f32),
            _ => return Err("features json: every feature must be a finite number".into()),
        }
    }
    Ok(features)
}

fn predict_inner(model_json: &str, features_json: &str) -> Result<String, String> {
    let model = parse_model_json(model_json).map_err(|e| e.to_string())?;
    let features = parse_features(features_json)?;
    let standardized = model.standardize(&features).map_err(|e| e.to_string())?;
    let mlp = model.to_mlp().map_err(|e| e.to_string())?;
    let raw = mlp.predict(&standardized, 1).map_err(|e| e.to_string())?;
    let outputs = model.display_outputs(&raw);
    if outputs.iter().any(|v| !v.is_finite()) {
        return Err("prediction produced a non-finite value".into());
    }
    if model.classification {
        if model.class_names.len() != outputs.len() {
            return Err(format!(
                "model has {} class names for {} outputs",
                model.class_names.len(),
                outputs.len()
            ));
        }
        let max = outputs.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f64> = outputs.iter().map(|v| ((*v - max) as f64).exp()).collect();
        let sum: f64 = exps.iter().sum();
        let probabilities: Vec<f64> = exps.iter().map(|e| e / sum).collect();
        let best = probabilities
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(i, _)| i)
            .unwrap_or(0);
        let classes: Vec<String> = model.class_names.iter().map(|c| json_escape(c)).collect();
        let probs: Vec<String> = probabilities.iter().map(|p| format!("{p:?}")).collect();
        let logits: Vec<String> = outputs.iter().map(|v| format!("{v:?}")).collect();
        Ok(format!(
            "{{\"task\": \"classification\", \"classes\": [{}], \"probabilities\": [{}], \
             \"predicted\": {}, \"predicted_index\": {}, \"logits\": [{}]}}",
            classes.join(", "),
            probs.join(", "),
            json_escape(&model.class_names[best]),
            best,
            logits.join(", ")
        ))
    } else {
        let names: Vec<String> = model.output_names.iter().map(|n| json_escape(n)).collect();
        let values: Vec<String> = outputs.iter().map(|v| format!("{v:?}")).collect();
        Ok(format!(
            "{{\"task\": \"regression\", \"output_names\": [{}], \"outputs\": [{}]}}",
            names.join(", "),
            values.join(", ")
        ))
    }
}

/// Run one prediction.
///
/// - `model_json`: model JSON in the format `mm-ai-train export --out
///   model.json` writes (same format the app exports).
/// - `features_json`: `[1.0, 2.0]` or `{"features": [1.0, 2.0]}` — raw
///   (un-standardized) feature values in model feature order.
///
/// Returns a caller-owned JSON string (free with [`mmte_free_string`]):
/// classification `{"task", "classes", "probabilities", "predicted",
/// "predicted_index", "logits"}`, regression `{"task", "output_names",
/// "outputs"}`, or `{"error": "..."}` on any bad input. Never returns
/// null for bad input; null is returned only if allocating the result
/// string itself fails.
#[no_mangle]
pub extern "C" fn mmte_predict_json(
    model_json: *const c_char,
    features_json: *const c_char,
) -> *mut c_char {
    let result = catch_unwind(AssertUnwindSafe(|| {
        if model_json.is_null() || features_json.is_null() {
            return error_json("mmte_predict_json: null argument");
        }
        // SAFETY: non-null pointers are the caller's responsibility to
        // make valid NUL-terminated strings for the call duration
        // (documented contract); we only read them here.
        let model_text = match unsafe { CStr::from_ptr(model_json) }.to_str() {
            Ok(text) => text,
            Err(_) => return error_json("mmte_predict_json: model_json is not valid UTF-8"),
        };
        let features_text = match unsafe { CStr::from_ptr(features_json) }.to_str() {
            Ok(text) => text,
            Err(_) => return error_json("mmte_predict_json: features_json is not valid UTF-8"),
        };
        match predict_inner(model_text, features_text) {
            Ok(json) => {
                clear_last_error();
                json
            }
            Err(message) => error_json(&message),
        }
    }));
    let json = match result {
        Ok(json) => json,
        Err(_) => error_json("mmte_predict_json: internal panic caught"),
    };
    match CString::new(json) {
        Ok(c_string) => c_string.into_raw(),
        Err(_) => std::ptr::null_mut(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    const MODEL: &str = r#"{
      "format": "mm-ai-train-engine-model", "version": 1,
      "task": "classification", "activation": "relu",
      "sizes": [2, 3],
      "feature_names": ["x1", "x2"], "label_name": "label",
      "class_names": ["alpha", "beta", "gamma"], "output_names": [],
      "standardization": {"mean": [0.0, 0.0], "std": [1.0, 1.0]},
      "target_standardization": {"mean": [], "std": []},
      "final_loss": 0.1, "final_accuracy": 1.0,
      "params": [
        {"name": "layer0.weight", "shape": [2, 3],
         "data": [2.0, 0.0, 0.0, 0.0, 2.0, 0.0]},
        {"name": "layer0.bias", "shape": [3], "data": [0.0, 0.0, -1.0]}
      ]
    }"#;

    fn call(model: &str, features: &str) -> String {
        let model_c = CString::new(model).unwrap();
        let features_c = CString::new(features).unwrap();
        let ptr = mmte_predict_json(model_c.as_ptr(), features_c.as_ptr());
        assert!(!ptr.is_null());
        // SAFETY: ptr is a fresh mmte_predict_json result.
        let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
        mmte_free_string(ptr);
        text
    }

    #[test]
    fn version_is_crate_version() {
        // SAFETY: library-owned static string.
        let version = unsafe { CStr::from_ptr(mmte_version()) }.to_str().unwrap();
        assert_eq!(version, env!("CARGO_PKG_VERSION"));
    }

    #[test]
    fn predict_classification_probabilities() {
        let json = call(MODEL, "[3.0, 0.0]");
        assert!(json.contains("\"predicted\": \"alpha\""), "{json}");
        assert!(json.contains("\"probabilities\""), "{json}");
        // Object form works too, and picks beta for the other axis.
        let json = call(MODEL, "{\"features\": [0.0, 3.0]}");
        assert!(json.contains("\"predicted\": \"beta\""), "{json}");
        // Last error cleared after success.
        let last = unsafe { CStr::from_ptr(mmte_last_error()) }
            .to_str()
            .unwrap();
        assert_eq!(last, "");
    }

    #[test]
    fn predict_regression_outputs() {
        let model = MODEL
            .replace("\"classification\"", "\"regression\"")
            .replace(
                "\"class_names\": [\"alpha\", \"beta\", \"gamma\"], \"output_names\": []",
                "\"class_names\": [], \"output_names\": [\"price\"]",
            )
            .replace("\"sizes\": [2, 3]", "\"sizes\": [2, 1]")
            .replace(
                "\"shape\": [2, 3],\n         \"data\": [2.0, 0.0, 0.0, 0.0, 2.0, 0.0]",
                "\"shape\": [2, 1], \"data\": [2.0, 3.0]",
            )
            .replace(
                "\"shape\": [3], \"data\": [0.0, 0.0, -1.0]",
                "\"shape\": [1], \"data\": [1.0]",
            )
            .replace(
                "\"target_standardization\": {\"mean\": [], \"std\": []}",
                "\"target_standardization\": {\"mean\": [100.0], \"std\": [10.0]}",
            );
        let json = call(&model, "[1.0, 1.0]");
        // raw = 2+3+1 = 6, un-standardized = 6*10+100 = 160.
        assert!(json.contains("\"outputs\": [160.0]"), "{json}");
    }

    #[test]
    fn bad_input_returns_error_json_not_crash() {
        for (model, features) in [
            ("not json", "[1,2]"),
            (MODEL, "not json"),
            (MODEL, "[1]"),        // wrong feature count
            (MODEL, "[\"a\", 2]"), // non-number
            (MODEL, "{\"x\": 1}"), // wrong shape
        ] {
            let json = call(model, features);
            assert!(json.contains("\"error\""), "{json}");
            let last = unsafe { CStr::from_ptr(mmte_last_error()) }
                .to_str()
                .unwrap();
            assert!(!last.is_empty());
        }
        // Null arguments and null free are safe.
        let ptr = mmte_predict_json(std::ptr::null(), std::ptr::null());
        assert!(!ptr.is_null());
        let text = unsafe { CStr::from_ptr(ptr) }.to_str().unwrap().to_owned();
        assert!(text.contains("null argument"), "{text}");
        mmte_free_string(ptr);
        mmte_free_string(std::ptr::null_mut());
    }
}
