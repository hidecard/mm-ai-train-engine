//! C ABI for embedding the engine in other programs (the Flutter app).
//!
//! Ownership rules:
//! - [`mmte_version`] and [`mmte_last_error`] return pointers owned by
//!   this library. Do NOT free them. The `mmte_last_error` pointer is
//!   valid until the next `mmte_*` call on the same thread.
//! - [`mmte_predict_json`] returns a heap-allocated C string owned by
//!   the caller; free it exactly once with [`mmte_free_string`].
//! - [`mmte_export_gguf`] returns a heap-allocated byte buffer owned
//!   by the caller; free it exactly once with [`mmte_free_bytes`],
//!   passing back the length it reported through `out_len`.
//! - Input strings are borrowed for the duration of the call only.
//!
//! Every function is null-safe and panic-safe (`catch_unwind`): bad
//! input to [`mmte_predict_json`] yields a `{"error": "..."}` JSON
//! string, bad input to [`mmte_export_gguf`] yields null, and both
//! set [`mmte_last_error`] — never a crash across the FFI boundary.
//! This is deliberate — the app treats the native library as an
//! enhancement and falls back to its pure-Dart engine if loading or
//! calling fails.

use std::cell::RefCell;
use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};

use crate::checkpoint::parse_model_json;
use crate::formats::{object_field, parse_json_document, Json};
use crate::gguf::{write_gguf_bytes, MetaValue};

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

fn export_gguf_inner(model_json: &str) -> Result<Vec<u8>, String> {
    let model = parse_model_json(model_json).map_err(|e| e.to_string())?;
    // Refuse to export a model whose tensors do not match its
    // architecture (or hold non-finite values): the file would not
    // load back, so fail here with a clear error instead.
    model.to_mlp().map_err(|e| e.to_string())?;
    let finite = model
        .params
        .iter()
        .all(|p| p.data.iter().all(|v| v.is_finite()))
        && model
            .mean
            .iter()
            .chain(&model.std)
            .chain(&model.target_mean)
            .chain(&model.target_std)
            .all(|v| v.is_finite());
    if !finite {
        return Err("model contains non-finite values; cannot export GGUF".into());
    }
    // Same metadata `gguf::save_mlp_gguf` writes for a path, built
    // here from the public gguf API so the bytes can cross the FFI
    // boundary without a temporary file. Keep the keys in sync with
    // `gguf::mlp_from_gguf`, which reads them back.
    let metadata = vec![
        (
            "general.architecture".into(),
            MetaValue::Str("mmte-mlp".into()),
        ),
        (
            "general.name".into(),
            MetaValue::Str(model.label_name.clone()),
        ),
        (
            "mmte.task".into(),
            MetaValue::Str(
                if model.classification {
                    "classification"
                } else {
                    "regression"
                }
                .into(),
            ),
        ),
        (
            "mmte.activation".into(),
            MetaValue::Str(model.activation.name().into()),
        ),
        (
            "mmte.sizes".into(),
            MetaValue::ArrayU32(model.sizes.iter().map(|s| *s as u32).collect()),
        ),
        (
            "mmte.feature_names".into(),
            MetaValue::ArrayStr(model.feature_names.clone()),
        ),
        (
            "mmte.label_name".into(),
            MetaValue::Str(model.label_name.clone()),
        ),
        (
            "mmte.class_names".into(),
            MetaValue::ArrayStr(model.class_names.clone()),
        ),
        (
            "mmte.output_names".into(),
            MetaValue::ArrayStr(model.output_names.clone()),
        ),
        (
            "mmte.standardization.mean".into(),
            MetaValue::ArrayF32(model.mean.clone()),
        ),
        (
            "mmte.standardization.std".into(),
            MetaValue::ArrayF32(model.std.clone()),
        ),
        (
            "mmte.target_standardization.mean".into(),
            MetaValue::ArrayF32(model.target_mean.clone()),
        ),
        (
            "mmte.target_standardization.std".into(),
            MetaValue::ArrayF32(model.target_std.clone()),
        ),
        ("mmte.final_loss".into(), MetaValue::F64(model.final_loss)),
        (
            "mmte.has_final_accuracy".into(),
            MetaValue::Bool(model.final_accuracy.is_some()),
        ),
        (
            "mmte.final_accuracy".into(),
            MetaValue::F64(model.final_accuracy.unwrap_or(0.0)),
        ),
    ];
    write_gguf_bytes(&metadata, &model.params).map_err(|e| e.to_string())
}

/// Export an MLP model as GGUF v3 bytes (`general.architecture =
/// "mmte-mlp"`, the same file `mm-ai-train export --out model.gguf`
/// writes; only this engine reads the custom architecture back).
///
/// - `model_json`: model JSON in the format `mm-ai-train export --out
///   model.json` writes (same format the app exports).
/// - `out_len`: receives the byte length on success, `0` on failure.
///   Must not be null.
///
/// Returns a caller-owned buffer of `*out_len` bytes (free exactly
/// once with [`mmte_free_bytes`], passing the same length), or null
/// on any bad input, with the reason in [`mmte_last_error`].
#[no_mangle]
pub extern "C" fn mmte_export_gguf(model_json: *const c_char, out_len: *mut usize) -> *mut u8 {
    if out_len.is_null() {
        set_last_error("mmte_export_gguf: out_len is null");
        return std::ptr::null_mut();
    }
    // SAFETY: out_len is non-null; the caller guarantees it points to
    // a writable usize for the call duration (documented contract).
    unsafe {
        *out_len = 0;
    }
    let result = catch_unwind(AssertUnwindSafe(|| {
        if model_json.is_null() {
            return Err("mmte_export_gguf: null argument".to_string());
        }
        // SAFETY: as in mmte_predict_json, a non-null pointer must be
        // a valid NUL-terminated string for the call duration.
        let model_text = unsafe { CStr::from_ptr(model_json) }
            .to_str()
            .map_err(|_| "mmte_export_gguf: model_json is not valid UTF-8".to_string())?;
        export_gguf_inner(model_text)
    }));
    let bytes = match result {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(message)) => {
            set_last_error(&message);
            return std::ptr::null_mut();
        }
        Err(_) => {
            set_last_error("mmte_export_gguf: internal panic caught");
            return std::ptr::null_mut();
        }
    };
    clear_last_error();
    let boxed = bytes.into_boxed_slice();
    let len = boxed.len();
    let ptr = Box::into_raw(boxed) as *mut u8;
    // SAFETY: out_len checked non-null above.
    unsafe {
        *out_len = len;
    }
    ptr
}

/// Free a buffer returned by [`mmte_export_gguf`]. `len` must be the
/// length that call reported through `out_len`. Null is a no-op.
/// Freeing any other pointer (or freeing twice, or with a different
/// length) is undefined behaviour, as with C `free`.
#[no_mangle]
pub extern "C" fn mmte_free_bytes(ptr: *mut u8, len: usize) {
    if ptr.is_null() {
        return;
    }
    // SAFETY: caller guarantees ptr/len came from mmte_export_gguf
    // and have not been freed before (documented ownership rule).
    unsafe {
        drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, len)));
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

    fn regression_model() -> String {
        MODEL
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
            )
    }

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
        let json = call(&regression_model(), "[1.0, 1.0]");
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

    fn export_gguf(model: &str) -> Vec<u8> {
        let model_c = CString::new(model).unwrap();
        let mut len = usize::MAX;
        let ptr = mmte_export_gguf(model_c.as_ptr(), &mut len);
        assert!(!ptr.is_null(), "export failed");
        assert!(len > 0 && len != usize::MAX);
        // SAFETY: ptr/len are a fresh mmte_export_gguf result; copy
        // the bytes out before freeing exactly once.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len) }.to_vec();
        mmte_free_bytes(ptr, len);
        bytes
    }

    fn last_error() -> String {
        // SAFETY: library-owned string, valid until the next call.
        unsafe { CStr::from_ptr(mmte_last_error()) }
            .to_str()
            .unwrap()
            .to_owned()
    }

    #[test]
    fn export_gguf_round_trip_predictions_match() {
        for model_json in [MODEL.to_string(), regression_model()] {
            let bytes = export_gguf(&model_json);
            assert_eq!(&bytes[0..4], b"GGUF");
            assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 3);
            assert_eq!(last_error(), "", "success clears the last error");

            let file = crate::gguf::parse_gguf_bytes(&bytes).unwrap();
            assert_eq!(crate::gguf::architecture(&file), Some("mmte-mlp"));
            let restored = crate::gguf::mlp_from_gguf(&file).unwrap();
            let original = parse_model_json(&model_json).unwrap();
            assert_eq!(restored.class_names, original.class_names);
            assert_eq!(restored.output_names, original.output_names);
            assert_eq!(restored.feature_names, original.feature_names);
            assert_eq!(restored.params.len(), original.params.len());
            for (a, b) in restored.params.iter().zip(&original.params) {
                assert_eq!(a.name, b.name);
                assert_eq!(a.shape, b.shape);
                assert_eq!(a.data, b.data);
            }
            // Same predictions through both models, display values
            // included (regression un-standardization included).
            for features in [[3.0f32, 0.0], [0.0, 3.0], [1.0, 1.0]] {
                let run = |model: &crate::checkpoint::ModelFile| {
                    let standardized = model.standardize(&features).unwrap();
                    let raw = model.to_mlp().unwrap().predict(&standardized, 1).unwrap();
                    model.display_outputs(&raw)
                };
                assert_eq!(run(&restored), run(&original));
            }
        }
    }

    #[test]
    fn export_gguf_bad_input_returns_null_not_crash() {
        // Not JSON, and JSON whose tensors do not match its sizes.
        for model in [
            "not json",
            &MODEL.replace("\"sizes\": [2, 3]", "\"sizes\": [2, 4]"),
        ] {
            let model_c = CString::new(model).unwrap();
            let mut len = usize::MAX;
            let ptr = mmte_export_gguf(model_c.as_ptr(), &mut len);
            assert!(ptr.is_null());
            assert_eq!(len, 0);
            assert!(!last_error().is_empty());
        }
        // Null model: null out, length zeroed, error set.
        let mut len = usize::MAX;
        let ptr = mmte_export_gguf(std::ptr::null(), &mut len);
        assert!(ptr.is_null());
        assert_eq!(len, 0);
        assert!(last_error().contains("null argument"), "{}", last_error());
        // Null out_len: null out, error set, no dereference.
        let model_c = CString::new(MODEL).unwrap();
        let ptr = mmte_export_gguf(model_c.as_ptr(), std::ptr::null_mut());
        assert!(ptr.is_null());
        assert!(last_error().contains("out_len"), "{}", last_error());
        // Invalid UTF-8 model string.
        let bad_utf8: [c_char; 2] = [-1, 0];
        let mut len = usize::MAX;
        let ptr = mmte_export_gguf(bad_utf8.as_ptr(), &mut len);
        assert!(ptr.is_null());
        assert_eq!(len, 0);
        assert!(last_error().contains("UTF-8"), "{}", last_error());
        // Freeing null is a no-op.
        mmte_free_bytes(std::ptr::null_mut(), 0);
    }
}
